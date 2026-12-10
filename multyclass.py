"""Мультиклассовый роутинг запросов по подбазам ~/knob.

Каждый запрос нужно отнести к одной из подбаз (или к offtopic, если темы нет
в базе). Сравниваются три стратегии отбора подбаз:

1. score_topk  — 5 score-вопросов (по одному на подбазу), выбор top-k по скору;
   если топ-скор ниже порога — offtopic.
2. noul_th     — 5 noul-вопросов «относится ли запрос к подбазе X?», отбор
   подбаз с p > th; пустое множество — offtopic, иначе argmax.
3. fusion_gate — своя эвристика: fusion per-class noul и score
   (p * (0.5 + 0.5 * s / 4)); offtopic, если максимальный noul или максимум
   fusion ниже порогов.

Метрики — мультиклассовые accuracy и recall (macro/weighted и по классам).

Пример:
    .venv/bin/python multyclass.py data/questions_knob.csv --models d3:2b-gpu-4k
    .venv/bin/python multyclass.py data/questions_knob.csv --models d3:2b-gpu-4k -l
    .venv/bin/python multyclass.py --reuse --models d3:2b-gpu-4k --th-score 1.0
"""

import argparse
import json
import os
import time

import pandas as pd
from sklearn.metrics import accuracy_score, recall_score

from src.jev_model import OllamaJev

SUBBASES = ["decision", "extractors", "encoders", "greenplum", "dataquality"]
CLASSES = SUBBASES + ["offtopic"]

CARDS = {
    "decision": (
        "Decision models (System One): примитивы choice/score/noul, калиброванные "
        "вероятности; модели Jev, Mammoth-1, D3 Turbo, Elephant-1, Clef; "
        "маршрутизация LLM, LLM-as-a-judge, guardrails, промптинг decision-моделей."
    ),
    "extractors": (
        "Extraction models (Clairic, Cloudflare): типизированные поля number/date/"
        "list/estimate/forecast из текста и PDF, p_null, формула extract → decide → "
        "generate; NuExtract, GLiNER, Datalab Lift; документы и чеки."
    ),
    "encoders": (
        "Энкодеры: би-энкодеры/эмбеддинги (E5, BGE-M3, Qwen3-Embedding, FRIDA), "
        "кросс-энкодеры и реранкеры, ColBERT, SPLADE; гибрид dense+BM25/RRF, FAISS, "
        "чанкинг, MTEB, эмбеддинги для русского языка."
    ),
    "greenplum": (
        "Greenplum — MPP СУБД на PostgreSQL: master/segments/mirrors, interconnect, "
        "ключ дистрибуции и skew, партиции, heap/AO/AOCO, GPORCA, gpfdist/PXF, "
        "VACUUM/bloat, gpbackup, GP 6/7, Apache Cloudberry."
    ),
    "dataquality": (
        "Качество данных (DQ): измерения completeness/validity/consistency и др., "
        "профилирование, data observability и lineage; Great Expectations, dbt "
        "tests, Soda, Deequ; SQL-проверки null, дубликатов, свежести."
    ),
}

SCORE_CRITERIA = [
    "совсем не относится к этой подбазе",
    "скорее не относится",
    "частично или нейтрально",
    "скорее относится",
    "полностью относится к этой подбазе",
]

STATE_TEMPLATE = """Ты — маршрутизатор запросов по корпоративной базе знаний.
База знаний разбита на подбазы. Ниже — краткое описание каждой подбазы.

{subbases}

Запрос пользователя: «{query}»
"""


def build_state(query: str) -> str:
    cards = "\n".join(f"{i + 1}) {sb} — {CARDS[sb]}" for i, sb in enumerate(SUBBASES))
    return STATE_TEMPLATE.format(subbases=cards, query=query)


def build_questions() -> tuple[dict, dict]:
    score_qs = {
        f"score_{sb}": {
            "type": "score",
            "instructions": f"Насколько запрос относится к подбазе «{sb}»?",
            "criteria": SCORE_CRITERIA,
        }
        for sb in SUBBASES
    }
    noul_qs = {
        f"noul_{sb}": {
            "type": "noul",
            "instructions": f"Относится ли запрос к подбазе «{sb}»?",
            "criteria": {
                "true": "запрос относится к этой подбазе",
                "false": "запрос не относится к этой подбазе",
            },
        }
        for sb in SUBBASES
    }
    return score_qs, noul_qs


def collect(model, state: str, questions: tuple[dict, dict]) -> dict:
    score_qs, noul_qs = questions
    score_ans = model.ask({"state": {"state": state}, "questions": score_qs})
    noul_ans = model.ask({"state": {"state": state}, "questions": noul_qs})
    scores = {sb: float(score_ans[f"score_{sb}"]["score"]) for sb in SUBBASES}
    nouls = {sb: float(noul_ans[f"noul_{sb}"]["noul"]) for sb in SUBBASES}
    return {"scores": scores, "nouls": nouls, "noul_max": max(nouls.values())}


def method_score_topk(feats: dict, topk: int, th_score: float):
    scores = feats["scores"]
    ranked = sorted(SUBBASES, key=lambda sb: scores[sb], reverse=True)
    top = ranked[:topk]
    pred = top[0] if scores[top[0]] >= th_score else "offtopic"
    return pred, top


def method_noul_th(feats: dict, th: float):
    nouls = feats["nouls"]
    selected = [sb for sb in SUBBASES if nouls[sb] > th]
    if not selected:
        return "offtopic"
    return max(selected, key=lambda sb: nouls[sb])


def method_fusion_gate(feats: dict, gate: float, fused_min: float):
    nouls, scores = feats["nouls"], feats["scores"]
    fused = {sb: nouls[sb] * (0.5 + 0.5 * scores[sb] / 4.0) for sb in SUBBASES}
    best = max(SUBBASES, key=lambda sb: fused[sb])
    if feats["noul_max"] < gate or fused[best] < fused_min:
        return "offtopic"
    return best


def feats_of(row) -> dict:
    noul_max = row["noul_max"] if "noul_max" in row else row["global"]
    return {
        "scores": json.loads(row["scores"]),
        "nouls": json.loads(row["nouls"]),
        "noul_max": float(noul_max),
    }


def summarize_out(out: pd.DataFrame, name: str, args) -> list[dict]:
    rows = out.copy()
    pred_score, pred_noul, pred_fusion, tops = [], [], [], []
    for _, r in out.iterrows():
        feats = feats_of(r)
        ps, top = method_score_topk(feats, args.topk, args.th_score)
        pred_score.append(ps)
        pred_noul.append(method_noul_th(feats, args.th_noul))
        pred_fusion.append(method_fusion_gate(feats, args.gate, args.fused_min))
        tops.append(top)

    rows["score_topk"] = pred_score
    rows["noul_th"] = pred_noul
    rows["fusion_gate"] = pred_fusion
    safe = name.replace(":", "_").replace("/", "_")
    os.makedirs("tmp_multyclass", exist_ok=True)
    rows.to_csv(os.path.join("tmp_multyclass", f"{safe}.csv"), index=False)

    ytrue = rows["true_class"].tolist()
    avg_t = rows["ts"].loc[1:].mean() if len(rows) > 1 else rows["ts"].mean()
    rel_mask = rows["true_class"].isin(SUBBASES)
    recall_at_k = float(
        sum(
            rows.loc[idx, "true_class"] in top
            for idx, top in zip(rows.index[rel_mask], _filter(tops, rel_mask))
        ) / max(1, int(rel_mask.sum()))
    )

    summary = []
    for method, col, extra in [
        ("score_topk", "score_topk", {"topk": args.topk, "th_score": args.th_score,
                                      "recall_at_k": recall_at_k}),
        ("noul_th", "noul_th", {"th_noul": args.th_noul}),
        ("fusion_gate", "fusion_gate", {"gate": args.gate, "fused_min": args.fused_min}),
    ]:
        ypred = rows[col].tolist()
        met = {
            "model": name,
            "method": method,
            "n": len(ytrue),
            "accuracy": accuracy_score(ytrue, ypred),
            "recall_macro": recall_score(
                ytrue, ypred, labels=CLASSES, average="macro", zero_division=0
            ),
            "recall_weighted": recall_score(
                ytrue, ypred, labels=CLASSES, average="weighted", zero_division=0
            ),
        }
        per_class = recall_score(
            ytrue, ypred, labels=CLASSES, average=None, zero_division=0
        )
        for cls, val in zip(CLASSES, per_class):
            met[f"recall_{cls}"] = float(val)
        met.update(extra)
        met["avg_t"] = avg_t
        summary.append(met)
    return summary


def _filter(tops, mask):
    return [top for top, keep in zip(tops, mask) if keep]


def run_model(name: str, df: pd.DataFrame, args) -> list[dict]:
    print(f"\n=== {name} ===")
    model = OllamaJev().install(name)
    questions = build_questions()
    rows = []
    for i, data in df.iterrows():
        query = str(data["query"])
        t1 = time.time()
        try:
            feats = collect(model, build_state(query), questions)
        except Exception as exc:
            print(f"  [skip {i}] {str(exc).splitlines()[0][:200]}")
            continue
        rows.append({
            "query": query,
            "true_class": str(data["class"]),
            "scores": json.dumps({k: round(v, 4) for k, v in feats["scores"].items()}),
            "nouls": json.dumps({k: round(v, 4) for k, v in feats["nouls"].items()}),
            "noul_max": round(feats["noul_max"], 4),
            "ts": time.time() - t1,
        })
        if args.logs:
            print([str(data["class"]), round(time.time() - t1, 2)])
        if (i % 10 == 0) and i > 0:
            print(f"  {i} / {len(df)}")
    return summarize_out(pd.DataFrame(rows), name, args)


def load_cached(name: str) -> pd.DataFrame:
    safe = name.replace(":", "_").replace("/", "_")
    return pd.read_csv(os.path.join("tmp_multyclass", f"{safe}.csv"))


def main() -> None:
    parser = argparse.ArgumentParser(description="multiclass sub-base routing")
    parser.add_argument("dataset", nargs="?", default="data/questions_knob.csv")
    parser.add_argument("--models", nargs="+", default=["d3:2b-gpu-4k"])
    parser.add_argument("--topk", type=int, default=1, help="k для score_topk")
    parser.add_argument("--th-score", type=float, default=1.0,
                        help="порог скора (0..4) ниже которого offtopic")
    parser.add_argument("--th-noul", type=float, default=0.2,
                        help="порог noul для noul_th")
    parser.add_argument("--gate", type=float, default=0.2,
                        help="порог максимального noul для fusion_gate")
    parser.add_argument("--fused-min", type=float, default=0.15,
                        help="минимальный fusion-скор для fusion_gate")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reuse", action="store_true",
                        help="пересчитать метрики по сохранённым tmp_multyclass/*.csv")
    parser.add_argument("-l", "--logs", action="store_true")
    args = parser.parse_args()

    summary = []
    if args.reuse:
        for name in args.models:
            summary += summarize_out(load_cached(name), name, args)
    else:
        df = pd.read_csv(args.dataset)
        if args.limit:
            df = df.head(args.limit)
        for name in args.models:
            summary += run_model(name, df, args)

    results = pd.DataFrame(summary)
    cols = ["model", "method", "n", "accuracy", "recall_macro", "recall_weighted"]
    results = results[cols + [c for c in results.columns if c not in cols]]
    results.to_csv("results_multyclass.csv", index=False)
    print("\n" + results.to_string(index=False))


if __name__ == "__main__":
    main()
