"""Мультиклассовый роутинг запросов по подбазам ~/knob.

Каждый запрос нужно отнести к подбазе (или к offtopic, если темы нет в базе).
Сравниваются четыре стратегии отбора подбаз. Каждая возвращает упорядоченный
набор кандидатов; пустой набор — offtopic.

1. score_topk  — 5 score-вопросов (по одному на подбазу), top-k по скору;
   пусто, если топ-скор ниже th_score.
2. noul_th     — 5 noul-вопросов «относится ли к подбазе X?», все подбазы с
   p > th; пусто, если таких нет.
3. fusion_gate — свой гибрид: fused = noul * (0.5 + 0.5 * score / 4); берём
   argmax, если max(noul) и max(fused) выше порогов, иначе пусто.
4. score_rel   — относительный отсев: rel = score / 4, берём все подбазы с
   rel >= alpha * rel_max (например, 0.99/0.98/0.97 — все, 0.99/0.84/0.7 —
   только первую); пусто, если rel_max < rel_gate.

Метрики:
- accuracy — доля верных top-1 (первый кандидат набора, иначе offtopic);
- recall (macro/weighted и per-class) — set-based: класс «взят», если он попал
  в набор кандидатов (для offtopic — если набор пуст);
- coverage — то же, что общий set-based recall (доля запросов, где верный
  класс покрыт набором);
- avg_set — средний размер набора на релевантных запросах.

Пример:
    .venv/bin/python multyclass.py data/questions_knob.csv --models d3:2b-gpu-4k
    .venv/bin/python multyclass.py --reuse --models d3:2b-gpu-4k --alpha 0.7
"""

import argparse
import json
import os
import time

import pandas as pd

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


def m_score_topk(feats: dict, topk: int, th_score: float) -> list[str]:
    scores = feats["scores"]
    ranked = sorted(SUBBASES, key=lambda sb: scores[sb], reverse=True)
    return ranked[:topk] if scores[ranked[0]] >= th_score else []


def m_noul_th(feats: dict, th: float) -> list[str]:
    nouls = feats["nouls"]
    selected = [sb for sb in SUBBASES if nouls[sb] > th]
    return sorted(selected, key=lambda sb: nouls[sb], reverse=True)


def m_fusion_gate(feats: dict, gate: float, fused_min: float) -> list[str]:
    nouls, scores = feats["nouls"], feats["scores"]
    fused = {sb: nouls[sb] * (0.5 + 0.5 * scores[sb] / 4.0) for sb in SUBBASES}
    best = max(SUBBASES, key=lambda sb: fused[sb])
    if feats["noul_max"] < gate or fused[best] < fused_min:
        return []
    return [best]


def m_score_rel(feats: dict, alpha: float, rel_gate: float) -> list[str]:
    rel = {sb: feats["scores"][sb] / 4.0 for sb in SUBBASES}
    rel_max = max(rel.values())
    if rel_max < rel_gate:
        return []
    selected = [sb for sb in SUBBASES if rel[sb] >= alpha * rel_max]
    return sorted(selected, key=lambda sb: rel[sb], reverse=True)


def feats_of(row) -> dict:
    noul_max = row["noul_max"] if "noul_max" in row else row["global"]
    return {
        "scores": json.loads(row["scores"]),
        "nouls": json.loads(row["nouls"]),
        "noul_max": float(noul_max),
    }


def metrics(ytrue: list[str], sels: list[list[str]]) -> dict:
    n = len(ytrue)
    ypred = [s[0] if s else "offtopic" for s in sels]
    covered = [
        (not s) if t == "offtopic" else (t in s)
        for t, s in zip(ytrue, sels)
    ]
    per_class = {}
    for cls in CLASSES:
        idx = [i for i, t in enumerate(ytrue) if t == cls]
        per_class[cls] = (
            sum(covered[i] for i in idx) / len(idx) if idx else 0.0
        )
    counts = {cls: sum(t == cls for t in ytrue) for cls in CLASSES}
    rel_idx = [i for i, t in enumerate(ytrue) if t in SUBBASES]
    res = {
        "accuracy": sum(p == t for p, t in zip(ypred, ytrue)) / n,
        "recall_macro": sum(per_class.values()) / len(CLASSES),
        "recall_weighted": sum(per_class[c] * counts[c] for c in CLASSES) / n,
        "coverage": sum(covered) / n,
        "avg_set": (
            sum(len(sels[i]) for i in rel_idx) / len(rel_idx) if rel_idx else 0.0
        ),
    }
    for cls, val in per_class.items():
        res[f"recall_{cls}"] = val
    return res


def summarize_out(out: pd.DataFrame, name: str, args) -> list[dict]:
    rows = out.copy()
    selectors = {
        "score_topk": lambda f: m_score_topk(f, args.topk, args.th_score),
        "noul_th": lambda f: m_noul_th(f, args.th_noul),
        "fusion_gate": lambda f: m_fusion_gate(f, args.gate, args.fused_min),
        "score_rel": lambda f: m_score_rel(f, args.alpha, args.rel_gate),
    }
    preds = {m: [] for m in selectors}
    for _, r in out.iterrows():
        feats = feats_of(r)
        for m, fn in selectors.items():
            preds[m].append(fn(feats))

    for m in selectors:
        rows[m] = [s[0] if s else "offtopic" for s in preds[m]]
    safe = name.replace(":", "_").replace("/", "_")
    os.makedirs("tmp_multyclass", exist_ok=True)
    rows.to_csv(os.path.join("tmp_multyclass", f"{safe}.csv"), index=False)

    ytrue = rows["true_class"].tolist()
    avg_t = rows["ts"].loc[1:].mean() if len(rows) > 1 else rows["ts"].loc[1:].mean()

    rel = rows["true_class"].isin(SUBBASES)
    tops = [
        sorted(SUBBASES, key=lambda sb: json.loads(r["scores"])[sb], reverse=True)[:args.topk]
        for _, r in rows.iterrows()
    ]
    recall_at_k = (
        sum(
            rows.iloc[i]["true_class"] in tops[i]
            for i in rows.index[rel]
        ) / max(1, int(rel.sum()))
    )

    extra = {
        "score_topk": {"topk": args.topk, "th_score": args.th_score,
                       "recall_at_k": recall_at_k},
        "noul_th": {"th_noul": args.th_noul},
        "fusion_gate": {"gate": args.gate, "fused_min": args.fused_min},
        "score_rel": {"alpha": args.alpha, "rel_gate": args.rel_gate},
    }

    summary = []
    for method in selectors:
        met = {"model": name, "method": method, "n": len(ytrue)}
        met.update(metrics(ytrue, preds[method]))
        met.update(extra[method])
        met["avg_t"] = avg_t
        summary.append(met)
    return summary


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
                        help="порог score (0..4) ниже которого offtopic")
    parser.add_argument("--th-noul", type=float, default=0.2,
                        help="порог noul для noul_th")
    parser.add_argument("--gate", type=float, default=0.2,
                        help="порог максимального noul для fusion_gate")
    parser.add_argument("--fused-min", type=float, default=0.15,
                        help="минимальный fusion-скор для fusion_gate")
    parser.add_argument("--alpha", type=float, default=0.7,
                        help="доля от rel_max для score_rel (напр. 0.9)")
    parser.add_argument("--rel-gate", type=float, default=0.2,
                        help="порог rel_max для score_rel (offtopic ниже)")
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
    cols = ["model", "method", "n", "accuracy", "recall_macro", "recall_weighted",
            "coverage", "avg_set"]
    results = results[cols + [c for c in results.columns if c not in cols]]
    results.to_csv("results_multyclass.csv", index=False)
    print("\n" + results.to_string(index=False))


if __name__ == "__main__":
    main()
