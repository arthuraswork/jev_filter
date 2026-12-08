"""v2-раннер фильтра релевантности (не заменяет main.py).

Отличия от main.py:
- два noul-вопроса: topic_match (тема в БЗ) + answer_present (есть ли именно факт);
- итоговое решение с гейтом по теме и отдельным порогом по наличию факта;
- сохранение метрик релевантности (label 0 = релевантно) без бага int(Series);
- отдельные выходные файлы results_v2.csv / tmp_v2/.

Пример:
    python main_v2.py data/rag_data.csv context/rag_data_v2.txt
    python main_v2.py data/rag_data.csv context/rag_data_v2.txt -l --strict
"""

import argparse
import os
import sys
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.jev_model import OllamaJev
from src.prompt_v2 import (
    answer_question_v2,
    prompt_v2,
    prompt_v2_strict,
    topic_question_v2,
)

RELEVANT_LABEL = 0  # в датасетах 0 = ответ/факт в БЗ есть, 1 = нет
DEFAULT_ANSWER_TH = 0.30  # низкий порог ради recall
DEFAULT_TOPIC_GATE = 0.10  # ниже гейта считаем запрос вне базы


def decide(p_topic: float, p_answer: float,
           answer_th: float = DEFAULT_ANSWER_TH,
           topic_gate: float = DEFAULT_TOPIC_GATE) -> bool:
    """Итоговое решение: релевантно ли (есть ли ответ в БЗ)."""
    if p_topic < topic_gate:
        return False
    return p_answer > answer_th


def combined_score(p_topic: float, p_answer: float) -> float:
    """Непрерывный скор релевантности для ROC AUC (тема мягко взвешивает факт)."""
    return p_answer * (0.5 + 0.5 * p_topic)


def build_questions(query: str) -> dict:
    return {
        "topic_match": {
            "type": "noul",
            "instructions": topic_question_v2.format(query=query),
        },
        "answer_present": {
            "type": "noul",
            "instructions": answer_question_v2.format(query=query),
        },
    }


def extract_probs(response: dict) -> tuple[float, float]:
    p_topic = response["topic_match"]["noul"]
    p_answer = response["answer_present"]["noul"]
    return float(p_topic), float(p_answer)


def run_model(model, df: pd.DataFrame, prompt: str, logs: bool) -> tuple[pd.DataFrame, dict]:
    rows = []
    for i, data in df.iterrows():
        t1 = time.time()
        query = data["query"]
        response = model.ask({
            "state": {"state": prompt},
            "questions": build_questions(query),
        })
        p_topic, p_answer = extract_probs(response)
        score = combined_score(p_topic, p_answer)
        pred = decide(p_topic, p_answer)

        rows.append({
            "ytrue": int(data["label"]),
            "yrel": int(data["label"] == RELEVANT_LABEL),
            "ypred": int(pred),
            "p_topic": p_topic,
            "p_answer": p_answer,
            "score": score,
            "ts": time.time() - t1,
        })

        if logs:
            print([int(data["label"]), int(pred), round(p_topic, 3),
                   round(p_answer, 3), round(time.time() - t1, 2)])
        if (not i % 10) and i > 0:
            print(f"  {i} / {len(df)}")

    out = pd.DataFrame(rows)
    yrel = out["yrel"].to_numpy()
    pred = out["ypred"].to_numpy()

    met = {
        "model": getattr(model, "model", "unknown"),
        "n": len(out),
        "rocauc": roc_auc_score(yrel, out["score"]) if yrel.min() != yrel.max() else float("nan"),
        "accuracy": accuracy_score(yrel, pred),
        "recall": recall_score(yrel, pred, zero_division=0),
        "precision": precision_score(yrel, pred, zero_division=0),
        "f1": f1_score(yrel, pred, zero_division=0),
        "fp": int(((pred == 1) & (yrel == 0)).sum()),
        "fn": int(((pred == 0) & (yrel == 1)).sum()),
        "avg_t": out["ts"].loc[1:].mean() if len(out) > 1 else out["ts"].mean(),
    }
    return out, met


def main() -> None:
    global DEFAULT_ANSWER_TH, DEFAULT_TOPIC_GATE
    parser = argparse.ArgumentParser(description="v2 semantic relevance filter")
    parser.add_argument("dataset")
    parser.add_argument("context")
    parser.add_argument("--models", nargs="+", default=["d3:4b", "tev1:latest"])
    parser.add_argument("--answer-th", type=float, default=DEFAULT_ANSWER_TH)
    parser.add_argument("--topic-gate", type=float, default=DEFAULT_TOPIC_GATE)
    parser.add_argument("--strict", action="store_true", help="использовать prompt_v2_strict")
    parser.add_argument("-l", "--logs", action="store_true")
    args = parser.parse_args()

    DEFAULT_ANSWER_TH = args.answer_th
    DEFAULT_TOPIC_GATE = args.topic_gate

    with open(args.context, "r", encoding="utf-8") as f:
        context = f.read()

    template = prompt_v2_strict if args.strict else prompt_v2
    prompt = template.format(context=context)

    df = pd.read_csv(args.dataset)
    os.makedirs("tmp_v2", exist_ok=True)

    metrics = []
    for name in args.models:
        print(name)
        try:
            model = OllamaJev().install(name)
            out, met = run_model(model, df, prompt, args.logs)
            safe = name.replace(":", "_").replace("/", "_")
            out.to_csv(os.path.join("tmp_v2", f"{safe}.csv"), index=False)
        except Exception as exc:  # напр. num_ctx меньше длины промпта
            msg = str(exc).splitlines()[0][:300]
            print(f"  [skip] {name}: {msg}")
            met = {"model": name, "n": 0, "error": msg}
        metrics.append(met)

    results = pd.DataFrame(metrics)
    results.to_csv("results_v2.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
