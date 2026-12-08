"""v3-раннер семантического фильтра релевантности (закрытый мир).

Отличия от main.py / main_v2.py:
- один noul-вопрос: «можно ли ответить по описанию базы?» (P=true = есть ответ);
- контекст трактуется как полное описание БЗ (closed world), поэтому конкретный
  факт, которого нет в описании, считается отсутствующим;
- метрики считаются в правильной ориентации: label 0 = релевантно, prob = P(есть ответ);
- отдельные артефакты tmp_v3/ и results_v3.csv.

Пример:
    python main_v3.py data/rag_data.csv context/rag_data_kb.txt --models d3:2b-gpu-4k
    python main_v3.py data/rag_data.csv context/rag_data.txt --models nimble-v3:9b-q4_K_M
"""

import argparse
import os
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.jev_model import OllamaJev
from src.prompt_v3 import FILTER_STATE, QUESTION

RELEVANT_LABEL = 0  # 0 = ответ в БЗ есть
DEFAULT_TH = 0.10


def run_model(model, df: pd.DataFrame, state: str, th: float, logs: bool) -> tuple[pd.DataFrame, dict]:
    rows = []
    for i, data in df.iterrows():
        t1 = time.time()
        query = data["query"]
        try:
            response = model.ask({
                "state": {"state": state},
                "questions": {"q": {"type": "noul", "instructions": QUESTION.format(query=query)}},
            })
            prob = float(response["q"]["noul"])
        except Exception as exc:  # напр. запрос длиннее контекста модели
            print(f"  [skip {i}] {str(exc).splitlines()[0][:200]}")
            continue
        rows.append({
            "ytrue": int(data["label"]),
            "yrel": int(data["label"] == RELEVANT_LABEL),
            "prob": prob,
            "ts": time.time() - t1,
        })
        if logs:
            print([int(data["label"]), prob, round(time.time() - t1, 2)])
        if (not i % 10) and i > 0:
            print(f"  {i} / {len(df)}")

    out = pd.DataFrame(rows)
    y = out["yrel"].to_numpy()
    pred = (out["prob"].to_numpy() >= th).astype(int)
    met = {
        "model": getattr(model, "model", "unknown"),
        "n": len(out),
        "th": th,
        "rocauc": roc_auc_score(y, out["prob"]) if y.min() != y.max() else float("nan"),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "avg_t": out["ts"].loc[1:].mean() if len(out) > 1 else out["ts"].mean(),
    }
    return out, met


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 closed-world relevance filter")
    parser.add_argument("dataset")
    parser.add_argument("context")
    parser.add_argument("--models", nargs="+", default=["d3:2b-gpu-4k"])
    parser.add_argument("--th", type=float, default=DEFAULT_TH)
    parser.add_argument("-l", "--logs", action="store_true")
    args = parser.parse_args()

    with open(args.context, "r", encoding="utf-8") as f:
        context = f.read()
    state = FILTER_STATE.format(context=context)
    df = pd.read_csv(args.dataset)
    os.makedirs("tmp_v3", exist_ok=True)

    metrics = []
    for name in args.models:
        print(name)
        try:
            model = OllamaJev().install(name)
            out, met = run_model(model, df, state, args.th, args.logs)
            safe = name.replace(":", "_").replace("/", "_")
            out.to_csv(os.path.join("tmp_v3", f"{safe}.csv"), index=False)
        except Exception as exc:
            msg = str(exc).splitlines()[0][:300]
            print(f"  [skip] {name}: {msg}")
            met = {"model": name, "n": 0, "error": msg}
        metrics.append(met)

    results = pd.DataFrame(metrics)
    results.to_csv("results_v3.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
