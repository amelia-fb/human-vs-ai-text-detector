"""Run the experiments: python -m aidetect.experiments [baselines|imbalance|all]"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

from aidetect.data import load_hc3, make_imbalanced, split_by_question
from aidetect.models import build_model, evaluate

RESULTS = Path(__file__).resolve().parents[2] / "results"


def get_splits():
    train, test = split_by_question(load_hc3())
    return {
        "balanced": (train, test),
        "95/5": (make_imbalanced(train, seed=1), make_imbalanced(test, seed=2)),
    }


def run(configs, splits) -> pd.DataFrame:
    rows = []
    for setting, (train, test) in splits.items():
        for name, kwargs in configs:
            t0 = time.perf_counter()
            model = build_model(**kwargs).fit(train.text, train.label)
            m = evaluate(model, test.text, test.label)
            rows.append({"data": setting, "model": name, **{k: round(v, 3) for k, v in m.items()},
                         "secs": round(time.perf_counter() - t0, 1)})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, stem: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{stem}.csv", index=False)
    (RESULTS / f"{stem}.md").write_text(df.to_markdown(index=False) + "\n")


BASELINES = [
    ("BoW + LR", dict(features="bow")),
    ("BoW + LR (class-weighted)", dict(features="bow", weighted=True)),
    ("TF-IDF + LR", dict(features="tfidf")),
    ("TF-IDF + LR (class-weighted)", dict(features="tfidf", weighted=True)),
]


def main(which: str = "all") -> None:
    splits = get_splits()
    if which in ("baselines", "all"):
        save(run(BASELINES, splits), "baselines")


if __name__ == "__main__":
    main(*sys.argv[1:])
