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


IMBALANCE = [
    (f"{feat_name} + {label}", dict(features=feat, **kw))
    for feat, feat_name in (("bow", "BoW"), ("tfidf", "TF-IDF"))
    for label, kw in (
        ("none", {}),
        ("class weights", {"weighted": True}),
        ("random undersampling", {"sampler": "under"}),
        ("random oversampling", {"sampler": "over"}),
        ("SMOTE", {"sampler": "smote"}),
    )
]


def plot_pr_curves(configs, train, test, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve

    from aidetect import HUMAN
    from aidetect.models import human_scores

    fig, ax = plt.subplots(figsize=(6.5, 5))
    y = test.label.values == HUMAN
    for name, kwargs in configs:
        scores = human_scores(build_model(**kwargs).fit(train.text, train.label), test.text)
        p, r, _ = precision_recall_curve(y, scores)
        ax.plot(r, p, label=f"{name} (AP {average_precision_score(y, scores):.3f})")
    ax.axhline(y.mean(), color="grey", ls="--", lw=1, label=f"chance ({y.mean():.2f})")
    ax.set_xlabel("Recall (human texts found)")
    ax.set_ylabel("Precision")
    ax.set_title("Human-text detection, 95/5 test set (human = 5%)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(which: str = "all") -> None:
    splits = get_splits()
    if which in ("baselines", "all"):
        save(run(BASELINES, splits), "baselines")
    if which in ("imbalance", "all"):
        imb = {"95/5": splits["95/5"]}
        save(run(IMBALANCE, imb), "imbalance")
        tfidf = [c for c in IMBALANCE if c[1]["features"] == "tfidf"]
        plot_pr_curves(tfidf, *imb["95/5"], RESULTS / "pr_curves_tfidf.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
