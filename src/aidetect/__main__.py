"""Guess whether a text was written by a human or ChatGPT: python -m aidetect "text"

The model (binary bag-of-words + logistic regression, trained on the balanced HC3
training split) is trained on first use and cached in data/cache/.
"""

from __future__ import annotations

import argparse
import pickle
import sys

import numpy as np

from aidetect import AI
from aidetect.data import CACHE_DIR, clean_text, load_hc3, split_by_question
from aidetect.models import build_model

MODEL_PATH = CACHE_DIR / "aidetect_bow_lr.pkl"


def get_model(retrain: bool = False):
    if MODEL_PATH.exists() and not retrain:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    print("Training model on HC3 (first run only)...", file=sys.stderr)
    train, _ = split_by_question(load_hc3())
    model = build_model("bow").fit(train.text, train.label)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model


def explain(model, text: str, n: int = 5) -> tuple[list[str], list[str]]:
    """Words/phrases in the text that push most towards AI and towards human."""
    vec, lr = model.named_steps["vec"], model.named_steps["lr"]
    present = vec.transform([text]).nonzero()[1]
    sign = 1 if list(lr.classes_).index(AI) == 1 else -1
    coefs = sign * lr.coef_[0][present]
    names = vec.get_feature_names_out()[present]
    order = np.argsort(coefs)
    to_ai = [names[i] for i in order[::-1][:n] if coefs[i] > 0]
    to_human = [names[i] for i in order[:n] if coefs[i] < 0]
    return to_ai, to_human


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aidetect", description=__doc__.splitlines()[0])
    ap.add_argument("text", help="the text to check, in quotes")
    ap.add_argument("--retrain", action="store_true", help="retrain the cached model")
    args = ap.parse_args(argv)

    text = clean_text(args.text)
    if len(text.split()) < 20:
        print("Note: under 20 words, so this guess is especially unreliable.", file=sys.stderr)
    model = get_model(args.retrain)
    p_ai = model.predict_proba([text])[0][list(model.classes_).index(AI)]
    to_ai, to_human = explain(model, text)

    print(f"\nP(ChatGPT-written) = {p_ai:.2f}  ->  {'AI' if p_ai >= 0.5 else 'human'}-like")
    print(f"  pushing towards AI:    {', '.join(to_ai) or '-'}")
    print(f"  pushing towards human: {', '.join(to_human) or '-'}")
    print("\nStyle guess from a small model trained on 2023 ChatGPT answers. It is often wrong:"
          "\nnever use it as evidence that someone cheated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
