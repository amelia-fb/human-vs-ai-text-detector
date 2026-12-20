"""Load HC3 (licence-clear English subsets), clean text, and build balanced / 95-5 splits."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from aidetect import AI, HUMAN

REPO_ID = "Hello-SimpleAI/HC3"
SUBSETS = ("reddit_eli5", "wiki_csai")
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"

_SPACE_BEFORE = re.compile(r"\s+([.,!?;:%)\]'])")
_SPACE_AFTER = re.compile(r"([(\[])\s+")
_SPACE_APOS = re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b")


def clean_text(text: str) -> str:
    """Undo HC3's tokenised spacing (e.g. 'word , word .') and collapse whitespace.

    Without this a model can tell human from AI answers by spacing alone, since the
    human answers were stored pre-tokenised and the ChatGPT answers were not.
    """
    text = _SPACE_APOS.sub(r"\1", text)
    text = _SPACE_BEFORE.sub(r"\1", text)
    text = _SPACE_AFTER.sub(r"\1", text)
    text = re.sub(r'"\s+(.*?)\s+"', r'"\1"', text)
    return re.sub(r"\s+", " ", text).strip()


def rows_to_frame(rows: list[dict], subset: str) -> pd.DataFrame:
    """One human and one ChatGPT answer per question (the first non-empty of each)."""
    out = []
    for i, r in enumerate(rows):
        human = next((h for h in r["human_answers"] if h and h.strip()), None)
        ai = next((a for a in r["chatgpt_answers"] if a and a.strip()), None)
        if human is None or ai is None:
            continue
        qid = f"{subset}:{i}"
        out.append({"question_id": qid, "subset": subset, "text": clean_text(human), "label": HUMAN})
        out.append({"question_id": qid, "subset": subset, "text": clean_text(ai), "label": AI})
    return pd.DataFrame(out)


def load_hc3(max_questions: int | None = 8000, seed: int = 42) -> pd.DataFrame:
    """Load both subsets; keep all wiki_csai questions and sample ELI5 up to max_questions."""
    from huggingface_hub import hf_hub_download

    frames = []
    for subset in SUBSETS:
        path = hf_hub_download(REPO_ID, f"{subset}.jsonl", repo_type="dataset", cache_dir=str(CACHE_DIR))
        with open(path) as f:
            frames.append(rows_to_frame([json.loads(line) for line in f], subset))
    df = pd.concat(frames, ignore_index=True)
    if max_questions:
        rng = np.random.default_rng(seed)
        wiki = df.loc[df.subset == "wiki_csai", "question_id"].unique()
        eli5 = df.loc[df.subset == "reddit_eli5", "question_id"].unique()
        n_eli5 = max(0, min(len(eli5), max_questions - len(wiki)))
        keep = set(wiki) | set(rng.choice(eli5, n_eli5, replace=False))
        df = df[df.question_id.isin(keep)].reset_index(drop=True)
    return df


def split_by_question(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Train/test split where both answers to a question land on the same side."""
    rng = np.random.default_rng(seed)
    qids = df.question_id.unique()
    test_q = set(rng.choice(qids, round(len(qids) * test_size), replace=False))
    is_test = df.question_id.isin(test_q)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def make_imbalanced(df: pd.DataFrame, minority_share: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Keep every AI answer and subsample human answers so they are minority_share of rows."""
    rng = np.random.default_rng(seed)
    ai = df[df.label == AI]
    human = df[df.label == HUMAN]
    n_human = round(len(ai) * minority_share / (1 - minority_share))
    keep = human.iloc[np.sort(rng.choice(len(human), n_human, replace=False))]
    return pd.concat([ai, keep]).sample(frac=1, random_state=seed).reset_index(drop=True)
