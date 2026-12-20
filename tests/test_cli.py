import pandas as pd

import aidetect.__main__ as cli
from aidetect import AI, HUMAN
from aidetect.models import build_model


def test_explain_splits_directions():
    texts = pd.Series(["lol idk tbh"] * 5 + ["it is important to note"] * 5)
    labels = pd.Series([HUMAN] * 5 + [AI] * 5)
    m = build_model("bow").set_params(vec__min_df=1).fit(texts, labels)
    to_ai, to_human = cli.explain(m, "lol it is important")
    assert "important" in to_ai and "lol" in to_human
