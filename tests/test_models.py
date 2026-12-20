import pandas as pd
import pytest

from aidetect import AI, HUMAN
from aidetect.models import build_model, evaluate

TEXTS = pd.Series(["lol idk tbh it's weird"] * 6 + ["It is important to note that there are several factors."] * 30)
LABELS = pd.Series([HUMAN] * 6 + [AI] * 30)


@pytest.mark.parametrize("features", ["bow", "tfidf"])
@pytest.mark.parametrize("sampler", [None, "under", "over", "smote"])
def test_models_fit_and_separate_easy_data(features, sampler):
    import aidetect.models as m

    m_ = build_model(features, weighted=sampler is None, sampler=sampler)
    m_.set_params(vec__min_df=1)
    m_.fit(TEXTS, LABELS)
    scores = evaluate(m_, TEXTS, LABELS)
    assert scores["human_f1"] == 1.0
    assert scores["human_pr_auc"] == 1.0
