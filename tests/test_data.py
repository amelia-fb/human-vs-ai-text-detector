import pandas as pd

from aidetect import AI, HUMAN
from aidetect.data import clean_text, make_imbalanced, rows_to_frame, split_by_question


def test_clean_text_removes_tokenised_spacing():
    assert clean_text('It is n\'t " best " , really ( no ) .') == 'It isn\'t "best", really (no).'
    assert clean_text("  a   b \n c ") == "a b c"


def test_rows_to_frame_pairs_answers_and_skips_empty():
    rows = [
        {"human_answers": ["h1", "h2"], "chatgpt_answers": ["a1"]},
        {"human_answers": [""], "chatgpt_answers": ["a2"]},
    ]
    df = rows_to_frame(rows, "x")
    assert list(df.label) == [HUMAN, AI]
    assert list(df.text) == ["h1", "a1"]


def _frame(n=100):
    return pd.DataFrame(
        [{"question_id": f"q{i}", "text": f"t{i}{l}", "label": l} for i in range(n) for l in (HUMAN, AI)]
    )


def test_split_keeps_questions_together():
    train, test = split_by_question(_frame(), test_size=0.2, seed=0)
    assert not set(train.question_id) & set(test.question_id)
    assert len(test) == 40


def test_imbalanced_has_five_percent_humans():
    imb = make_imbalanced(_frame(1000), 0.05, seed=0)
    assert (imb.label == AI).sum() == 1000
    assert round((imb.label == HUMAN).mean(), 3) == 0.05
