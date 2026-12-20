import aidetect


def test_labels():
    assert aidetect.LABEL_NAMES == {0: "human", 1: "ai"}
