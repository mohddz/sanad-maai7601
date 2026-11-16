from sanad.evaluation.metrics import outcome_delta, prf


def test_prf():
    m = prf(["a", "b", "c"], ["b", "c", "d", "e"])
    assert m["tp"] == 2
    assert m["precision"] == 2 / 3
    assert m["recall"] == 0.5


def test_prf_empty():
    assert prf([], [])["f1"] == 0.0


def test_outcome_delta():
    assert outcome_delta({"x": 5.0, "y": 1.0}, {"x": 3.0}) == {"x": -2.0}
