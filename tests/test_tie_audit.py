"""Exact tie expectations checked against exhaustive position combinations."""

from itertools import combinations
from statistics import mean

import pytest

from sanad.evaluation.tie_audit import first_gold_bucket


@pytest.mark.parametrize("n,g,offset", [(3, 1, 0), (6, 2, 0), (4, 2, 3), (2, 1, 5)])
def test_expected_first_gold_matches_enumeration(n, g, offset):
    first_ranks = [offset + min(p) for p in combinations(range(1, n + 1), g)]
    result = first_gold_bucket(n, g, offset)
    assert result["expected_mrr_at_5"] == pytest.approx(
        mean(1 / rank if rank <= 5 else 0 for rank in first_ranks)
    )
    assert result["expected_hit_at_5"] == pytest.approx(mean(rank <= 5 for rank in first_ranks))


def test_invalid_bucket_rejected():
    with pytest.raises(ValueError):
        first_gold_bucket(2, 3)
