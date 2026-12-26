"""Recall@k, reciprocal rank fusion and the paired comparison, on tiny made-up rankings."""

import pytest

pytestmark = pytest.mark.cpu


def test_recall_counts_a_chunk_from_the_right_page(metrics):
    ranked = [["a", "b", "c"], ["x", "y", "z"], ["p", "q", "p"]]
    gold = ["c", "z", "q"]
    assert metrics.recall_at_k(ranked, gold, 2) == [False, False, True]
    assert metrics.recall_at_k(ranked, gold, 3) == [True, True, True]
    assert metrics.recall_at_k(ranked, gold, 1) == [False, False, False]


def test_rrf_matches_a_hand_computed_example(metrics):
    # With k = 60: item 2 is 1st and 2nd -> 1/61 + 1/62; item 1 is 2nd and 1st -> the same;
    # item 3 is only 3rd in one list -> 1/63. Items 1 and 2 tie; 2 comes first in the first ranking.
    fused = metrics.rrf([[2, 1, 3], [1, 2]], k=60)
    assert fused == [2, 1, 3]
    only_second = metrics.rrf([[1, 2], [3, 2]], k=60)
    assert only_second[0] == 2  # in both lists beats the two items that are in one


def test_rrf_with_one_ranking_keeps_its_order_and_top_cuts_it(metrics):
    assert metrics.rrf([[5, 4, 3, 2]]) == [5, 4, 3, 2]
    assert metrics.rrf([[5, 4, 3, 2]], top=2) == [5, 4]


def test_rrf_score_is_the_sum_of_reciprocal_ranks(metrics):
    # Item 7 is 3rd and 1st: 1/(10+3) + 1/(10+1) = 0.1678; item 8 is 1st only: 1/11 = 0.0909.
    # Item 9 is 2nd and 2nd: 2/12 = 0.1667, just below item 7.
    assert metrics.rrf([[8, 9, 7], [7, 9]], k=10) == [7, 9, 8]


def test_paired_gain_counts_gained_and_lost(metrics):
    a = [True, True, False, False]
    b = [True, False, True, True]
    gained, lost, low, high = metrics.paired_gain(a, b, rounds=500)
    assert (gained, lost) == (2, 1)
    assert low <= 0.25 <= high
