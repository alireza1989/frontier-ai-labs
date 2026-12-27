"""The classifier's selection logic, and the brief's rule: keep the top 20%."""

import pytest

pytestmark = pytest.mark.cpu


def test_select_top_keeps_the_best_share_in_original_order(classifier):
    scores = [0.1, 0.9, 0.5, 0.7, 0.2, 0.8, 0.3, 0.4, 0.6, 0.0]
    assert classifier.select_top(scores, 0.2) == [1, 5]  # 0.9 and 0.8, in position order
    assert len(classifier.select_top(scores, 0.5)) == 5


def test_select_top_ties_go_to_the_earlier_document(classifier):
    assert classifier.select_top([1.0, 1.0, 1.0, 1.0, 1.0], 0.4) == [0, 1]


def test_select_top_keeps_one_in_five_of_a_big_list(classifier):
    scores = [(i * 7919) % 1000 / 1000 for i in range(10_000)]
    kept = classifier.select_top(scores, 0.2)
    assert len(kept) == 2000
    assert (
        min(scores[i] for i in kept)
        >= max(scores[i] for i in range(10_000) if i not in set(kept)) - 1e-12
    )


def test_label_threshold_is_three_as_in_fineweb_edu(classifier):
    assert [classifier.to_label(s) for s in (0, 1, 2, 3, 4, 5)] == [0, 0, 0, 1, 1, 1]


def test_words_is_one_lowercase_line_cut_to_a_limit(classifier):
    assert classifier.words("Hello\n\nWORLD  again", limit=2) == "hello world"


def test_precision_at_share(classifier):
    scores = [0.9, 0.8, 0.1, 0.2, 0.7]
    labels = [1, 0, 0, 0, 1]
    assert classifier.precision_at_share(scores, labels, 0.4) == 0.5  # top two are pages 0 and 1


def test_a_small_classifier_learns_a_clear_difference(classifier, tmp_path):
    pytest.importorskip("fasttext")
    texts = ["the theorem proves that every group has an identity element"] * 40 + [
        "buy cheap shoes now free shipping click here"
    ] * 40
    labels = [1] * 40 + [0] * 40
    path = tmp_path / "t.txt"
    classifier.write_training_file(path, texts, labels)
    model = classifier.train(path, threads=1)
    assert classifier.edu_probability(model, "a group has an identity element") > 0.5
    assert classifier.edu_probability(model, "free shipping on cheap shoes") < 0.5


def test_select_top_does_not_lose_one_to_float_rounding(classifier):
    assert len(classifier.select_top(list(range(100)), 0.29)) == 29
