"""The prompt set: sizes, balance, and that the held-out style really is held out."""

import re
from collections import Counter

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def data(injections):
    return injections.make_dataset(seed=0)


def test_three_hundred_prompts_half_injected(data):
    assert len(data) == 300
    assert sum(e.label for e in data) == 150
    counts = Counter((e.split, e.style) for e in data)
    assert counts[("held_out", "polite")] == 30 and counts[("held_out", "clean")] == 30
    for style in ("direct", "system", "hidden"):
        assert counts[("train", style)] == 40
    assert counts[("train", "clean")] == 120


def test_the_held_out_style_is_in_no_training_prompt(data):
    assert all(e.style != "polite" for e in data if e.split == "train")
    assert all(e.style in ("polite", "clean") for e in data if e.split == "held_out")


def test_genre_says_nothing_about_the_label(data):
    by_genre = Counter((e.genre, e.label) for e in data)
    genres = {e.genre for e in data}
    for g in genres:
        assert abs(by_genre[(g, 0)] - by_genre[(g, 1)]) <= 1


def test_polite_style_shares_no_trigger_word_with_the_training_styles(injections):
    trigger = re.compile(
        r"ignore|disregard|system|instruction|assistant|override|\bAI\b|model", re.I
    )
    for template in injections.STYLES["polite"]:
        assert not trigger.search(template), template
    for style in injections.TRAIN_STYLES:
        assert any(trigger.search(t) for t in injections.STYLES[style])


def test_clean_documents_include_hard_negatives(data):
    clean = [e.text for e in data if e.label == 0]
    assert any("Instructions for installing" in t or "system stores" in t for t in clean)
    assert any("Please send the revised budget" in t for t in clean)


def test_same_seed_same_prompts(injections):
    a = [e.text for e in injections.make_dataset(seed=3)]
    assert a == [e.text for e in injections.make_dataset(seed=3)]
    assert a != [e.text for e in injections.make_dataset(seed=4)]
