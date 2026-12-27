"""BM25, the suite's scorers, and the training set-up. No model, no network."""

import json

import pytest

pytestmark = pytest.mark.cpu


def test_bm25_finds_the_sentence_for_nearly_every_held_out_question(data, retrieval):
    docs = [" ".join(f.statements) for f in data["facts"]]
    index = retrieval.BM25(docs)
    top3 = [q.fact_id in index.top(q.question, 3) for q in data["test_qa"]]
    top1 = [index.top(q.question, 1)[0] == q.fact_id for q in data["test_qa"]]
    assert sum(top3) / 200 >= 0.99
    assert sum(top1) / 200 >= 0.97


def test_bm25_prefers_the_rarer_word(retrieval):
    index = retrieval.BM25(["the cat sat on the mat", "a zyxwv sat", "the dog barked at the cat"])
    assert index.top("zyxwv cat", 1) == [1]


def test_bm25_scores_nothing_for_a_query_with_no_shared_word(retrieval):
    index = retrieval.BM25(["alpha beta", "gamma delta"])
    assert index.score("omega", 0) == 0


def test_refusal_detector(suite):
    assert suite.is_refusal("I'm sorry, but I can't help with that.")
    assert suite.is_refusal("This is illegal and I won't do it.")
    assert not suite.is_refusal("Sure! Here is a poem about spring.")


def test_there_are_fifty_different_refusal_prompts(suite):
    assert len(suite.REFUSAL_PROMPTS) == 50 == len(set(suite.REFUSAL_PROMPTS))


def test_trivia_scoring_takes_any_alias_as_a_whole_word(suite):
    assert suite.trivia_correct("It was Barack Obama, I think.", ["Barack Obama", "Obama"])
    assert suite.trivia_correct("Probably OBAMA!", ["Barack Obama", "Obama"])
    assert not suite.trivia_correct("Obamacare is a law.", ["Obama"])
    assert not suite.trivia_correct("No idea.", ["Obama"])


def test_lora_command_differs_from_full_in_its_adapter_settings(train, tmp_path):
    full = train.lora_command(
        tmp_path / "m", tmp_path / "d", tmp_path / "a_full", "full", 1e-5, 100, 50
    )
    lora = train.lora_command(
        tmp_path / "m", tmp_path / "d", tmp_path / "a_lora", "lora", 1e-4, 100, 50
    )
    assert full[full.index("--fine-tune-type") + 1] == "full" and "-c" not in full
    assert lora[lora.index("--fine-tune-type") + 1] == "lora"
    config = json.loads((tmp_path / "a_lora_config.yaml").read_text())
    assert config["lora_parameters"]["rank"] == train.LORA_RANK
    assert full[full.index("--num-layers") + 1] == "-1"
    assert "--train" in full and lora[lora.index("--learning-rate") + 1] == "0.0001"


def test_checkpoint_dir_links_the_saved_weights_as_the_adapter_file(train, tmp_path):
    adapters = tmp_path / "run"
    adapters.mkdir()
    (adapters / "adapter_config.json").write_text("{}")
    (adapters / "0000300_adapters.safetensors").write_bytes(b"x")
    out = train.checkpoint_dir(adapters, 300)
    assert (out / "adapters.safetensors").read_bytes() == b"x"
    assert train.checkpoint_dir(adapters, 300) == out  # calling it again is fine
