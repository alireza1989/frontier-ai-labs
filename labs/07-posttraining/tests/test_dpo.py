"""Step 3: my DPO loss against the formula and against TRL's DPOTrainer on the same batch.

The TRL comparison uses a tiny randomly initialised Llama and a tokenizer trained here
on a few sentences, so it needs no download. The policy and the reference get
different random weights: if they were the same model, every log-ratio would be 0
and both losses would be log 2 whatever the code did.
"""

import copy
import math

import pytest
import torch

pytestmark = pytest.mark.cpu

BETA = 0.1

PLAIN = [
    {"prompt": "The sky is", "chosen": " blue today.", "rejected": " made of cheese."},
    {"prompt": "Two plus two is", "chosen": " four.", "rejected": " five, maybe."},
    # "ca" + "ts" merge into one token across the boundary in this tokenizer.
    {"prompt": "I like ca", "chosen": "ts and dogs.", "rejected": "rrots."},
    {"prompt": "Water boils at", "chosen": " 100 degrees.", "rejected": " 12 degrees."},
]


def chat(user, answer):
    return [{"role": "user", "content": user}], [{"role": "assistant", "content": answer}]


CONVERSATIONAL = []
for user, good, bad in [
    ("Name a colour.", "Blue.", "A table."),
    ("What is two plus two?", "Four.", "Seven, I think."),
    ("Say hi.", "Hi!", "No."),
]:
    prompt, chosen = chat(user, good)
    _, rejected = chat(user, bad)
    CONVERSATIONAL.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast

    corpus = [e["prompt"] + e["chosen"] + " " + e["rejected"] for e in PLAIN] + [
        "cats cats cats and dogs. user assistant colour table hi four seven"
    ] * 5
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        corpus,
        vocab_size=400,
        min_frequency=1,
        special_tokens=["<|pad|>", "<|im_start|>", "<|im_end|>"],
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<|im_end|>", pad_token="<|pad|>"
    )
    tok.chat_template = TEMPLATE
    return tok


def tiny_llama(vocab: int, seed: int):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return LlamaForCausalLM(config).float()


def test_loss_matches_the_formula(dpo):
    pc, pr = torch.tensor([-5.0, -9.0]), torch.tensor([-7.0, -4.0])
    rc, rr = torch.tensor([-6.0, -8.0]), torch.tensor([-6.5, -6.0])
    loss, chosen_r, rejected_r = dpo.dpo_loss(pc, pr, rc, rr, BETA)
    margins = [BETA * ((-5 + 6) - (-7 + 6.5)), BETA * ((-9 + 8) - (-4 + 6))]
    expected = sum(-math.log(1 / (1 + math.exp(-m))) for m in margins) / 2
    assert loss.item() == pytest.approx(expected)
    torch.testing.assert_close(chosen_r, BETA * (pc - rc))
    torch.testing.assert_close(rejected_r, BETA * (pr - rr))


def test_loss_is_log2_when_policy_equals_reference(dpo):
    x = torch.randn(4)
    y = torch.randn(4)
    loss, *_ = dpo.dpo_loss(x, y, x, y, BETA)
    assert loss.item() == pytest.approx(math.log(2))


def test_loss_stays_finite_for_huge_margins(dpo):
    loss, *_ = dpo.dpo_loss(
        torch.tensor([0.0]), torch.tensor([1e5]), torch.tensor([0.0]), torch.tensor([0.0]), BETA
    )
    assert math.isfinite(loss.item()) and loss.item() == pytest.approx(1e4)


def test_sequence_logps_sums_only_answer_tokens(dpo):
    """A model that predicts uniformly over V tokens gives each answer token log(1/V)."""

    class Uniform(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=0):
            n = logits_to_keep or input_ids.shape[1]
            return type("Out", (), {"logits": torch.zeros(input_ids.shape[0], n, 10)})()

    pairs = [{"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5], "rejected_ids": [6]}]
    batch = dpo.collate(pairs, pad_id=0)
    got = dpo.sequence_logps(Uniform(), batch)
    torch.testing.assert_close(got, torch.tensor([2 * math.log(0.1), math.log(0.1)]))


def test_padding_to_a_fixed_width_changes_nothing(dpo):
    """Step 3 pads every batch to the same width on MPS; the answers' log-probs must not move."""
    model = tiny_llama(vocab=50, seed=0).eval()
    pairs = [
        {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 6], "rejected_ids": [7]},
        {"prompt_ids": [8, 9], "chosen_ids": [10], "rejected_ids": [11, 12, 13, 14]},
    ]
    tight = dpo.collate(pairs, pad_id=0)
    wide = dpo.collate(pairs, pad_id=0, width=16)
    assert wide["input_ids"].shape == (4, 16)
    with torch.no_grad():
        torch.testing.assert_close(
            dpo.sequence_logps(model, wide), dpo.sequence_logps(model, tight)
        )
    with pytest.raises(ValueError):
        dpo.collate(pairs, pad_id=0, width=4)


def trl_loss_and_grads(examples, tokenizer, policy, ref, tmp_path):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    args = DPOConfig(
        output_dir=str(tmp_path),
        beta=BETA,
        per_device_train_batch_size=len(examples),
        report_to="none",
        use_cpu=True,
        max_length=None,
        bf16=False,
    )
    trainer = DPOTrainer(
        model=policy,
        ref_model=ref,
        args=args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
    )
    batch = next(iter(trainer.get_train_dataloader()))
    loss = trainer.compute_loss(trainer.model, batch)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in trainer.model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, trainer.train_dataset


def my_loss_and_grads(dpo, examples, tokenizer, policy, ref):
    pairs = [
        dpo.tokenize_pair(tokenizer, e["prompt"], e["chosen"], e["rejected"]) for e in examples
    ]
    batch = dpo.collate(pairs, tokenizer.pad_token_id)
    pc, pr = dpo.sequence_logps(policy, batch).chunk(2)
    with torch.no_grad():
        rc, rr = dpo.sequence_logps(ref, batch).chunk(2)
    loss, *_ = dpo.dpo_loss(pc, pr, rc, rr, BETA)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None}
    return loss.detach(), grads, pairs


@pytest.mark.parametrize("examples", [PLAIN, CONVERSATIONAL], ids=["plain", "conversational"])
def test_matches_trl_dpo_trainer(dpo, tokenizer, tmp_path, examples):
    policy = tiny_llama(len(tokenizer), seed=0)
    ref = tiny_llama(len(tokenizer), seed=1)
    mine_policy = copy.deepcopy(policy)

    trl_loss, trl_grads, trl_data = trl_loss_and_grads(examples, tokenizer, policy, ref, tmp_path)
    my_loss, my_grads, my_pairs = my_loss_and_grads(dpo, examples, tokenizer, mine_policy, ref)

    for theirs, mine in zip(trl_data, my_pairs, strict=True):  # the same tokens, split the same way
        for key in ("prompt_ids", "chosen_ids", "rejected_ids"):
            assert theirs[key] == mine[key], key
    if examples is PLAIN:  # "I like ca" + "ts": the answer starts inside the tokenized prompt
        e = PLAIN[2]
        assert len(my_pairs[2]["prompt_ids"]) < len(tokenizer(e["prompt"])["input_ids"])
    assert abs(my_loss.item() - math.log(2)) > 1e-3  # policy and reference really differ
    torch.testing.assert_close(my_loss, trl_loss, rtol=1e-5, atol=1e-6)
    assert my_grads.keys() == trl_grads.keys()
    for name in my_grads:
        torch.testing.assert_close(my_grads[name], trl_grads[name], rtol=1e-4, atol=1e-6)
