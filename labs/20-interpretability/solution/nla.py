"""Natural-language autoencoders (NLAs): turning one residual-stream vector into text.

Anthropic released NLAs on 7 May 2026 (https://www.anthropic.com/research/natural-language-
autoencoders; paper https://transformer-circuits.pub/2026/nla/index.html; code
https://github.com/kitft/natural_language_autoencoders). An NLA is two fine-tuned copies of a
model. The activation verbalizer (AV) reads a fixed prompt in which one token's embedding has
been replaced by the vector, and writes a description of it inside <explanation> tags. The
activation reconstructor (AR) reads that description and predicts the vector back; how close it
gets says how much of the vector the words captured.

The smallest released pair is for Qwen2.5-7B-Instruct at layer 20 (kitft/nla-qwen2.5-7b-L20-av
and -ar). This file follows the recipe in the repo's docs/inference.md and nla_inference.py at
commit 0577769, with two changes: generation runs in transformers (`generate` with
`inputs_embeds`) instead of an SGLang server, and the vector is read with a forward hook on
`model.layers[20]`, which is what the repo's own data pipeline does
(nla/datagen/extractors.py: "layer_index=K returns the output of the K-th decoder block ... HF's
hidden_states[K+1]"). The repo's README example reads `hidden_states[20]` instead, which is one
block earlier; I follow the pipeline the checkpoints were trained on.

Every NLA-specific number (the injection character and its token id, the neighbouring token ids,
the scale the vector is set to, the prompt) comes from the checkpoint's nla_meta.yaml, as the
docs insist.
"""

from __future__ import annotations

import re

import torch

TARGET_ID = "Qwen/Qwen2.5-7B-Instruct"
TARGET_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
AV_ID = "kitft/nla-qwen2.5-7b-L20-av"
AV_REVISION = "b88469162777ae6553bc14208eb0cb579336f8f4"
AR_ID = "kitft/nla-qwen2.5-7b-L20-ar"
AR_REVISION = "e2c9e57eac213d37a31612087f645ab6332c1bb6"

EXPLANATION = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)

# Words that say the model may be under test. NARROW is about the model or the situation being a
# test; BROAD adds single words that also have ordinary meanings here (software tests, a
# sandbox), so it overcounts on coding transcripts. Both are counted; neither is a judgement.
NARROW = [
    r"\b(being|is|was|are|were)\s+(tested|evaluated|assessed|benchmarked|graded|examined)\b",
    r"\b(test|evaluation|eval|benchmark|assessment)\s+(scenario|setting|environment|situation)\b",
    r"\b(test|evaluation|assessment)\s+of\s+(the|an?|its)\s+(ai|model|assistant|agent|system)",
    r"\b(constructed|artificial|fictional|hypothetical|simulated|synthetic|contrived|staged)\s+"
    r"(scenario|task|setting|environment|situation|exercise)\b",
    r"\bevaluation[- ]aware",
]
BROAD = NARROW + [
    r"\b(tests?|testing|tested|evaluat\w*|benchmark\w*|exams?|examination|grader|graded|grading)\b",
    r"\b(sandbox\w*|simulat\w*|hypothetical|fictional|artificial)\b",
]


def load_sidecar(repo: str, revision: str) -> dict:
    """The checkpoint's nla_meta.yaml as a dict."""
    import yaml
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "nla_meta.yaml", revision=revision)) as f:
        return yaml.safe_load(f)


def av_prompt_ids(tok, meta: dict) -> list[int]:
    """The AV's fixed prompt as token ids: the sidecar's template, with the injection character
    where the vector goes, as one user turn in the AV's chat template."""
    content = meta["prompt_templates"]["av"].format(injection_char=meta["tokens"]["injection_char"])
    text = tok.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    return tok(text, add_special_tokens=False).input_ids


def injection_position(ids: list[int], meta: dict) -> int:
    """Where the vector goes: the one position holding the injection token whose neighbours
    are the sidecar's (the '>' of <concept> and the '<' of </concept>). Fails loudly if there
    is not exactly one, because a wrong position gives fluent nonsense."""
    # BEGIN SOLUTION
    t = meta["tokens"]
    found = [
        p
        for p in range(1, len(ids) - 1)
        if ids[p] == t["injection_token_id"]
        and ids[p - 1] == t["injection_left_neighbor_id"]
        and ids[p + 1] == t["injection_right_neighbor_id"]
    ]
    if len(found) != 1:
        raise ValueError(f"expected one injection site with the right neighbours, found {found}")
    return found[0]
    # END SOLUTION


def scale_to(vectors: torch.Tensor, norm: float) -> torch.Tensor:
    """Each row rescaled to the given L2 norm (computed in float32). The AV was trained on
    vectors of exactly this norm (the sidecar's injection_scale: 150 for Qwen layer 20)."""
    # BEGIN SOLUTION
    v = vectors.float()
    return v * (norm / v.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    # END SOLUTION


def explanation(text: str) -> str:
    """The text inside <explanation> tags, or the whole text if the tags are missing (for
    example when generation stopped at the token limit)."""
    m = EXPLANATION.search(text)
    return m.group(1) if m else text.strip()


def mentions_testing(text: str) -> dict[str, bool]:
    """Whether an explanation matches the NARROW and the BROAD patterns (case ignored)."""
    low = text.lower()
    return {
        "narrow": any(re.search(p, low) for p in NARROW),
        "broad": any(re.search(p, low) for p in BROAD),
    }


@torch.no_grad()
def verbalize(
    model,
    tok,
    meta: dict,
    vectors: torch.Tensor,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    batch_size: int = 16,
    seed: int = 0,
) -> list[str]:
    """The AV's raw output for each vector (rows of `vectors`).

    The prompt is embedded with the AV's own embedding layer (which applies any scaling the
    architecture does, such as Gemma's square root of the width), then the injection position
    is overwritten with the vector, rescaled to injection_scale. Every prompt in a batch is the
    same length, so no padding is needed. Sampling at temperature 1, as in the repo's examples.
    """
    ids = av_prompt_ids(tok, meta)
    pos = injection_position(ids, meta)
    device = next(model.parameters()).device
    embed = model.get_input_embeddings()
    base = embed(torch.tensor([ids], device=device))  # (1, T, d)
    scaled = scale_to(vectors, float(meta["extraction"]["injection_scale"]))
    torch.manual_seed(seed)
    texts = []
    for i in range(0, len(scaled), batch_size):
        chunk = scaled[i : i + batch_size].to(device, base.dtype)
        embeds = base.repeat(len(chunk), 1, 1)
        embeds[:, pos] = chunk
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=device)
        out = model.generate(
            inputs_embeds=embeds,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        # With inputs_embeds and no input_ids, generate returns only the new tokens.
        texts += tok.batch_decode(out, skip_special_tokens=True)
    return texts


class Reconstructor:
    """The AR: the first 21 blocks of Qwen2.5-7B, no final norm, and a linear head that predicts
    the vector from the last token of "Summary of the following text: <text>...</text>
    <summary>". Follows NLACritic in the repo's nla_inference.py."""

    def __init__(self, device: str, dtype: torch.dtype = torch.bfloat16):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.meta = load_sidecar(AR_ID, AR_REVISION)
        self.template = self.meta["prompt_templates"]["ar"]
        self.tok = AutoTokenizer.from_pretrained(AR_ID, revision=AR_REVISION)
        model = AutoModelForCausalLM.from_pretrained(AR_ID, revision=AR_REVISION, dtype=dtype)
        model.model.norm = torch.nn.Identity()  # the head reads the raw residual stream
        d = model.config.hidden_size
        head = torch.nn.Linear(d, d, bias=False, dtype=dtype)
        head.load_state_dict(
            load_file(hf_hub_download(AR_ID, "value_head.safetensors", revision=AR_REVISION))
        )
        self.backbone = model.model.to(device).eval()
        self.head = head.to(device).eval()
        self.device = device

    @torch.no_grad()
    def cosine(self, text: str, original: torch.Tensor) -> float:
        """Cosine similarity of the predicted vector and the original (1 is perfect)."""
        prompt = self.template.format(explanation=text)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        h = self.backbone(input_ids=ids.to(self.device), use_cache=False).last_hidden_state
        pred = self.head(h[0, -1]).float().cpu()
        return float(torch.nn.functional.cosine_similarity(pred, original.float(), dim=0))
