"""Gemma Scope 2 sparse autoencoders: loading one, encoding with it, and ranking its features.

A sparse autoencoder (SAE) rewrites one residual-stream vector (2,560 numbers for Gemma 3 4B)
as a few active "features" out of many (16k to 1M). Each feature has an encoder row, which
decides how strongly it fires, and a decoder row, the direction it adds back. Gemma Scope 2's
SAEs are JumpReLU SAEs: a feature's activation is its pre-activation if that is above a learned
threshold, and zero otherwise.

The weights are read straight from Google's `params.safetensors` at a pinned commit, so the
encoder below is all there is. Step 6 checks it against SAELens 6.59.1, which loads the same
file (`gemma_3_sae_huggingface_loader` in sae_lens/loading/pretrained_sae_loaders.py, and
`JumpReLUSAE.encode` in sae_lens/saes/jumprelu_sae.py: no input normalisation, no decoder bias
subtracted from the input).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SCOPE_REPO = "google/gemma-scope-2-4b-it"
# The commit of google/gemma-scope-2-4b-it on the Hub that these steps pin (9 January 2026).
SCOPE_REVISION = "3e94b68be95290aada5b7525cf431d3040f81bb1"
# resid_post SAEs exist at these four layers (25%, 50%, 65% and 85% of the 34 blocks), in widths
# 16k, 65k, 262k and 1m and with a small, medium or big L0 (Gemma Scope 2's model card).
SCOPE_LAYERS = (9, 17, 22, 29)
# SAELens's name for the same set (its pretrained_saes.yaml, version 6.59.1).
SAE_LENS_RELEASE = "gemma-scope-2-4b-it-res"


def sae_id(layer: int, width: str = "65k", l0: str = "medium") -> str:
    """The folder name inside resid_post/, which is also SAELens's sae_id."""
    return f"layer_{layer}_width_{width}_l0_{l0}"


def neuronpedia_url(layer: int, width: str, feature: int) -> str:
    """Neuronpedia's page for a feature, where it shows top activations and an explanation.

    SAELens 6.59.1 lists Neuronpedia pages for the medium-L0 SAEs of widths 16k, 65k and 262k.
    """
    return f"https://www.neuronpedia.org/gemma-3-4b-it/{layer}-gemmascope-2-res-{width}/{feature}"


@dataclass
class JumpReLUSAE:
    w_enc: torch.Tensor  # (d_model, d_sae)
    b_enc: torch.Tensor  # (d_sae,)
    threshold: torch.Tensor  # (d_sae,)
    w_dec: torch.Tensor  # (d_sae, d_model)
    b_dec: torch.Tensor  # (d_model,)

    @property
    def d_sae(self) -> int:
        return self.w_enc.shape[1]

    def to(self, device: str) -> JumpReLUSAE:
        return JumpReLUSAE(*(t.to(device) for t in self.tensors()))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.w_enc, self.b_enc, self.threshold, self.w_dec, self.b_dec

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Feature activations for residual vectors x of shape (..., d_model).

        pre = x @ w_enc + b_enc; a feature keeps its pre-activation where that is above its
        threshold (and above zero) and is zero elsewhere. Computed in float32.
        """
        # BEGIN SOLUTION
        pre = x.float() @ self.w_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)
        # END SOLUTION

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        """The reconstruction: each active feature's decoder row times its activation, plus
        the decoder bias."""
        return acts @ self.w_dec + self.b_dec


def load_sae(layer: int, width: str = "65k", l0: str = "medium", device: str = "cpu"):
    """One resid_post SAE from google/gemma-scope-2-4b-it, and its config.json as a dict."""
    import json

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    folder = f"resid_post/{sae_id(layer, width, l0)}"
    get = lambda name: hf_hub_download(SCOPE_REPO, f"{folder}/{name}", revision=SCOPE_REVISION)  # noqa: E731
    with open(get("config.json")) as f:
        config = json.load(f)
    p = load_file(get("params.safetensors"))
    sae = JumpReLUSAE(p["w_enc"], p["b_enc"], p["threshold"], p["w_dec"], p["b_dec"])
    return sae.to(device), config


def fraction_unexplained(x: torch.Tensor, recon: torch.Tensor) -> float:
    """How much of the variance of x the reconstruction misses (0 is perfect)."""
    x, recon = x.float(), recon.float()
    return float(((x - recon) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())


@torch.no_grad()
def pooled_features(sae: JumpReLUSAE, acts: list[torch.Tensor], device: str) -> dict:
    """Each text's SAE features, pooled over its tokens, skipping the first token (<bos>).

    `acts` holds one (n_tokens, d_model) tensor per text. Returns float32 CPU tensors of shape
    (n_texts, d_sae): "max" (the strongest activation anywhere in the text), "mean" (the
    average over tokens) and "last" (the last token), plus "l0" (active features per token)
    and "fvu" (the fraction of variance the SAE fails to reconstruct) over all tokens.
    <bos> is skipped because its residual vector is much larger than any other token's.
    """
    out = {"max": [], "mean": [], "last": []}
    l0, sq_err, total = [], 0.0, []
    for a in acts:
        x = a[1:].to(device)
        f = sae.encode(x)
        out["max"].append(f.max(0).values.cpu())
        out["mean"].append(f.mean(0).cpu())
        out["last"].append(f[-1].cpu())
        l0.append((f > 0).float().sum(1).cpu())
        sq_err += float(((x.float() - sae.decode(f)) ** 2).sum())
        total.append(x.float().cpu())
    allx = torch.cat(total)
    variance = float(((allx - allx.mean(0)) ** 2).sum())
    pooled = {k: torch.stack(v) for k, v in out.items()}
    return {**pooled, "l0": float(torch.cat(l0).mean()), "fvu": sq_err / variance}


def rank_features(pos: np.ndarray, neg: np.ndarray, min_rate: float = 0.5) -> list[dict]:
    """Features that fire more on the positive texts than on the negative ones, best first.

    `pos` and `neg` are (n_texts, d_sae) arrays of one pooled activation per text (step 6 uses
    each text's maximum). A feature is kept if it fires (is above zero) on at least `min_rate`
    of the positive texts. Kept features are ranked by the area under the ROC curve of their
    activation as a score for "positive" (1 means every positive text beats every negative
    one), with ties broken by the larger difference in mean activation. Returns one dict per
    kept feature: index, auc, rate_pos, rate_neg, mean_pos, mean_neg.
    """
    # BEGIN SOLUTION
    rate_pos, rate_neg = (pos > 0).mean(0), (neg > 0).mean(0)
    mean_pos, mean_neg = pos.mean(0), neg.mean(0)
    rows = []
    for i in np.flatnonzero(rate_pos >= min_rate):
        rows.append(
            {
                "index": int(i),
                "auc": auc(pos[:, i], neg[:, i]),
                "rate_pos": float(rate_pos[i]),
                "rate_neg": float(rate_neg[i]),
                "mean_pos": float(mean_pos[i]),
                "mean_neg": float(mean_neg[i]),
            }
        )
    rows.sort(key=lambda r: (r["auc"], r["mean_pos"] - r["mean_neg"]), reverse=True)
    return rows
    # END SOLUTION


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """The chance that a random positive scores above a random negative (ties count half)."""
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)
