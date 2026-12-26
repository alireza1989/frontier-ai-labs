"""Turn routing logs into the numbers step 3 plots and tests. NumPy only.

A routing log is an int array `experts` of shape (tokens, layers, k): the k experts each
token went to in each layer. A distribution over experts here is always "the share of
the routing choices that went to each expert": counts over tokens and over the k
choices, divided by their total, so it adds up to 1.
"""

from __future__ import annotations

import itertools

import numpy as np


def usage(experts: np.ndarray, n_experts: int) -> np.ndarray:
    """(layers, n_experts): the share of tokens sent to each expert in each layer.

    A token counts once for each of its k experts, so each row adds up to k, and a
    perfectly balanced layer gives every expert k / n_experts (1/8 for OLMoE's 8 of 64).
    """
    # BEGIN SOLUTION
    tokens, layers, _ = experts.shape
    out = np.zeros((layers, n_experts))
    for layer in range(layers):
        out[layer] = np.bincount(experts[:, layer].ravel(), minlength=n_experts)
    return out / tokens
    # END SOLUTION


def overlap(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """How alike two distributions over experts are: the sum over experts of min(p, q).

    p and q are counts or shares over the last axis; normalize each to add up to 1
    first. The result is 1 for identical distributions and 0 when no expert is used by
    both; it equals 1 minus the total variation distance. Leading axes (such as layers)
    are kept.
    """
    # BEGIN SOLUTION
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    return np.minimum(p, q).sum(axis=-1)
    # END SOLUTION


def domain_similarity(by_domain: dict[str, np.ndarray]) -> np.ndarray:
    """(layers,): the mean overlap of the domains' usage, over every pair of domains."""
    pairs = list(itertools.combinations(by_domain.values(), 2))
    return np.mean([overlap(a, b) for a, b in pairs], axis=0)


def split_half_similarity(experts: np.ndarray, n_experts: int, window: int) -> np.ndarray:
    """(layers,): the overlap between the usage of a domain's even and odd windows.

    Two samples of the same text never route identically, because they are different
    tokens. This is how alike two halves of one domain are: the most two different
    domains of half the size could be expected to agree.
    """
    per_window = experts.reshape(-1, window, *experts.shape[1:])
    even = per_window[0::2].reshape(-1, *experts.shape[1:])
    odd = per_window[1::2].reshape(-1, *experts.shape[1:])
    return overlap(usage(even, n_experts), usage(odd, n_experts))


def expert_domain_shares(by_domain: dict[str, np.ndarray]) -> np.ndarray:
    """(domains, layers, n_experts): of the tokens an expert got, the share from each
    domain. With equal token counts per domain, an expert indifferent to domain gets
    1 / domains from each."""
    stacked = np.stack(list(by_domain.values()))
    return stacked / np.maximum(stacked.sum(axis=0, keepdims=True), 1e-12)


def token_distributions(
    ids: np.ndarray, experts: np.ndarray, token: int, n: int, n_experts: int, rng
) -> np.ndarray | None:
    """(layers, n_experts) counts of where n randomly drawn occurrences of `token` went,
    or None if it occurs fewer than n times."""
    where = np.flatnonzero(ids == token)
    if len(where) < n:
        return None
    pick = rng.choice(where, size=n, replace=False)
    return usage(experts[pick], n_experts)


def same_token_test(
    ids: dict[str, np.ndarray],
    experts: dict[str, np.ndarray],
    n_experts: int,
    n: int = 40,
    max_tokens: int = 60,
    seed: int = 0,
) -> dict:
    """Does a token route the same way wherever it appears?

    For tokens that occur at least 2n times in at least two domains (the max_tokens
    most frequent such tokens), every comparison uses exactly n occurrences on each
    side, so all three are equally noisy:

    - "same token, same domain": two disjoint samples of the token in one domain. The
      most alike two samples can be.
    - "same token, other domain": the token in one domain against the same token in
      another.
    - "other token, same domain": two different tokens of the list, in one domain.

    If routing follows the token rather than the domain, the middle one is close to the
    first and well above the third. Returns per-layer means of each, and per pair of
    (token, domains) the overlap and the overlap of its same-domain samples.
    """
    rng = np.random.default_rng(seed)
    domains = list(ids)
    counts = {d: np.bincount(ids[d], minlength=1) for d in domains}
    common = {}
    for d in domains:
        for t in np.flatnonzero(counts[d] >= 2 * n):
            common.setdefault(int(t), []).append(d)
    shared = [t for t, ds in common.items() if len(ds) >= 2]
    shared.sort(key=lambda t: -sum(counts[d][t] for d in common[t]))
    shared = shared[:max_tokens]

    same_domain, other_domain, other_token = [], [], []
    pairs = []
    for t in shared:
        dists = {}
        for d in common[t]:
            where = rng.permutation(np.flatnonzero(ids[d] == t))
            a, b = where[:n], where[n : 2 * n]
            ua, ub = usage(experts[d][a], n_experts), usage(experts[d][b], n_experts)
            same_domain.append(overlap(ua, ub))
            dists[d] = (ua, ub)
        for d1, d2 in itertools.combinations(common[t], 2):
            o = overlap(dists[d1][0], dists[d2][0])
            other_domain.append(o)
            pairs.append(
                {
                    "token": t,
                    "domains": [d1, d2],
                    "overlap": o.tolist(),
                    "same_domain_overlap": [
                        overlap(*dists[d1]).tolist(),
                        overlap(*dists[d2]).tolist(),
                    ],
                }
            )
    for d in domains:
        frequent = [t for t in shared if d in common[t]]
        for t1, t2 in itertools.combinations(frequent, 2):
            a = token_distributions(ids[d], experts[d], t1, n, n_experts, rng)
            b = token_distributions(ids[d], experts[d], t2, n, n_experts, rng)
            other_token.append(overlap(a, b))
    layers = next(iter(experts.values())).shape[1]

    def mean(rows: list) -> np.ndarray:  # NaN per layer when there is nothing to compare
        return np.mean(rows, axis=0) if rows else np.full(layers, np.nan)

    return {
        "tokens": shared,
        "n": n,
        "same_token_same_domain": mean(same_domain),
        "same_token_other_domain": mean(other_domain),
        "other_token_same_domain": mean(other_token),
        "comparisons": {
            "same_token_same_domain": len(same_domain),
            "same_token_other_domain": len(other_domain),
            "other_token_same_domain": len(other_token),
        },
        "pairs": pairs,
    }


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """How often two routing logs of the same tokens chose the same experts.

    a, b: (tokens, layers, k). Returns, per layer, the mean share of the k experts the
    two have in common ("overlap") and the share of tokens for which they chose exactly
    the same set ("same_set"), and the same two numbers over all layers.
    """
    k = a.shape[-1]
    common = (a[..., :, None] == b[..., None, :]).any(axis=-1).sum(axis=-1) / k
    same = common == 1.0
    return {
        "overlap_per_layer": common.mean(axis=0).tolist(),
        "same_set_per_layer": same.mean(axis=0).tolist(),
        "overlap": float(common.mean()),
        "same_set": float(same.mean()),
    }
