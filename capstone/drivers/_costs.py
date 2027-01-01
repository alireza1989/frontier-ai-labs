"""How the run stage charges a trial and when it stops for the API cap. Standard library only,
so the capstone's tests can check it without Harbor.

Harbor stores no usage for a trial that ends in an error, so its record is short of what was
spent: lab 11's runs recorded $8.82 where its agents' own logs add up to $9.43 (lab 11's
step 3 audit, results/step3_job_audit.json). Like that audit, a trial is charged Harbor's cost
when Harbor has one, else the cost of the model replies in the agent's trajectory.jsonl, else,
with nothing logged either, the up-front estimate per trial, so the cap never counts it as free.
"""

from __future__ import annotations


def trial_cost(
    kind: str,
    recorded: float | None,
    errored: bool,
    logged: float,
    usd_per_trial: float,
    gpu_share: float,
) -> tuple[float, str]:
    """A trial's dollars and where they came from."""
    if kind != "api":
        return gpu_share, "share of the job's GPU time"
    if recorded is not None and not errored:
        return recorded, "harbor"
    if logged > 0:
        return logged, "agent log"
    return usd_per_trial, "estimate (nothing recorded or logged)"


def may_start(spent: float, n_tasks: int, usd_per_trial: float, max_usd: float | None) -> bool:
    """True if a job of `n_tasks` trials, each at the estimate, still fits under the cap."""
    return max_usd is None or spent + n_tasks * usd_per_trial <= max_usd
