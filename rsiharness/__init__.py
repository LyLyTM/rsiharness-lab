"""rsiharness-lab: exact census/DP model of harness self-improvement
under a training-score acceptance gate, measured on held-out tasks."""

from .core import (  # noqa: F401
    census,
    census_interaction,
    census_noisy_pool,
    census_transfer,
    census_validation,
    gate_always,
    gate_margin,
    gate_never,
    gate_nonstrict,
    gate_strict,
    joint_lift_distribution,
    make_oracle_proposer,
    null_pool,
    proposer_best_of_k,
    proposer_fixed_origin,
    proposer_greedy,
    proposer_mixture,
    proposer_two_flip,
    proposer_uniform,
    run_dp,
    step_census,
)

__version__ = "0.1.0"
