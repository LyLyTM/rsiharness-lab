"""10 exact tables for rsiharness-lab.  Run: python3 benchmarks/run.py"""

import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rsiharness.core import (  # noqa: E402
    census,
    census_interaction,
    census_noisy_pool,
    census_transfer,
    census_validation,
    gate_always,
    gate_margin,
    gate_never,
    gate_nonstrict,
    joint_lift_distribution,
    make_oracle_proposer,
    null_pool,
    proposer_best_of_k,
    proposer_fixed_origin,
    proposer_greedy,
    proposer_mixture,
    proposer_two_flip,
    step_census,
)


def fmt(x):
    return f"{float(x):.4f}"


def row(name, r, keys=("exp_train_lift", "exp_held_lift", "p_held_negative")):
    print(f"  {name:<34}" + " ".join(f"{k}={fmt(r[k])}" for k in keys))


print("Table 1: one proposed flip from the origin (rho=1/2)")
for delta, slot in sorted(step_census().items()):
    print(f"  train_delta={delta:+d} p={fmt(slot['p'])} "
          f"E[held_delta]={fmt(slot['exp_held'])} "
          f"P(held<0)={fmt(slot['p_held_negative'])} "
          f"P(held>0)={fmt(slot['p_held_positive'])}")

print("\nTable 2: train/held-out agreement rho (m=4, R=5, uniform proposer)")
for rho in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
    row(f"rho={rho}", census(rho=rho),
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "p_held_positive", "p_any_harmful_on"))

print("\nTable 3: rounds R (rho=1/2)")
for rounds in (1, 2, 3, 5, 8, 12, 20):
    row(f"R={rounds}", census(rounds=rounds),
        ("exp_train_lift", "exp_held_lift", "p_held_negative", "p_unchanged"))

print("\nTable 4: acceptance gates (rho=1/2, R=5)")
row("strict >0", census(), ("exp_train_lift", "exp_held_lift",
    "p_held_negative", "exp_accepted", "p_unchanged"))
row("non-strict >=0", census(gate=gate_nonstrict),
    ("exp_train_lift", "exp_held_lift", "p_held_negative",
     "exp_accepted", "p_unchanged"))
row("always accept", census(gate=gate_always),
    ("exp_train_lift", "exp_held_lift", "p_held_negative",
     "exp_accepted", "p_unchanged"))
row("never accept", census(gate=gate_never),
    ("exp_train_lift", "exp_held_lift", "p_held_negative",
     "exp_accepted", "p_unchanged"))
row("two-flip strict", census(proposer=proposer_two_flip),
    ("exp_train_lift", "exp_held_lift", "p_held_negative",
     "exp_accepted", "p_unchanged"))
row("two-flip margin>=2",
    census(proposer=proposer_two_flip, gate=gate_margin(2)),
    ("exp_train_lift", "exp_held_lift", "p_held_negative",
     "exp_accepted", "p_unchanged"))

print("\nTable 5: proposers (rho=1/2, R=5, strict gate)")
row("uniform (evolving)", census(),
    ("exp_train_lift", "exp_held_lift", "p_held_negative", "p_any_harmful_on"))
row("fixed-origin (no inheritance)", census(proposer=proposer_fixed_origin),
    ("exp_train_lift", "exp_held_lift", "p_held_negative", "p_any_harmful_on"))
row("greedy train", census(proposer=proposer_greedy),
    ("exp_train_lift", "exp_held_lift", "p_held_negative", "p_any_harmful_on"))
row("oracle held-out", census(proposer_factory=make_oracle_proposer),
    ("exp_train_lift", "exp_held_lift", "p_held_negative", "p_any_harmful_on"))
for k in (2, 3, 4):
    row(f"best-of-{k} candidates", census(proposer=proposer_best_of_k(k)),
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "p_any_harmful_on"))
for q in (F(1, 4), F(1, 2), F(3, 4)):
    row(f"skill mixture q={q}", census(proposer=proposer_mixture(q)),
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "p_any_harmful_on"))

print("\nTable 6: conditional on realised train lift (rho=1/2, R=5)")
jd = joint_lift_distribution()
for tl in sorted({t for t, _h in jd}):
    tot = sum(p for (t, h), p in jd.items() if t == tl)
    exp_held = sum(p * h for (t, h), p in jd.items() if t == tl) / tot
    p_neg = sum(p for (t, h), p in jd.items() if t == tl and h < 0) / tot
    print(f"  train_lift={tl} p={fmt(tot)} E[held_lift]={fmt(exp_held)} "
          f"P(held<0)={fmt(p_neg)}")

print("\nTable 7: evaluation noise and candidate pools (rho=1/2, R=5)")
for eps in (F(1, 20), F(1, 10), F(1, 5), F(3, 10)):
    row(f"uniform proposer noise={eps}", census(noise=eps),
        ("exp_train_lift", "exp_held_lift", "p_held_negative", "exp_accepted"))
for k in (1, 2, 3, 4):
    r = census_noisy_pool(k=k, eps=F(1, 10))
    row(f"noisy pool k={k} eps=1/10", r,
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "exp_accepted", "exp_observed_accepted", "exp_true_accepted"))
    n = null_pool(k)
    print(f"    null landscape k={k}: P(spurious accept)={fmt(n['p_accept'])} "
          f"E[observed|accept]={fmt(n['exp_observed_given_accept'])} (true=0)")

print("\nTable 8: validation-split gate (m=3, R=5, rho=rho_val=1/2)")
for name, kwargs in (
        ("train only", dict(mode="train_only")),
        ("both, val~train", dict(mode="both", val_source="train")),
        ("val only, val~train", dict(mode="val_only", val_source="train")),
        ("both, val~held-out", dict(mode="both", val_source="held")),
        ("val only, val~held-out", dict(mode="val_only", val_source="held"))):
    row(name, census_validation(**kwargs),
        ("exp_train_lift", "exp_held_lift", "p_held_negative", "exp_accepted"))

print("\nTable 9: interactions, transfer, patience, scale")
for kind in ("uniform", "greedy", "two_flip"):
    row(f"interaction m=3 {kind}", census_interaction(proposer_kind=kind),
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "p_train_optimal", "exp_train_gap_to_optimal"))
for mix in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
    row(f"transfer centred mix={mix}",
        census_transfer(held_mix=mix, target_centered=True),
        ("exp_train_lift", "exp_held_lift", "p_held_negative"))
for patience in (1, 2, 3):
    row(f"patience={patience} (R=12)",
        census(rounds=12, stop_after_rejections=patience),
        ("exp_train_lift", "exp_held_lift", "p_held_negative", "exp_evals"))
row("no patience (R=12)", census(rounds=12),
    ("exp_train_lift", "exp_held_lift", "p_held_negative", "exp_evals"))
for m in (2, 3, 4, 5):
    row(f"scale m={m} R={2 * m}", census(m=m, rounds=2 * m),
        ("exp_train_lift", "exp_held_lift", "p_held_negative",
         "p_any_harmful_on"))

print("\nTable 10: headline census (m=4, R=5, rho=1/2, uniform, strict)")
r = census()
for key in sorted(r):
    print(f"  {key} = {r[key]} = {fmt(r[key])}")
