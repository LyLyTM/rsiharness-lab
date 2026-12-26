import unittest
from fractions import Fraction as F

from rsiharness.core import (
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
    run_dp,
    step_census,
)


class TestStepCensus(unittest.TestCase):
    def test_accepted_step_held_distribution(self):
        steps = step_census()
        # A flip the strict gate accepts (train delta +1) still has
        # held-out delta -1 with probability 1/8 at rho=1/2.
        self.assertEqual(steps[1]["p_held_negative"], F(1, 8))
        self.assertEqual(steps[1]["exp_held"], F(5, 8))
        self.assertEqual(steps[-1]["exp_held"], F(-3, 8))
        self.assertEqual(sum(s["p"] for s in steps.values()), 1)

    def test_rho_one_step_is_deterministic(self):
        steps = step_census(rho=F(1))
        self.assertEqual(steps[1]["p_held_negative"], 0)
        self.assertEqual(steps[1]["exp_held"], 1)


class TestCensus(unittest.TestCase):
    def test_base_numbers(self):
        r = census()
        self.assertEqual(r["exp_train_lift"], F(781, 512))
        self.assertEqual(r["exp_held_lift"], F(3905, 4096))
        # Shrinkage: E[held lift] = (rho + (1-rho)/4) * E[train lift].
        self.assertEqual(r["exp_held_lift"], r["exp_train_lift"] * F(5, 8))
        self.assertGreater(r["p_held_negative"], 0)
        # Every negative-lift run passed the training gate.
        self.assertEqual(r["p_held_negative"],
                         r["p_held_negative_train_positive"])

    def test_rho_extremes(self):
        r0 = census(rho=F(0))
        self.assertEqual(r0["exp_held_lift"], r0["exp_train_lift"] / 4)
        r1 = census(rho=F(1))
        self.assertEqual(r1["exp_held_lift"], r1["exp_train_lift"])
        self.assertEqual(r1["p_held_negative"], 0)

    def test_gate_variants(self):
        never = census(gate=gate_never)
        self.assertEqual(never["exp_held_lift"], 0)
        self.assertEqual(never["p_unchanged"], 1)
        always = census(gate=gate_always)
        strict = census()
        self.assertLess(always["exp_train_lift"], strict["exp_train_lift"])
        self.assertGreater(always["p_held_negative"],
                           strict["p_held_negative"])
        nonstrict = census(gate=gate_nonstrict)
        # Accepting zero-delta flips installs extra modules: held lift
        # rises (edits lean helpful) but so does P(negative lift).
        self.assertEqual(nonstrict["exp_train_lift"],
                         strict["exp_train_lift"])
        self.assertGreater(nonstrict["exp_held_lift"],
                           strict["exp_held_lift"])
        self.assertGreater(nonstrict["p_held_negative"],
                           strict["p_held_negative"])

    def test_inheritance_compounds(self):
        evolving = census()
        fixed = census(proposer=proposer_fixed_origin)
        self.assertGreater(evolving["exp_train_lift"],
                           fixed["exp_train_lift"])
        self.assertGreater(fixed["p_held_negative"],
                           evolving["p_held_negative"])

    def test_greedy_and_best_of_k(self):
        greedy = census(proposer=proposer_greedy)
        self.assertEqual(greedy["exp_train_lift"], 2)
        best4 = census(proposer=proposer_best_of_k(4))
        self.assertEqual(best4["exp_train_lift"], greedy["exp_train_lift"])
        best1 = census(proposer=proposer_best_of_k(1))
        self.assertEqual(best1["exp_train_lift"],
                         census()["exp_train_lift"])

    def test_oracle_proposer_still_gated(self):
        oracle = census(proposer_factory=make_oracle_proposer)
        self.assertGreater(oracle["exp_held_lift"],
                           census()["exp_held_lift"])
        # The training gate can still accept a harmful flip when every
        # flip hurts held-out but one helps training.
        self.assertGreater(oracle["p_held_negative"], 0)

    def test_skill_installs_more_harmful_modules(self):
        weak = census(proposer=proposer_mixture(F(0)))
        strong = census(proposer=proposer_mixture(F(1)))
        self.assertGreater(strong["p_any_harmful_on"],
                           weak["p_any_harmful_on"])
        self.assertLess(strong["p_held_negative"],
                        weak["p_held_negative"])

    def test_rounds_saturate(self):
        lifts = [census(rounds=r)["exp_train_lift"] for r in (1, 2, 3, 5, 8)]
        self.assertEqual(lifts, sorted(lifts))
        self.assertLess(census(rounds=20)["exp_train_lift"], 2)

    def test_patience_saves_evals(self):
        patient = census(rounds=12, stop_after_rejections=2)
        self.assertLess(patient["exp_evals"], 12)
        self.assertLess(patient["exp_train_lift"],
                        census(rounds=12)["exp_train_lift"])

    def test_noise_hurts_uniform_proposer(self):
        clean = census()
        noisy = census(noise=F(1, 5))
        self.assertLess(noisy["exp_train_lift"], clean["exp_train_lift"])
        self.assertGreater(noisy["p_held_negative"],
                           clean["p_held_negative"])
        self.assertGreater(noisy["exp_accepted"], clean["exp_accepted"])

    def test_two_flip_margin_gate(self):
        strict = census(proposer=proposer_two_flip)
        margin = census(proposer=proposer_two_flip, gate=gate_margin(2))
        self.assertLess(margin["p_held_negative"],
                        strict["p_held_negative"])
        self.assertLess(margin["exp_held_lift"], strict["exp_held_lift"])


class TestJointDistribution(unittest.TestCase):
    def test_conditional_shrinkage_exact(self):
        jd = joint_lift_distribution()
        self.assertEqual(sum(jd.values()), 1)
        for tl in (1, 2, 3, 4):
            tot = sum(p for (t, h), p in jd.items() if t == tl)
            exp_held = sum(p * h for (t, h), p in jd.items() if t == tl) / tot
            self.assertEqual(exp_held, F(5, 8) * tl)
        # A single accepted revision is the riskiest outcome.
        def p_neg(tl):
            tot = sum(p for (t, h), p in jd.items() if t == tl)
            return sum(p for (t, h), p in jd.items()
                       if t == tl and h < 0) / tot
        self.assertEqual(p_neg(1), F(1, 8))
        self.assertGreater(p_neg(1), p_neg(2))


class TestValidationGate(unittest.TestCase):
    def test_weights_normalised(self):
        r = census_validation(mode="both")
        self.assertEqual(r["total_weight"], 1)

    def test_validation_source_matters(self):
        base = census_validation(mode="train_only")
        val_train = census_validation(mode="both", val_source="train")
        val_held = census_validation(mode="both", val_source="held")
        # Validation agreeing with training only scales the process
        # down: same held/train ratio as the baseline.
        self.assertEqual(val_train["exp_held_lift"] / val_train["exp_train_lift"],
                         base["exp_held_lift"] / base["exp_train_lift"])
        # Validation drawn from the held-out distribution improves the
        # ratio and cuts negative lift sharply.
        self.assertGreater(
            val_held["exp_held_lift"] / val_held["exp_train_lift"],
            base["exp_held_lift"] / base["exp_train_lift"])
        self.assertLess(val_held["p_held_negative"],
                        base["p_held_negative"] / 2)


class TestInteraction(unittest.TestCase):
    def test_weights_and_greedy_optimality(self):
        uniform = census_interaction(proposer_kind="uniform")
        greedy = census_interaction(proposer_kind="greedy")
        self.assertEqual(uniform["total_weight"], 1)
        self.assertGreater(greedy["p_train_optimal"],
                           uniform["p_train_optimal"])
        self.assertLess(greedy["exp_train_gap_to_optimal"],
                        uniform["exp_train_gap_to_optimal"])
        # Reaching the training optimum does not reduce negative
        # held-out lift.
        self.assertGreaterEqual(greedy["p_held_negative"],
                                uniform["p_held_negative"])


class TestTransfer(unittest.TestCase):
    def test_centred_pure_transfer_is_zero_mean(self):
        r = census_transfer(held_mix=F(0), target_centered=True)
        self.assertEqual(r["exp_held_lift"], 0)
        self.assertGreater(r["p_held_negative"], F(1, 4))
        same = census_transfer(held_mix=F(1), target_centered=True)
        self.assertGreater(same["exp_held_lift"], 0)
        self.assertLess(same["p_held_negative"], r["p_held_negative"])


class TestNoisyPool(unittest.TestCase):
    def test_null_pool_winner_curse(self):
        for k in (1, 2, 3, 4):
            r = null_pool(k)
            self.assertEqual(r["p_accept"], 1 - F(9, 10) ** k)
            self.assertEqual(r["exp_observed_given_accept"], 1)

    def test_observed_inflates_true(self):
        r = census_noisy_pool(k=4, eps=F(1, 10))
        self.assertGreater(r["exp_observed_accepted"],
                           r["exp_true_accepted"])
        clean = census_noisy_pool(k=4, eps=F(0))
        self.assertEqual(clean["exp_observed_accepted"],
                         clean["exp_true_accepted"])
        self.assertEqual(clean["exp_train_lift"], 2)


class TestDp(unittest.TestCase):
    def test_dp_distribution_normalised(self):
        dp = run_dp((1, -1, 0, 1), 5)
        self.assertEqual(sum(dp["final"].values()), 1)
        # Strict gate: train score never decreases, final harness only
        # has helpful modules on.
        for harness in dp["final"]:
            self.assertFalse(harness & 0b0010)


if __name__ == "__main__":
    unittest.main()
