"""Exact model of harness self-improvement under a training-score gate.

A harness is a bitmask of ``m`` modules.  In the additive model each
module ``i`` has a training effect ``a[i]`` and a held-out effect
``b[i]`` in ``{-1, 0, 1}``; the score of a harness is the sum of the
effects of its switched-on modules.  Each round a proposer suggests a
revision (flip one module, or a variant below) and an acceptance gate
decides whether the revision replaces the current harness.  The gate
sees training effects only (possibly noisily); held-out effects are
used solely to measure the RSI lift, final held-out score minus the
initial one.

Everything is exact: landscapes are enumerated (census) with rational
weights and the harness distribution over rounds is propagated by DP
with ``Fraction`` probabilities.  No Monte Carlo anywhere.

Generative landscape model: module training effects are i.i.d. with
P(a=1)=1/2, P(a=0)=1/4, P(a=-1)=1/4 (proposed edits lean helpful).
The held-out effect equals the training effect with probability
``rho`` and is otherwise redrawn independently from the same
marginal, so ``rho`` dials train/held-out agreement from independent
(0) to identical (1).
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

VALUES = (-1, 0, 1)
MARGINAL = {1: Fraction(1, 2), 0: Fraction(1, 4), -1: Fraction(1, 4)}


def score(effects, harness):
    return sum(e for i, e in enumerate(effects) if harness >> i & 1)


@lru_cache(maxsize=None)
def _score_table(effects):
    return tuple(score(effects, h) for h in range(1 << len(effects)))


def flip_delta(effects, harness, i):
    """Score change from flipping module i in ``harness``."""
    return -effects[i] if harness >> i & 1 else effects[i]


def joint_weight(a, b, rho):
    """Weight of one module's (train, held-out) effect pair."""
    w = MARGINAL[a] * (1 - rho) * MARGINAL[b]
    if a == b:
        w += MARGINAL[a] * rho
    return w


def landscape_weight(a_vec, b_vec, rho):
    w = Fraction(1)
    for a, b in zip(a_vec, b_vec):
        w *= joint_weight(a, b, rho)
    return w


def conditional_dist(a, rho):
    """Distribution of held-out effect b given training effect a."""
    return {b: joint_weight(a, b, rho) / MARGINAL[a] for b in VALUES}


def held_lift_dist(a_vec, harness, rho, origin=0):
    """Exact distribution of held-out lift of ``harness`` vs
    ``origin``, integrating out b (independent across modules given
    a).  Returns (dist over lift, P(any harmful module on),
    E[# harmful modules on])."""
    dist = {0: Fraction(1)}
    p_no_harmful = Fraction(1)
    exp_harmful = Fraction(0)
    for i in range(len(a_vec)):
        on = harness >> i & 1
        was_on = origin >> i & 1
        if on == was_on:
            continue
        sign = 1 if on else -1
        cond = conditional_dist(a_vec[i], rho)
        new = {}
        for v, p in dist.items():
            for b, pb in cond.items():
                new[v + sign * b] = new.get(v + sign * b, Fraction(0)) + p * pb
        dist = new
        if on:
            p_harm = cond[-1]
            exp_harmful += p_harm
            p_no_harmful *= 1 - p_harm
    return dist, 1 - p_no_harmful, exp_harmful


# ---------------------------------------------------------------- gates
# A gate maps (train_delta, observed_delta) -> acceptance probability.
# observed_delta equals train_delta unless evaluation noise is on.

def gate_strict(train_delta, observed_delta):
    return Fraction(1) if observed_delta > 0 else Fraction(0)


def gate_nonstrict(train_delta, observed_delta):
    return Fraction(1) if observed_delta >= 0 else Fraction(0)


def gate_margin(margin):
    def gate(train_delta, observed_delta):
        return Fraction(1) if observed_delta >= margin else Fraction(0)
    return gate


def gate_always(train_delta, observed_delta):
    return Fraction(1)


def gate_never(train_delta, observed_delta):
    return Fraction(0)


# ------------------------------------------------------------ proposers
# A proposer maps (a_vec, harness, origin) -> list of
# (probability, candidate_harness, train_delta).  It sees training
# effects only, except the oracle proposer which is handed b_vec
# through a closure for comparison.

def proposer_uniform(a_vec, harness, origin):
    m = len(a_vec)
    return [(Fraction(1, m), harness ^ (1 << i), flip_delta(a_vec, harness, i))
            for i in range(m)]


def proposer_greedy(a_vec, harness, origin):
    m = len(a_vec)
    deltas = [flip_delta(a_vec, harness, i) for i in range(m)]
    best = max(deltas)
    winners = [i for i, d in enumerate(deltas) if d == best]
    return [(Fraction(1, len(winners)), harness ^ (1 << i), best)
            for i in winners]


def proposer_fixed_origin(a_vec, harness, origin):
    """Proposals are always one flip away from the *initial* harness:
    the proposer never inherits the revised harness."""
    m = len(a_vec)
    out = []
    for i in range(m):
        cand = origin ^ (1 << i)
        out.append((Fraction(1, m), cand,
                    score(a_vec, cand) - score(a_vec, harness)))
    return out


def proposer_best_of_k(k):
    """Draw k distinct modules, propose the flip with the largest
    training delta (ties uniform).  k=1 is the uniform proposer."""
    def proposer(a_vec, harness, origin):
        m = len(a_vec)
        subsets = list(combinations(range(m), k))
        agg = {}
        for subset in subsets:
            deltas = {i: flip_delta(a_vec, harness, i) for i in subset}
            best = max(deltas.values())
            winners = [i for i, d in deltas.items() if d == best]
            for i in winners:
                key = (harness ^ (1 << i), best)
                agg[key] = agg.get(key, Fraction(0)) + Fraction(
                    1, len(subsets) * len(winners))
        return [(p, cand, d) for (cand, d), p in sorted(agg.items())]
    return proposer


def proposer_two_flip(a_vec, harness, origin):
    """Uniform over flipping exactly two modules (needs score-based
    deltas; used with the interaction model via a score table)."""
    m = len(a_vec)
    pairs = list(combinations(range(m), 2))
    out = []
    for i, j in pairs:
        cand = harness ^ (1 << i) ^ (1 << j)
        out.append((Fraction(1, len(pairs)), cand,
                    score(a_vec, cand) - score(a_vec, harness)))
    return out


def make_oracle_proposer(b_vec):
    def proposer(a_vec, harness, origin):
        m = len(a_vec)
        deltas = [flip_delta(b_vec, harness, i) for i in range(m)]
        best = max(deltas)
        winners = [i for i, d in enumerate(deltas) if d == best]
        return [(Fraction(1, len(winners)), harness ^ (1 << i),
                 flip_delta(a_vec, harness, i)) for i in winners]
    return proposer


# ------------------------------------------------------------------ DP

def run_dp(a_vec, rounds, proposer=proposer_uniform, gate=gate_strict,
           noise=Fraction(0), origin=0, stop_after_rejections=None):
    """Exact distribution over harnesses after ``rounds`` rounds.

    ``noise`` is the probability that the observed training delta is
    shifted by +1, and likewise by -1 (so 1-2*noise it is exact).
    ``stop_after_rejections`` freezes the harness once that many
    consecutive proposals have been rejected (patience stopping);
    the returned dict then also carries the expected number of
    evaluations actually spent.

    Returns a dict with the final distribution and path expectations
    that depend on training effects only: expected accepted count,
    expected evaluations spent.
    """
    if (proposer is proposer_uniform and not noise
            and gate in (gate_strict, gate_nonstrict, gate_always,
                         gate_never)):
        return _run_dp_uniform_int(a_vec, rounds, gate, origin,
                                   stop_after_rejections)
    # state: (harness, consecutive_rejections) -> probability
    dist = {(origin, 0): Fraction(1)}
    exp_accepted = Fraction(0)
    exp_evals = Fraction(0)
    for _ in range(rounds):
        new = {}
        for (harness, streak), p in dist.items():
            if stop_after_rejections is not None and streak >= stop_after_rejections:
                key = (harness, streak)
                new[key] = new.get(key, Fraction(0)) + p
                continue
            exp_evals += p
            for pp, cand, delta in proposer(a_vec, harness, origin):
                if noise:
                    obs = [(delta - 1, noise), (delta, 1 - 2 * noise),
                           (delta + 1, noise)]
                else:
                    obs = [(delta, Fraction(1))]
                for observed, po in obs:
                    if not po:
                        continue
                    accept = gate(delta, observed)
                    w = p * pp * po
                    if accept:
                        exp_accepted += w * accept
                        key = (cand, 0)
                        new[key] = new.get(key, Fraction(0)) + w * accept
                    if accept < 1:
                        key = (harness, streak + 1)
                        new[key] = new.get(key, Fraction(0)) + w * (1 - accept)
        dist = new
    final = {}
    for (harness, _streak), p in dist.items():
        final[harness] = final.get(harness, Fraction(0)) + p
    return {"final": final, "exp_accepted": exp_accepted,
            "exp_evals": exp_evals}


def _run_dp_uniform_int(a_vec, rounds, gate, origin,
                        stop_after_rejections):
    """Integer-count DP for the uniform proposer: each round every
    state splits into m equally likely proposals, so counts stay
    integral with denominator m**rounds."""
    m = len(a_vec)
    dist = {(origin, 0): 1}
    exp_accepted = Fraction(0)
    exp_evals = Fraction(0)
    for r in range(rounds):
        denom = m ** r
        new = {}
        for (harness, streak), count in dist.items():
            if (stop_after_rejections is not None
                    and streak >= stop_after_rejections):
                key = (harness, streak)
                new[key] = new.get(key, 0) + count * m
                continue
            exp_evals += Fraction(count, denom)
            for i in range(m):
                delta = flip_delta(a_vec, harness, i)
                if gate(delta, delta):
                    exp_accepted += Fraction(count, denom * m)
                    key = (harness ^ (1 << i), 0)
                else:
                    key = (harness, streak + 1)
                new[key] = new.get(key, 0) + count
        dist = new
    total = m ** rounds
    final = {}
    for (harness, _streak), count in dist.items():
        final[harness] = final.get(harness, Fraction(0)) + Fraction(
            count, total)
    return {"final": final, "exp_accepted": exp_accepted,
            "exp_evals": exp_evals}


def census(m=4, rounds=5, rho=Fraction(1, 2), proposer=proposer_uniform,
           gate=gate_strict, noise=Fraction(0), origin=0,
           stop_after_rejections=None, proposer_factory=None):
    """Census over all additive landscapes with exact weights.

    The DP depends on training effects only (unless a proposer
    factory that also sees held-out effects is supplied), so it is
    cached per training vector.  Returns exact aggregate metrics.
    """
    agg = {
        "exp_train_lift": Fraction(0),
        "exp_held_lift": Fraction(0),
        "p_held_negative": Fraction(0),
        "p_held_negative_train_positive": Fraction(0),
        "p_held_positive": Fraction(0),
        "p_unchanged": Fraction(0),
        "exp_accepted": Fraction(0),
        "exp_evals": Fraction(0),
        "exp_abs_held_lift": Fraction(0),
        "p_any_harmful_on": Fraction(0),
        "exp_harmful_on": Fraction(0),
    }
    if proposer_factory is None:
        for a_vec in product(VALUES, repeat=m):
            p_a = Fraction(1)
            for a in a_vec:
                p_a *= MARGINAL[a]
            dp = run_dp(a_vec, rounds, proposer, gate, noise, origin,
                        stop_after_rejections)
            agg["exp_accepted"] += p_a * dp["exp_accepted"]
            agg["exp_evals"] += p_a * dp["exp_evals"]
            train_table = _score_table(a_vec)
            for harness, p in dp["final"].items():
                w = p_a * p
                train_lift = train_table[harness] - train_table[origin]
                agg["exp_train_lift"] += w * train_lift
                if harness == origin:
                    agg["p_unchanged"] += w
                dist, p_harm, exp_harm = held_lift_dist(
                    a_vec, harness, rho, origin)
                agg["p_any_harmful_on"] += w * p_harm
                agg["exp_harmful_on"] += w * exp_harm
                for held_lift, ph in dist.items():
                    ww = w * ph
                    agg["exp_held_lift"] += ww * held_lift
                    agg["exp_abs_held_lift"] += ww * abs(held_lift)
                    if held_lift < 0:
                        agg["p_held_negative"] += ww
                        if train_lift > 0:
                            agg["p_held_negative_train_positive"] += ww
                    elif held_lift > 0:
                        agg["p_held_positive"] += ww
        return agg
    for a_vec in product(VALUES, repeat=m):
        for b_vec in product(VALUES, repeat=m):
            w_land = landscape_weight(a_vec, b_vec, rho)
            dp = run_dp(a_vec, rounds, proposer_factory(b_vec), gate,
                        noise, origin, stop_after_rejections)
            agg["exp_accepted"] += w_land * dp["exp_accepted"]
            agg["exp_evals"] += w_land * dp["exp_evals"]
            train_table = _score_table(a_vec)
            held_table = _score_table(b_vec)
            for harness, p in dp["final"].items():
                w = w_land * p
                train_lift = train_table[harness] - train_table[origin]
                held_lift = held_table[harness] - held_table[origin]
                agg["exp_train_lift"] += w * train_lift
                agg["exp_held_lift"] += w * held_lift
                agg["exp_abs_held_lift"] += w * abs(held_lift)
                if held_lift < 0:
                    agg["p_held_negative"] += w
                    if train_lift > 0:
                        agg["p_held_negative_train_positive"] += w
                elif held_lift > 0:
                    agg["p_held_positive"] += w
                if harness == origin:
                    agg["p_unchanged"] += w
                harmful = sum(1 for i in range(m)
                              if harness >> i & 1 and b_vec[i] < 0)
                agg["exp_harmful_on"] += w * harmful
                if harmful:
                    agg["p_any_harmful_on"] += w
    return agg


def step_census(m=4, rho=Fraction(1, 2)):
    """One proposed flip from the origin, census over landscapes and
    the uniformly proposed module.  Returns, keyed by training delta,
    the exact distribution summary of the held-out delta: total
    probability, E[held delta], P(held delta < 0)."""
    out = {}
    for a_vec in product(VALUES, repeat=m):
        for b_vec in product(VALUES, repeat=m):
            w_land = landscape_weight(a_vec, b_vec, rho)
            for i in range(m):
                w = w_land / m
                d_train = a_vec[i]
                d_held = b_vec[i]
                slot = out.setdefault(d_train, {
                    "p": Fraction(0), "exp_held": Fraction(0),
                    "p_held_negative": Fraction(0),
                    "p_held_positive": Fraction(0)})
                slot["p"] += w
                slot["exp_held"] += w * d_held
                if d_held < 0:
                    slot["p_held_negative"] += w
                elif d_held > 0:
                    slot["p_held_positive"] += w
    for slot in out.values():
        if slot["p"]:
            slot["exp_held"] /= slot["p"]
            slot["p_held_negative"] /= slot["p"]
            slot["p_held_positive"] /= slot["p"]
    return out


# ------------------------------------------------- validation-split gate

def conditional_weight(src, dst, rho):
    """P(dst | src) under the agreement model."""
    return joint_weight(src, dst, rho) / MARGINAL[src]


def census_validation(m=3, rounds=5, rho=Fraction(1, 2),
                      rho_val=Fraction(1, 2), mode="both",
                      val_source="train"):
    """Gate that also consults a validation effect vector ``a2``.
    mode='both': accept only if train and validation deltas are both
    positive.  mode='val_only': validation replaces the training
    gate.  mode='train_only': baseline.  ``val_source`` says what the
    validation effects agree with (agreement rho_val): the training
    effects, or the held-out effects (validation tasks drawn from the
    held-out distribution)."""
    agg = {"exp_train_lift": Fraction(0), "exp_held_lift": Fraction(0),
           "p_held_negative": Fraction(0), "exp_accepted": Fraction(0),
           "p_held_positive": Fraction(0), "total_weight": Fraction(0)}
    for a_vec in product(VALUES, repeat=m):
        p_a = Fraction(1)
        for a in a_vec:
            p_a *= MARGINAL[a]
        for a2_vec in product(VALUES, repeat=m):
            def proposer(aa, harness, origin, a2_vec=a2_vec):
                out = []
                for i in range(m):
                    d_train = flip_delta(aa, harness, i)
                    d_val = flip_delta(a2_vec, harness, i)
                    if mode == "both":
                        ok = d_train > 0 and d_val > 0
                    elif mode == "val_only":
                        ok = d_val > 0
                    else:
                        ok = d_train > 0
                    out.append((Fraction(1, m), harness ^ (1 << i),
                                1 if ok else 0))
                return out
            dp = run_dp(a_vec, rounds, proposer, gate_strict)
            for b_vec in product(VALUES, repeat=m):
                w = p_a
                for a, b in zip(a_vec, b_vec):
                    w *= conditional_weight(a, b, rho)
                src = a_vec if val_source == "train" else b_vec
                for s_, a2 in zip(src, a2_vec):
                    w *= conditional_weight(s_, a2, rho_val)
                agg["total_weight"] += w
                agg["exp_accepted"] += w * dp["exp_accepted"]
                for harness, p in dp["final"].items():
                    ww = w * p
                    agg["exp_train_lift"] += ww * score(a_vec, harness)
                    held = score(b_vec, harness)
                    agg["exp_held_lift"] += ww * held
                    if held < 0:
                        agg["p_held_negative"] += ww
                    elif held > 0:
                        agg["p_held_positive"] += ww
    return agg


# ------------------------------------------------ interaction landscape

def interaction_scores(main, pair):
    """Score table over all harnesses for m=3: main effects plus a
    pairwise interaction for each pair of modules both on."""
    m = len(main)
    table = []
    for harness in range(1 << m):
        s = score(main, harness)
        for (i, j), c in zip(combinations(range(m), 2), pair):
            if harness >> i & 1 and harness >> j & 1:
                s += c
        table.append(s)
    return tuple(table)


def census_interaction(rounds=6, rho=Fraction(1, 2),
                       proposer_kind="uniform"):
    """m=3, main effects in {-1,0,1} with the usual marginal and
    held-out agreement rho; pairwise interactions in {-1,1} uniform,
    held-out interaction equals training interaction with prob. rho
    else redrawn.  Proposers: uniform one-flip, greedy one-flip,
    uniform two-flip.  Gate: strict training improvement."""
    m = 3
    pairs = list(combinations(range(m), 2))

    def make_proposer(train_table):
        def proposer(_a, harness, origin):
            if proposer_kind == "two_flip":
                cands = [harness ^ (1 << i) ^ (1 << j) for i, j in pairs]
            elif proposer_kind == "greedy":
                deltas = [train_table[harness ^ (1 << i)] - train_table[harness]
                          for i in range(m)]
                best = max(deltas)
                cands = [harness ^ (1 << i) for i, d in enumerate(deltas)
                         if d == best]
            else:
                cands = [harness ^ (1 << i) for i in range(m)]
            return [(Fraction(1, len(cands)), c,
                     train_table[c] - train_table[harness]) for c in cands]
        return proposer

    agg = {"exp_train_lift": Fraction(0), "exp_held_lift": Fraction(0),
           "p_held_negative": Fraction(0), "p_held_positive": Fraction(0),
           "exp_accepted": Fraction(0), "p_train_optimal": Fraction(0),
           "exp_train_gap_to_optimal": Fraction(0),
           "total_weight": Fraction(0)}
    # Precompute DP per training parameter set.
    train_params = [(main, pair) for main in product(VALUES, repeat=m)
                    for pair in product((-1, 1), repeat=3)]
    dp_by_train = {}
    for main, pair in train_params:
        table = interaction_scores(main, pair)
        dp_by_train[(main, pair)] = (table, run_dp(
            main, rounds, make_proposer(table), gate_strict))
    for main, pair in train_params:
        table, dp = dp_by_train[(main, pair)]
        best_train = max(table)
        for b_main in product(VALUES, repeat=m):
            w_main = landscape_weight(main, b_main, rho)
            for b_pair in product((-1, 1), repeat=3):
                w = w_main / 8  # uniform prior over training signs
                for c, d in zip(pair, b_pair):
                    # P(held sign | train sign): keep with prob. rho,
                    # else redraw uniformly from {-1, 1}.
                    w *= (rho + (1 - rho) / 2) if c == d else (1 - rho) / 2
                agg["total_weight"] += w
                held_table = interaction_scores(b_main, b_pair)
                agg["exp_accepted"] += w * dp["exp_accepted"]
                for harness, p in dp["final"].items():
                    ww = w * p
                    agg["exp_train_lift"] += ww * table[harness]
                    agg["exp_held_lift"] += ww * held_table[harness]
                    agg["exp_train_gap_to_optimal"] += ww * (best_train - table[harness])
                    if table[harness] == best_train:
                        agg["p_train_optimal"] += ww
                    if held_table[harness] < 0:
                        agg["p_held_negative"] += ww
                    elif held_table[harness] > 0:
                        agg["p_held_positive"] += ww
    return agg


# ------------------------------------------------------- domain transfer

def census_transfer(m=3, rounds=5, rho=Fraction(1, 2), held_mix=Fraction(1),
                    target_centered=False):
    """Training effects a (source domain).  Held-out score is
    held_mix * (source-domain held-out effects b) +
    (1-held_mix) * (target-domain effects c, independent of a).
    held_mix=1: held-out is the source domain; 0: pure transfer."""
    # Distribution of the target-domain score of a harness with k
    # modules on: sum of k i.i.d. marginal effects.
    c_marginal = ({1: Fraction(3, 8), 0: Fraction(1, 4), -1: Fraction(3, 8)}
                  if target_centered else MARGINAL)
    dist_c = [{0: Fraction(1)}]
    for _ in range(m):
        prev = dist_c[-1]
        cur = {}
        for v, p in prev.items():
            for c in VALUES:
                cur[v + c] = cur.get(v + c, Fraction(0)) + p * c_marginal[c]
        dist_c.append(cur)
    agg = {"exp_held_lift": Fraction(0), "p_held_negative": Fraction(0),
           "exp_train_lift": Fraction(0)}
    for a_vec in product(VALUES, repeat=m):
        dp = run_dp(a_vec, rounds)
        for b_vec in product(VALUES, repeat=m):
            w_b = landscape_weight(a_vec, b_vec, rho)
            for harness, p in dp["final"].items():
                ww = w_b * p
                base = held_mix * score(b_vec, harness)
                agg["exp_train_lift"] += ww * score(a_vec, harness)
                for c_score, pc in dist_c[bin(harness).count("1")].items():
                    held = base + (1 - held_mix) * c_score
                    agg["exp_held_lift"] += ww * pc * held
                    if held < 0:
                        agg["p_held_negative"] += ww * pc
    return agg


def proposer_mixture(q):
    """With probability q propose a greedy (best training delta)
    flip, else a uniform flip: proposer skill dial."""
    def proposer(a_vec, harness, origin):
        agg = {}
        for prob, cand, d in proposer_greedy(a_vec, harness, origin):
            agg[(cand, d)] = agg.get((cand, d), Fraction(0)) + q * prob
        for prob, cand, d in proposer_uniform(a_vec, harness, origin):
            agg[(cand, d)] = agg.get((cand, d), Fraction(0)) + (1 - q) * prob
        return [(p, cand, d) for (cand, d), p in sorted(agg.items()) if p]
    return proposer


def joint_lift_distribution(m=4, rounds=5, rho=Fraction(1, 2),
                            proposer=proposer_uniform, gate=gate_strict):
    """Exact joint distribution of (train lift, held-out lift)."""
    dist = {}
    dp_cache = {}
    for a_vec in product(VALUES, repeat=m):
        if a_vec not in dp_cache:
            dp_cache[a_vec] = run_dp(a_vec, rounds, proposer, gate)
        dp = dp_cache[a_vec]
        for b_vec in product(VALUES, repeat=m):
            w_land = landscape_weight(a_vec, b_vec, rho)
            for harness, p in dp["final"].items():
                key = (score(a_vec, harness), score(b_vec, harness))
                dist[key] = dist.get(key, Fraction(0)) + w_land * p
    return dist


def census_noisy_pool(m=4, rounds=5, rho=Fraction(1, 2), k=2,
                      eps=Fraction(1, 10)):
    """Each round k distinct modules are proposed as candidate flips;
    each candidate's training delta is observed with noise in
    {-1, 0, +1} (probabilities eps, 1-2eps, eps); the candidate with
    the largest *observed* delta is put to the strict gate on its
    observed delta.  Tracks the winner's-curse gap between observed
    and true delta of accepted revisions."""
    noise_dist = [(-1, eps), (0, 1 - 2 * eps), (1, eps)]
    agg = {"exp_train_lift": Fraction(0), "exp_held_lift": Fraction(0),
           "p_held_negative": Fraction(0), "exp_accepted": Fraction(0),
           "exp_observed_accepted": Fraction(0),
           "exp_true_accepted": Fraction(0)}
    subsets = list(combinations(range(m), k))
    for a_vec in product(VALUES, repeat=m):
        # DP over harnesses; also accumulate accepted-delta sums.
        dist = {0: Fraction(1)}
        exp_acc = Fraction(0)
        exp_obs = Fraction(0)
        exp_true = Fraction(0)
        for _ in range(rounds):
            new = {}
            for harness, p in dist.items():
                for subset in subsets:
                    p_sub = p / len(subsets)
                    for noises in product(noise_dist, repeat=k):
                        p_noise = Fraction(1)
                        observed = []
                        for (i, (nz, pn)) in zip(subset, noises):
                            p_noise *= pn
                            observed.append(flip_delta(a_vec, harness, i) + nz)
                        best = max(observed)
                        winners = [j for j, o in enumerate(observed)
                                   if o == best]
                        for j in winners:
                            w = p_sub * p_noise / len(winners)
                            i = subset[j]
                            if best > 0:
                                cand = harness ^ (1 << i)
                                new[cand] = new.get(cand, Fraction(0)) + w
                                exp_acc += w
                                exp_obs += w * best
                                exp_true += w * flip_delta(a_vec, harness, i)
                            else:
                                new[harness] = new.get(harness, Fraction(0)) + w
            dist = new
        for b_vec in product(VALUES, repeat=m):
            w_land = landscape_weight(a_vec, b_vec, rho)
            agg["exp_accepted"] += w_land * exp_acc
            agg["exp_observed_accepted"] += w_land * exp_obs
            agg["exp_true_accepted"] += w_land * exp_true
            for harness, p in dist.items():
                w = w_land * p
                agg["exp_train_lift"] += w * score(a_vec, harness)
                held = score(b_vec, harness)
                agg["exp_held_lift"] += w * held
                if held < 0:
                    agg["p_held_negative"] += w
    return agg


def null_pool(k, eps=Fraction(1, 10)):
    """Winner's curse on a null landscape: every candidate's true
    delta is 0, observed delta is pure noise.  Exact probability the
    best of k observed deltas passes the strict gate, and its
    expected observed value given acceptance."""
    noise_dist = [(-1, eps), (0, 1 - 2 * eps), (1, eps)]
    p_accept = Fraction(0)
    exp_obs = Fraction(0)
    for noises in product(noise_dist, repeat=k):
        p = Fraction(1)
        for _nz, pn in noises:
            p *= pn
        best = max(nz for nz, _pn in noises)
        if best > 0:
            p_accept += p
            exp_obs += p * best
    return {"p_accept": p_accept,
            "exp_observed_given_accept": exp_obs / p_accept if p_accept else Fraction(0)}


# ------------------------------------------------------------- caching
# Census functions are pure; cache exact results so repeated calls
# with identical arguments (tests, benchmark tables) are free.  Keys
# hold references to proposer/gate callables, so identity is stable.
for _name in ("census", "census_validation", "census_interaction",
              "census_transfer", "census_noisy_pool",
              "joint_lift_distribution", "step_census", "null_pool"):
    _fn = globals()[_name]
    _cached = lru_cache(maxsize=None)(_fn)

    def _wrapper(*args, _cached=_cached, **kwargs):
        result = _cached(*args, **kwargs)
        return dict(result) if isinstance(result, dict) else result

    globals()[_name] = _wrapper
del _name, _fn, _cached, _wrapper
