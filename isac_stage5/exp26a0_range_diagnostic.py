"""EXP26a-0: archived, fixed-illumination diagnostic of one-step range information."""

import argparse
from pathlib import Path

import numpy as np

from continuous_observations import IDX, features, interference
from exp23a import MOTIONS, UE, write_csv
from exp24_25b import (CLUSTER_MARGIN_Z, DEMAND, NUMBER_OF_DRAWS, PRICE_PAIRS, POWERS,
                       RATES, Forecaster, candidate_actions, effective_gains)
from exp25c_startup import BUDGET, demand_action, evaluate_action
from exp25f_frame2 import bootstrap, percentile_risk_bounds
from finite_lp import solve


BOOTSTRAP_SEED = 465001
METHODS = ("passive", "geometry_prior", "ideal_range", "ideal_position", "future_oracle")
PAIRINGS = (("geometry_prior", "passive"), ("ideal_range", "geometry_prior"),
            ("ideal_range", "passive"), ("ideal_position", "ideal_range"), ("future_oracle", "ideal_range"))
POWER_FLOOR = .12
AMBIGUITY_DB = 3.
MIN_EFFECT = .02


def user_distance(radius, angle):
    theta = np.deg2rad(angle)
    point = radius[..., None]*np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    return np.linalg.norm(point[..., None, :]-UE, axis=-1)


def transfer(radius, angle):
    d = user_distance(radius, angle)
    if np.any(radius <= 0) or np.any(d < 1.):
        raise ValueError("Position outside the distance-ratio model's supported domain")
    return (radius[..., None]/d)**2.5


def anchor_angle(histories, coarse):
    recent = histories[:, 2:, 0]
    strong = recent[..., IDX["passive_power"]] >= POWER_FLOOR
    return np.where(strong, recent[..., IDX["passive_doa"]], 7*coarse[..., 2])


class RangeDiagnostic:
    """Sample joint historical transitions, replacing only the geometry anchor."""

    def __init__(self, train, target):
        self.base = Forecaster(train, target)
        current, future = train[:, 2:-1, 0], train[:, 3:, 0]
        self.radius = current[..., IDX["range_m"]].reshape(-1)
        self.next_radius = future[..., IDX["range_m"]].reshape(-1)
        self.next_angle = future[..., IDX["angle_deg"]].reshape(-1)
        self.d_angle = self.next_angle-current[..., IDX["angle_deg"]].reshape(-1)
        self.d_radius = self.next_radius-self.radius
        prev, _ = features(train[:, :-1], self.base.thresholds)
        self.angle_error = self.next_angle-anchor_angle(train[:, :-1], prev).reshape(-1)
        power = future[..., IDX["jammer_jnr"]].reshape(-1)
        self.radiation = power[:, None]*np.divide(
            target[:, 3:].reshape(-1, 2), power[:, None]*transfer(self.next_radius, self.next_angle),
            out=np.ones((len(power), 2)), where=power[:, None] > 0.)

    def predict(self, history):
        coarse, _ = features(history, self.base.thresholds)
        recent = history[:, 2:, 0]
        angle = anchor_angle(history, coarse)
        solid = recent[..., IDX["passive_power"]] >= POWER_FLOOR
        keys = coarse.reshape(-1, coarse.shape[-1])
        index = np.empty((len(keys), NUMBER_OF_DRAWS), dtype=int)
        for i, query in enumerate(keys):
            cost = np.sum((self.base.coarse-query)**2, axis=1)
            closest = np.argpartition(cost, NUMBER_OF_DRAWS-1)[:NUMBER_OF_DRAWS]
            index[i] = closest[np.argsort(cost[closest], kind="stable")]
        index = index.reshape(*coarse.shape[:2], NUMBER_OF_DRAWS)
        observed_r = recent[..., IDX["range_m"], None]
        observed_a = recent[..., IDX["angle_deg"], None]
        with_range = observed_r+self.d_radius[index]
        anchored_angle = np.where(solid[..., None], angle[..., None]+self.angle_error[index],
                                  self.next_angle[index])
        result = {"passive": self.base.future[index]}
        guarded = {}
        for method, radius, bearing in (("geometry_prior", self.next_radius[index], anchored_angle),
                                        ("ideal_range", with_range, anchored_angle),
                                        ("ideal_position", with_range, observed_a+self.d_angle[index])):
            valid = (radius > 0) & (user_distance(radius, bearing).min(axis=-1) >= 1.)
            guarded[method] = int((~valid).sum())
            result[method] = self.radiation[index]*transfer(
                np.where(valid, radius, self.next_radius[index]),
                np.where(valid, bearing, self.next_angle[index]))

        # Current measured power and DoA are held fixed. Check donor radii consistent
        # with the generator's 2–9 reference JNR, with no labels from the query.
        radii = self.radius[index]
        reference = np.maximum(0, recent[..., IDX["passive_power"], None])*(radii/40.)**2.5
        fixed_angle = np.broadcast_to(angle[..., None], radii.shape)
        possible = (reference >= 2.) & (reference <= 9.)
        possible &= user_distance(radii, fixed_angle).min(axis=-1) >= 1.
        geom_db = 10*np.log10(transfer(np.where(possible, radii, 70.),
                                      np.where(possible, fixed_angle, 0.)))
        # Quantile spread suppresses the influence of extreme individual donor samples.
        contrast = np.zeros(solid.shape)
        for track, frame in zip(*np.where(solid & (possible.sum(axis=-1) >= 16)), strict=True):
            q10, q90 = np.quantile(geom_db[track, frame, possible[track, frame]], [.1, .9], axis=0)
            contrast[track, frame] = (q90-q10).max()
        return result, solid & (contrast >= AMBIGUITY_DB), guarded


def risk_candidates(prediction, target):
    indices, codes = candidate_actions(prediction)
    shape = (len(PRICE_PAIRS), *target.shape)
    power = POWERS[indices].reshape(shape)
    rate = codes.reshape(shape)
    fixed_power, fixed_rate = demand_action()
    power = np.concatenate((power, np.broadcast_to(fixed_power, (1, *target.shape))))
    rate = np.concatenate((rate, np.broadcast_to(fixed_rate, (1, *target.shape))))
    return power, rate, evaluate_action(target, power, rate)


def calibrate(outcomes):
    by_track = outcomes.mean(axis=2)
    avg = by_track.mean(axis=1)
    risk = avg[:, 1:3]+CLUSTER_MARGIN_Z*by_track[..., 1:3].std(axis=1, ddof=1)/np.sqrt(by_track.shape[1])
    policy = solve(avg[None, :, 0], risk.T[:, None, :], [BUDGET]*2)
    return policy, policy.weights @ risk[policy.maps[:, 0]]


def evaluate(prediction, target, policy):
    power, rate, values = risk_candidates(prediction, target)
    selected = policy.maps[:, 0]
    weight = policy.weights
    mixed = np.einsum("a,atfm->tfm", weight, values[selected])
    code = rate[selected]
    threshold = np.divide(effective_gains()*power[selected], np.exp2(code)-1,
                          out=np.full_like(code, np.inf), where=code > 0)-1
    successes = (prediction[None, ...] <= threshold[..., None, :]).mean(axis=3)
    risk = np.einsum("a,atfk->tfk", weight, 1-(code >= DEMAND)*successes)

    # Empirical CRPS of the predictive distribution, averaged across users.
    ranks = np.sort(prediction, axis=-2)
    n = ranks.shape[-2]
    w = (2*np.arange(n)+1-n)/(n*n)
    crps = (abs(ranks-target[..., None, :]).mean(axis=-2)
            - np.einsum("...sk,s->...k", ranks,w)).mean(axis=-1)
    return np.concatenate((mixed[..., :3], risk-mixed[..., 1:3], crps[..., None]), axis=-1)


def exact_empirical_oracle(target):
    """Future-state LP on this finite sample and the common power/rate library."""
    target = target.reshape(-1, target.shape[-1])
    capacity = np.log2(1 + effective_gains()*POWERS/(1+target[:, None, :]))
    # With full knowledge, the highest decoded rate dominates smaller rates.
    delivered = RATES[np.searchsorted(RATES, capacity+1e-12, side="right")-1]
    utility = delivered.sum(axis=-1)/len(target)
    risk = (delivered < DEMAND).transpose(2, 0, 1)/len(target)
    policy = solve(utility, risk, [BUDGET]*2)
    time = np.arange(len(target))
    selected = policy.maps
    value = policy.weights @ utility[time, selected].sum(axis=1)
    worst = max(policy.weights @ risk[k, time, selected].sum(axis=1) for k in range(2))
    return value, worst, policy.slack, policy.gap


def cohort_bootstraps(values, mask, draws):
    counts = mask.sum(axis=1)
    sums = np.einsum("tf,tfm->tm", mask, values)
    totals = counts[draws].sum(axis=1)
    used = totals > 0
    if not used.any():
        raise ValueError("Cannot summarize an empty subgroup")
    sample = sums[draws[used]].sum(axis=1)/totals[used, None]
    return sums.sum(axis=0)/counts.sum(), *np.quantile(sample, [.025, .975], axis=0)


def report(values, ambiguity, draws, shadow, fit, seeds):
    outcomes, pairs, tracks = [], [], []
    for group, mask in (("all", np.ones_like(ambiguity, dtype=bool)),
                        ("observable_ambiguity", ambiguity), ("other", ~ambiguity)):
        if not mask.any():
            continue
        count = mask.sum(axis=1)
        for method in METHODS:
            value = values[method]
            if group == "all":
                point, low, high, _ = percentile_risk_bounds(value.mean(axis=1), draws)
            else:
                point, low, high = cohort_bootstraps(value, mask, draws)
            outcomes.append(dict(shadow_db=shadow, method=method, group=group, frames=count.sum(),
                                 tracks=np.count_nonzero(count), goodput=point[0], goodput_low=low[0],
                                 goodput_high=high[0], risk1=point[1], risk2=point[2], risk1_upper=high[1],
                                 risk2_upper=high[2], predicted_minus_observed_risk1=point[3],
                                 predicted_minus_observed_risk2=point[4], crps=point[5],
                                 cal_slack=fit[method][0].slack, cal_risk_max=max(fit[method][1]),
                                 risk_interval_pass=(max(high[1:3]) <= BUDGET) if group == "all" else ""))
            track_values = np.einsum("tf,tfm->tm", mask, value)
            for seed, frames, sums in zip(seeds, count, track_values, strict=True):
                tracks.append(dict(shadow_db=shadow, method=method, group=group, seed=seed, frames=frames,
                                   goodput_sum=sums[0], risk1_sum=sums[1], risk2_sum=sums[2],
                                   risk_error1_sum=sums[3], risk_error2_sum=sums[4], crps_sum=sums[5]))

        for method, baseline in PAIRINGS:
            delta = values[method]-values[baseline]
            if group == "all":
                point, low, high, _ = bootstrap(draws, delta.mean(axis=1))
            else:
                point, low, high = cohort_bootstraps(delta, mask, draws)
            pairs.append(dict(shadow_db=shadow, group=group, method=method, baseline=baseline,
                              frames=count.sum(), goodput_delta=point[0], goodput_delta_low=low[0],
                              goodput_delta_high=high[0], risk1_delta=point[1], risk2_delta=point[2],
                              crps_delta=point[5], meets_min_effect=bool(low[0] >= MIN_EFFECT)))
    return outcomes, pairs, tracks


def run(archive, heldout, output):
    with np.load(archive, allow_pickle=False) as src, np.load(heldout, allow_pickle=False) as confirm:
        train, cal, test = src["train"], src["cal_drift"], confirm["test_drift"]
        groups = {"train": src["train_seeds"], "calibration": src["cal_seeds"], "test": confirm["test_seeds"]}
    seeds = np.concatenate(list(groups.values()))
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError("The train, calibration and test trajectories must be independent")
    test_seeds = groups["test"]
    per_motion = len(test_seeds)//len(MOTIONS)
    if not np.all(test_seeds.reshape(len(MOTIONS), -1)//100 ==
                  test_seeds[::per_motion, None]//100):
        raise ValueError("Unexpected ordering of motion-stratified archive")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.concatenate([rng.integers(0, per_motion, (4000, per_motion))+i*per_motion
                            for i in range(len(MOTIONS))], axis=1)
    total_rows, total_pairs, total_tracks, caps = [], [], [], []
    for shadow in (3., 6.):
        model = RangeDiagnostic(train, interference(train, groups["train"], shadow))
        fit_targets = interference(cal, groups["calibration"], shadow)[:, 3:]
        eval_targets = interference(test, test_seeds, shadow)[:, 3:]
        cap, risk, slack, gap = exact_empirical_oracle(eval_targets)
        caps.append(dict(shadow_db=shadow, tracks=len(eval_targets),
                         frames=np.prod(eval_targets.shape[:2]), goodput=cap, risk_max=risk,
                         slack=slack, pricing_gap=gap))
        fit_preds, _, fit_guard = model.predict(cal[:, :-1])
        eval_preds, ambiguous, eval_guard = model.predict(test[:, :-1])
        print(f"{shadow:g} dB fallback draws, calibration={fit_guard}, independent={eval_guard}", flush=True)
        for predictions, target in ((fit_preds, fit_targets), (eval_preds, eval_targets)):
            predictions["future_oracle"] = target[..., None, :]
        np.testing.assert_array_equal(eval_preds["passive"], model.base.predict(test[:, :-1], "passive")[0])
        fit, data = {}, {}
        for method in METHODS:
            fit[method] = calibrate(risk_candidates(fit_preds[method], fit_targets)[2])
            data[method] = evaluate(eval_preds[method], eval_targets, fit[method][0])
        rows, pairs, tracks = report(data, ambiguous, draws, shadow, fit, test_seeds)
        total_rows.extend(rows)
        total_pairs.extend(pairs)
        total_tracks.extend(tracks)
        gain = next(r for r in pairs if r["group"] == "all" and r["method"] == "ideal_range")
        print(f"{shadow:g} dB, {ambiguous.sum()}/{ambiguous.size} ambiguous frames, "
              f"ideal range minus geometry prior {gain['goodput_delta']:+.6f} "
              f"[{gain['goodput_delta_low']:+.6f}, {gain['goodput_delta_high']:+.6f}]", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP26a0_range_policy.csv", total_rows)
    write_csv(output/"EXP26a0_range_paired.csv", total_pairs)
    write_csv(output/"EXP26a0_range_tracks.csv", total_tracks)
    write_csv(output/"EXP26a0_empirical_oracle.csv", caps)
    write_csv(output/"EXP26a0_range_seeds.csv", [dict(split=group, seed=seed)
                                                for group, values in groups.items() for seed in values])


if __name__ == "__main__":
    base = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=base/"continuous_observations.npz")
    parser.add_argument("--heldout", type=Path, default=base/"confirmation_observations.npz")
    parser.add_argument("--out", type=Path, default=base/"range_diagnostic")
    args = parser.parse_args()
    run(args.archive, args.heldout, args.out)
