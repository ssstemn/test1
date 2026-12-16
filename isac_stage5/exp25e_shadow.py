"""EXP25e: separate stronger propagation calibration from first-frame feasibility."""
import argparse
from itertools import islice
from pathlib import Path

from exp25c_startup import (BUDGET, PERIODS, ShortHistoryForecaster, StartupHandoff, demand_action,
                            evaluate_action, risk_interval)
import numpy as np
from continuous_observations import FIELDS, FRAMES, IDX, STRESS_PHASE, interference
from exp23a import MOTIONS, UE, states, track, write_csv
from exp24_25b import (CLUSTER_MARGIN_Z, DEMAND, P1, POWERS, PRICE_PAIRS, Forecaster,
                       candidate_actions, confidence, effective_gains, policy_outputs)
from exp25d_closed_loop import projection_waveform
from finite_lp import solve

CAL_LIMIT = .09
CAL_SEED, TEST_SEED = 261000, 264000
TRACKS_PER_MOTION = 96
FIRST_FRAME_COUNT = 20000
PASSIVE_FIELDS = (IDX["passive_power"], IDX["passive_doa"])


def anchor_cases(target):
    """An extra conservative policy with the same power and service constraints."""
    return evaluate_action(target, *demand_action())[None]


class CalibratedReceiver:
    def __init__(self, train, train_target, cal, cal_target, include_anchor=True, *, steady_cal_limit=CAL_LIMIT):
        if not 0 < steady_cal_limit <= BUDGET:
            raise ValueError("The steady calibration limit must fit the service budget")
        self.short = ShortHistoryForecaster(train, train_target)
        self.steady = Forecaster(train, train_target)
        self.include_anchor = include_anchor
        self.policies = {}
        self.records = []
        for h in (1, 2, 3):
            prediction = self.predict(cal[:, :h] if h < 3 else cal[:, :-1], h)
            target = cal_target[:, h:h+1] if h < 3 else cal_target[:, 3:]
            candidates = policy_outputs(prediction, target)
            if include_anchor:
                candidates = np.concatenate((candidates, anchor_cases(target)), axis=0)
            track_means = candidates.mean(axis=2)
            measured = track_means.mean(axis=1)
            upper = measured[:, 1:3] + CLUSTER_MARGIN_Z*track_means[..., 1:3].std(
                axis=1, ddof=1)/np.sqrt(len(cal))
            constraints = upper.T[:, None, :]
            utility = measured[None, :, 0]
            minimum = solve(np.zeros_like(utility), constraints, [0., 0.])
            limit = steady_cal_limit if h == 3 else CAL_LIMIT
            policy = solve(utility, constraints, [limit, limit])
            self.policies[h] = policy
            calibrated_risk = policy.weights @ upper[policy.maps[:, 0]]
            self.records.append(dict(history_frames=h, calibration_tracks=len(cal),
                                     minimum_adjusted_risk=minimum.slack,
                                     selected_adjusted_risk=calibrated_risk.max(),
                                     calibrated_pass=calibrated_risk.max() <= BUDGET+1e-8,
                                     demand_anchor_weight=policy.weights[policy.maps[:, 0] == len(PRICE_PAIRS)].sum()))

    def predict(self, history, h):
        if h < 3:
            return self.short.predict(history)
        return self.steady.predict(history, "passive")[0]

    def select(self, history, rng):
        if not len(history):
            return demand_action()
        h = min(3, len(history))
        policy = self.policies[h]
        index = rng.choice(policy.maps[:, 0], p=policy.weights)
        if self.include_anchor and index == len(PRICE_PAIRS):
            return demand_action()
        prediction = self.predict(history[None, -h:], h)
        p, r = candidate_actions(prediction, (PRICE_PAIRS[index],))
        return POWERS[p[0, 0]], r[0, 0]


def passive_track(seed, motion, receiver=None, *, frames_observed=FRAMES):
    """Select the action before receiving a frame and keep truth out of the history."""
    history, records, powers, rates = [], [], [], []
    rng = np.random.default_rng(seed + 266019)

    def waveform_for_frame(frame):
        if len(history) != frame:
            raise RuntimeError("An action must precede its observation")
        power, rate = demand_action() if receiver is None else receiver.select(np.asarray(history), rng)
        powers.append(power)
        rates.append(rate)
        return projection_waveform(int(np.abs(P1-power[0]).argmin()))

    frames = track(projection_waveform(10), seed, motion, FRAMES, methods=("passive",), null_every=0,
                   clutter_drift=STRESS_PHASE, waveform_for_frame=waveform_for_frame)
    for row in islice(frames, frames_observed):
        measurement = np.zeros((2, len(FIELDS)))
        measurement[:, PASSIVE_FIELDS] = [row["passive_power"], row["passive_doa"]]
        history.append(measurement)
        records.append([[row[key] for key in FIELDS]]*2)
    return np.asarray(records), np.asarray(powers), np.asarray(rates)


def batch(seed_base, receiver=None, *, tracks_per_motion=TRACKS_PER_MOTION, motion_seed_stride=100,
          frames_observed=FRAMES):
    if not 1 <= tracks_per_motion <= motion_seed_stride or not 1 <= frames_observed <= FRAMES:
        raise ValueError("Invalid cohort size or prefix length")
    dataset, powers, rates, seeds = [], [], [], []
    for i, motion in enumerate(MOTIONS):
        for j in range(tracks_per_motion):
            seed = seed_base + motion_seed_stride*i+j
            path, p, r = passive_track(seed, motion, receiver, frames_observed=frames_observed)
            dataset.append(path)
            powers.append(p)
            rates.append(r)
            seeds.append(seed)
    return np.stack(dataset), np.stack(powers), np.stack(rates), np.asarray(seeds)


def first_frame_samples(seed_base, shadow_db):
    # The receiver has no history, so no RF synthesis or future trajectory is required.
    records = [next(states(seed_base+i, MOTIONS[i % len(MOTIONS)], 1))
               for i in range(FIRST_FRAME_COUNT)]
    xy = np.stack([row[0] for row in records])
    radius = np.asarray([row[1] for row in records])
    jammer = np.asarray([row[4] for row in records])
    shadow = np.random.default_rng(seed_base+11).standard_normal((FIRST_FRAME_COUNT, 3))
    link_db = shadow_db*(shadow[:, :1]+shadow[:, 1:])/np.sqrt(2)
    return jammer[:, None]*(radius[:, None]/np.linalg.norm(xy[:, None, :]-UE, axis=-1))**2.5*10**(link_db/10)


def first_frame_study():
    p = np.linspace(0, 1, 101)
    power = np.column_stack((p, 1-p))
    rows = []
    for shadow in (3., 6.):
        def power_needed(interference_target):
            return (2**DEMAND-1)*(1+interference_target)/effective_gains()

        cal_required = power_needed(first_frame_samples(301000, shadow))
        required = power_needed(first_frame_samples(341000, shadow))
        failures = (cal_required[:, None, :] > power).mean(axis=0)
        mixtures = solve(np.zeros((1, len(p))), failures.T[:, None, :], [0., 0.])
        min_failures = np.maximum((required > 1).sum(axis=1), required.sum(axis=1) > 1)
        for method, selected, weight in (
                ("equal_power", power[50:51], np.ones(1)),
                ("minimax_no_history", power[mixtures.maps[:, 0]], mixtures.weights)):
            risk_by_track = (required[:, None, :] > selected).astype(float)
            risk_by_track = np.einsum("tpk,p->tk", risk_by_track, weight)
            risk = risk_by_track.mean(axis=0)
            upper = risk + 1.96*risk_by_track.std(axis=0, ddof=1)/np.sqrt(len(required))
            rows.append(dict(shadow_db=shadow, method=method, independent_draws=len(required),
                             risk1=risk[0], risk2=risk[1], risk1_upper=upper[0], risk2_upper=upper[1],
                             continuous_oracle_floor=np.mean(min_failures)/2,
                             power_ue1=" ".join(map(str, selected[:, 0])),
                             weights=" ".join(map(str, weight))))
    return rows


def run(archive, output):
    with np.load(archive, allow_pickle=False) as source:
        train, old_cal = source["train"], source["cal_drift"]
        train_seeds, old_cal_seeds = source["train_seeds"], source["cal_seeds"]
    training_3 = interference(train, train_seeds, 3.)
    training_6 = interference(train, train_seeds, 6.)
    frozen = StartupHandoff(train, training_3, old_cal, interference(old_cal, old_cal_seeds, 3.))
    cal, _, _, calib_seeds = batch(CAL_SEED)
    calibration_6 = interference(cal, calib_seeds, 6.)
    receivers = {
        "frozen_3db": frozen,
        "risk_refit_6db": CalibratedReceiver(train, training_3, cal, calibration_6, include_anchor=False),
        "risk_refit_6db_anchor": CalibratedReceiver(train, training_3, cal, calibration_6),
        "matched_6db_anchor": CalibratedReceiver(train, training_6, cal, calibration_6),
    }
    rows, comparisons, calibration = [], [], []
    traces = {}
    for name, receiver in receivers.items():
        traces[name] = batch(TEST_SEED, receiver)
        if receiver is not frozen:
            calibration.extend(dict(method=name, **row) for row in receiver.records)
        print(name, "closed-loop replay complete", flush=True)
    truth, _, _, seeds = traces["frozen_3db"]
    assert not np.intersect1d(np.r_[train_seeds, old_cal_seeds, calib_seeds], seeds).size
    for record, _, _, ordered in traces.values():
        np.testing.assert_array_equal(record[..., :6], truth[..., :6])
        np.testing.assert_array_equal(ordered, seeds)
    rng = np.random.default_rng(268001)
    draws = rng.integers(0, len(seeds), (4000, len(seeds)))
    for shadow in (3., 6.):
        target = interference(truth, seeds, shadow)
        outcomes = {key: evaluate_action(target, powers, rates) for key, (_, powers, rates, _) in traces.items()}
        outcomes["fixed_demand_only"] = evaluate_action(target, *demand_action())
        for period, interval in PERIODS.items():
            base = outcomes["frozen_3db"][:, interval].mean(axis=1)
            for method, result in outcomes.items():
                track_means = result[:, interval].mean(axis=1)
                point, lo, hi = risk_interval(track_means, draws)
                rows.append(dict(shadow_db=shadow, period=period, method=method, tracks=len(seeds),
                                 goodput=point[0], goodput_lower=lo[0], goodput_upper=hi[0],
                                 risk1=point[1], risk2=point[2], risk1_upper=hi[1], risk2_upper=hi[2],
                                 max_risk_upper=max(hi[1:3]), interval_pass=max(hi[1:3]) <= BUDGET))
                if method != "frozen_3db":
                    point, lo, hi = confidence(track_means-base, draws)
                    comparisons.append(dict(shadow_db=shadow, period=period, method=method,
                                            goodput_delta=point[0], delta_lower=lo[0], delta_upper=hi[0],
                                            risk1_delta=point[1], risk2_delta=point[2]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25e_closed_loop.csv", rows)
    write_csv(output/"EXP25e_calibration.csv", calibration)
    write_csv(output/"EXP25e_paired.csv", comparisons)
    write_csv(output/"EXP25e_first_frame.csv", first_frame_study())


if __name__ == "__main__":
    results = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=results/"strong_shadow")
    args = parser.parse_args()
    run(args.input, args.out)
