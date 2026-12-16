"""First matched 6 dB closed-loop validation of the small two-user beam bank."""

import argparse
from functools import lru_cache
from pathlib import Path

from exp25c_startup import BUDGET, PERIODS, evaluate_action
import numpy as np
from audit_beam_feasibility import small_beam_codebook
from continuous_observations import FIELDS, FRAMES, STRESS_PHASE, interference
from exp23a import MOTIONS, Waveform, track, write_csv
from exp24_25b import CLUSTER_MARGIN_Z, DEMAND, P1, POWERS, PRICE_PAIRS, candidate_actions
from exp25d_closed_loop import projection_waveform
from exp25e_shadow import CAL_SEED, PASSIVE_FIELDS, CalibratedReceiver, anchor_cases, batch
from exp25f_frame2 import bootstrap, percentile_risk_bounds
from finite_lp import solve


SHADOW_DB = 6.
TEST_SEED = 451000
BOOTSTRAP_SEED = 455001
STRIDE = 1000
PER_MOTION = 100
PRICE_COUNT = len(PRICE_PAIRS)
ANCHOR = PRICE_COUNT


def measure(target, power, rates, direct, leakage):
    cap = np.log2(1 + power*direct/(1+target+power[..., ::-1]*leakage))
    sent = rates*(rates <= cap+1e-12)
    failed = sent < DEMAND
    return np.concatenate((sent.sum(axis=-1, keepdims=True), failed,
                           failed.any(axis=-1, keepdims=True)), axis=-1)


def beam_rule(rule):
    if rule <= ANCHOR:
        return 0, rule
    beam, price = divmod(rule-ANCHOR-1, PRICE_COUNT)
    return beam+1, price


class BeamPilot:
    def __init__(self, receiver, calibration, target):
        self.receiver = receiver
        self.codebook = small_beam_codebook()[2]
        predicted = receiver.predict(calibration[:, :-1], 3)
        steady_target = target[:, 3:]
        outputs = []
        for beam, (_, direct, leakage) in enumerate(self.codebook):
            if beam == 0:
                power, rates = candidate_actions(predicted)
                result = evaluate_action(steady_target.reshape(-1, 2), POWERS[power], rates)
            else:
                power, rates = candidate_actions(predicted, self_gain=direct, leakage=leakage)
                result = measure(steady_target.reshape(-1, 2), POWERS[power], rates, direct, leakage)
            outputs.append(result.reshape(PRICE_COUNT, *steady_target.shape[:2], -1))
            if beam == 0:
                outputs.append(anchor_cases(steady_target))

        track_means = np.concatenate(outputs).mean(axis=2)
        empirical = track_means.mean(axis=1)
        upper = empirical[:, 1:3]+CLUSTER_MARGIN_Z*track_means[..., 1:3].std(
            axis=1, ddof=1)/np.sqrt(len(calibration))
        self.utility = empirical[:, 0]
        self.risk = upper
        self.pool = np.arange(len(upper))
        self.policy = self.fit(self.pool)
        self.selection = "nested_beam_bank"
        if not np.any(self.pool[self.policy.maps[:, 0]] > ANCHOR):
            self.pool = self.pool[ANCHOR:]
            self.policy = self.fit(self.pool)
            self.selection = "non_zf_bank_with_anchor_probe"

        original = receiver.policies[3]
        selected = original.maps[:, 0]
        np.testing.assert_allclose(original.weights @ self.risk[selected],
                                   receiver.records[-1]["selected_adjusted_risk"], atol=1e-8)
        if self.policy.slack > 2e-8:
            print(f"Beam calibration failed by {self.policy.slack:.6f}; "
                  "its minimum-slack policy will be diagnostic only", flush=True)

    def fit(self, rules):
        return solve(self.utility[None, rules], self.risk[rules].T[:, None, :], [BUDGET]*2)

    def select(self, history, rng, adaptable):
        if len(history) < 3 or not adaptable:
            power, rate = self.receiver.select(history, rng)
            return int(np.argmin(abs(P1-power[0]))), rate, 0
        rule = rng.choice(self.pool[self.policy.maps[:, 0]], p=self.policy.weights)
        if rule == ANCHOR:
            return 10, np.full(2, DEMAND), 0
        beam, price = beam_rule(rule)
        predictions = self.receiver.predict(history[None, -3:], 3)
        if beam == 0:
            power, rates = candidate_actions(predictions, (PRICE_PAIRS[price],))
        else:
            _, direct, leakage = self.codebook[beam]
            power, rates = candidate_actions(predictions, (PRICE_PAIRS[price],),
                                             self_gain=direct, leakage=leakage)
        return power[0, 0], rates[0, 0], beam

    @lru_cache(maxsize=84)
    def waveform(self, split, beam):
        if beam == 0:
            return projection_waveform(split)
        return Waveform("per_tone_qpsk", POWERS[split], precoder=self.codebook[beam][0],
                        passive_only=True)

    def run_trajectory(self, seed, motion, adaptable):
        history, records = [], []
        splits, rates, beams, waveform_powers = [], [], [], []
        rng = np.random.default_rng(seed+266019)

        def waveform_for_frame(frame):
            if len(history) != frame:
                raise RuntimeError("An action must precede its observation")
            split, rate, beam = self.select(np.asarray(history), rng, adaptable)
            splits.append(split)
            rates.append(rate)
            beams.append(beam)
            wave = self.waveform(split, beam)
            waveform_powers.append(float(np.mean(np.sum(abs(wave.x)**2, axis=1))))
            return wave

        for row in track(self.waveform(10, 0), seed, motion, FRAMES, methods=("passive",),
                         clutter_drift=STRESS_PHASE, null_every=0,
                         waveform_for_frame=waveform_for_frame):
            measurement = np.zeros((2, len(FIELDS)))
            measurement[:, PASSIVE_FIELDS] = [row["passive_power"], row["passive_doa"]]
            history.append(measurement)
            records.append([[row[key] for key in FIELDS]]*2)
        return [np.asarray(x) for x in (records, splits, rates, beams, waveform_powers)]

    def summarize_fit(self):
        rows = []
        for name, rule_ids, policy in (("fixed_zf", np.arange(ANCHOR+1), self.receiver.policies[3]),
                                      (self.selection, self.pool, self.policy)):
            selected = rule_ids[policy.maps[:, 0]]
            row = dict(method=name, internal_budget=BUDGET, common_slack=policy.slack,
                       utility=float(policy.weights @ self.utility[selected]))
            adjusted = policy.weights @ self.risk[selected]
            for user, value in enumerate(adjusted, start=1):
                row[f"adjusted_risk{user}"] = value
            row["tilted_weight"] = policy.weights[selected > ANCHOR].sum()
            row["rules"] = " ".join(map(str, selected))
            row["weights"] = " ".join(map(str, policy.weights))
            rows.append(row)
        return rows


def summarize(first, second, targets, draws, codebook):
    results, outputs, paired = [], [], []
    direct = np.stack([effective for _, effective, _ in codebook])
    leakage = np.stack([cross for _, _, cross in codebook])
    for name, (_, split, rate, beam, waveform_power) in zip(("fixed_zf", "adaptive_beam"),
                                                           (first, second), strict=True):
        values = measure(targets, POWERS[split], rate, direct[beam], leakage[beam])
        outputs.append(values)
        for period, window in PERIODS.items():
            center, low, high, family = percentile_risk_bounds(values[:, window].mean(axis=1), draws)
            results.append(dict(method=name, period=period, tracks=len(values),
                                frames=values[:, window].shape[1], goodput=center[0],
                                goodput_lower=low[0], goodput_upper=high[0],
                                risk1=center[1], risk2=center[2], risk1_upper=high[1],
                                risk2_upper=high[2], max_risk_upper=max(high[1:3]),
                                startup_family_risk_upper=max(family[1:3]) if period.startswith("frame_") else "",
                                tilt_fraction=np.mean(beam[:, window] > 0),
                                waveform_power_min=waveform_power[:, window].min(),
                                waveform_power_max=waveform_power[:, window].max()))
    changed = np.any(first[0][..., :8] != second[0][..., :8], axis=(2, 3))
    for period, window in PERIODS.items():
        delta, low, high, _ = bootstrap(draws, (outputs[1]-outputs[0])[:, window].mean(axis=1))
        paired.append(dict(period=period, goodput_delta=delta[0], goodput_delta_lower=low[0],
                           goodput_delta_upper=high[0], risk1_delta=delta[1], risk2_delta=delta[2],
                           passive_observation_change_fraction=changed[:, window].mean()))
    return results, paired


def run(archive, output, per_motion):
    with np.load(archive, allow_pickle=False) as source:
        train, train_seeds = source["train"], source["train_seeds"]
    calibration, _, _, cal_seeds = batch(CAL_SEED)
    cal_target = interference(calibration, cal_seeds, SHADOW_DB)
    train_target = interference(train, train_seeds, SHADOW_DB)
    receiver = CalibratedReceiver(train, train_target, calibration, cal_target, steady_cal_limit=BUDGET)
    pilot = BeamPilot(receiver, calibration, cal_target)
    fit = pilot.summarize_fit()
    print(f"CALIBRATION: {len(cal_seeds)} tracks; {fit}", flush=True)
    result = ([], [])
    seeds = []
    for i, motion in enumerate(MOTIONS):
        for j in range(per_motion):
            seed = TEST_SEED + i*STRIDE + j
            seeds.append(seed)
            for adaptable in (False, True):
                result[adaptable].append(pilot.run_trajectory(seed, motion, adaptable))
        print(f"PAIRED TEST: completed {motion}, {len(seeds)} trajectories", flush=True)

    all_seeds = np.r_[train_seeds, cal_seeds, seeds]
    if len(np.unique(all_seeds)) != len(all_seeds):
        raise RuntimeError("Training, calibration and test seeds must be disjoint")
    a, b = (tuple(np.stack(column) for column in zip(*group)) for group in result)
    np.testing.assert_array_equal(a[0][..., :6], b[0][..., :6])
    for fixed, adapted in zip(a, b, strict=True):
        np.testing.assert_array_equal(fixed[:, :3], adapted[:, :3])
    targets = interference(a[0], seeds, SHADOW_DB)
    legacy = evaluate_action(targets, POWERS[a[1]], a[2])
    _, direct, leakage = pilot.codebook[0]
    np.testing.assert_array_equal(legacy, measure(targets, POWERS[a[1]], a[2], direct, leakage))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.concatenate([rng.integers(0, per_motion, (4000, per_motion))+i*per_motion
                            for i in range(len(MOTIONS))], axis=1)
    rows, paired = summarize(a, b, targets, draws, pilot.codebook)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25h_calibration.csv", fit)
    write_csv(output/"EXP25h_closed_loop.csv", rows)
    write_csv(output/"EXP25h_paired.csv", paired)
    print(f"COMPLETED: {len(seeds)} paired test trajectories, archive at {output}", flush=True)
    for period in ("steady", "all"):
        print(next(r for r in paired if r["period"] == period), flush=True)


def main():
    data = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=data/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=data/"beam_pilot")
    parser.add_argument("--per-motion", type=int, default=PER_MOTION)
    args = parser.parse_args()
    if not 1 <= args.per_motion <= STRIDE:
        parser.error("--per-motion must be between 1 and 1000")
    run(args.archive, args.out, args.per_motion)


if __name__ == "__main__":
    main()
