"""EXP25g: use the full steady-state calibration budget at 6 dB."""
import argparse
from pathlib import Path

from exp25c_startup import BUDGET, PERIODS, StartupHandoff, demand_action, evaluate_action
import numpy as np

from continuous_observations import IDX, interference
from exp23a import MOTIONS, write_csv
from exp25e_shadow import CAL_LIMIT, CAL_SEED, CalibratedReceiver, batch
from exp25f_frame2 import bootstrap, percentile_risk_bounds

VAL_SEED = 431000
TEST_PER_MOTION = 300
MOTION_SEED_STRIDE = 1000
BOOTSTRAP_SEED = 435001


def build_receivers(archive):
    with np.load(archive, allow_pickle=False) as source:
        train, old_cal = source["train"], source["cal_drift"]
        train_seeds, old_seeds = source["train_seeds"], source["cal_seeds"]
    target_3 = interference(train, train_seeds, 3.)
    target_6 = interference(train, train_seeds, 6.)
    frozen_3 = StartupHandoff(train, target_3, old_cal, interference(old_cal, old_seeds, 3.))
    calibration, _, _, cal_seeds = batch(CAL_SEED)
    cal_6 = interference(calibration, cal_seeds, 6.)
    frozen_6 = CalibratedReceiver(train, target_6, calibration, cal_6)
    full_budget = CalibratedReceiver(train, target_6, calibration, cal_6, steady_cal_limit=BUDGET)
    for h in (1, 2):
        original, candidate = frozen_6.policies[h], full_budget.policies[h]
        np.testing.assert_array_equal(original.maps, candidate.maps)
        np.testing.assert_array_equal(original.weights, candidate.weights)
    if not full_budget.records[-1]["calibrated_pass"]:
        raise RuntimeError("The steady candidate failed offline calibration")
    cutoff = np.quantile(calibration[:, 2:-1, 0, IDX["passive_power"]], .85)
    return ({"frozen_3db": frozen_3, "frozen_6db": frozen_6, "full_steady_budget": full_budget},
            np.r_[train_seeds, old_seeds, cal_seeds], cutoff)


def audit_calibration(receivers):
    rows = []
    for name, limit in (("frozen_6db", CAL_LIMIT), ("full_steady_budget", BUDGET)):
        receiver = receivers[name]
        for record in receiver.records:
            h = record["history_frames"]
            policy = receiver.policies[h]
            rows.append(dict(method=name, internal_budget=limit if h == 3 else CAL_LIMIT, **record,
                             rules=" ".join(map(str, policy.maps[:, 0])),
                             weights=" ".join(map(str, policy.weights))))
    return rows


def evaluate(traces, threshold, draws):
    truth, _, _, seeds = traces["frozen_6db"]
    reference_strong = truth[:, 2:-1, 0, IDX["passive_power"]] >= threshold
    demand_power, demand_rate = demand_action()
    rows, paired, diagnostics = [], [], []
    for shadow in (3., 6.):
        target = interference(truth, seeds, shadow)
        outputs = {name: evaluate_action(target, power, rate)
                   for name, (_, power, rate, _) in traces.items()}
        outputs["equal_demand"] = evaluate_action(target, demand_power, demand_rate)
        for period, interval in PERIODS.items():
            base = outputs["frozen_6db"][:, interval].mean(axis=1)
            for name, values in outputs.items():
                metrics = values[:, interval].mean(axis=1)
                point, lo, hi, _ = percentile_risk_bounds(metrics, draws)
                rows.append(dict(shadow_db=shadow, period=period, method=name, tracks=len(seeds),
                                 frames=values[:, interval].shape[1], goodput=point[0],
                                 goodput_lower=lo[0], goodput_upper=hi[0], risk1=point[1], risk2=point[2],
                                 risk1_upper=hi[1], risk2_upper=hi[2], max_risk_upper=max(hi[1:3]),
                                 interval_pass=bool(max(hi[1:3]) <= BUDGET)))
                if name != "frozen_6db":
                    delta, lower, upper, _ = bootstrap(draws, metrics-base)
                    paired.append(dict(shadow_db=shadow, period=period, method=name, goodput_delta=delta[0],
                                       goodput_delta_lower=lower[0], goodput_delta_upper=upper[0],
                                       risk1_delta=delta[1], risk2_delta=delta[2]))
        for name, values in outputs.items():
            outcomes = values[:, 3:][reference_strong]
            diagnostics.append(dict(shadow_db=shadow, method=name, power_cutoff=threshold,
                                    reference_frames=len(outcomes), goodput=outcomes[:, 0].mean(),
                                    risk1=outcomes[:, 1].mean(), risk2=outcomes[:, 2].mean()))
    return rows, paired, diagnostics


def run(archive, output):
    receivers, fitted_seeds, cutoff = build_receivers(archive)
    traces = {}
    for name, receiver in receivers.items():
        traces[name] = batch(VAL_SEED, receiver, tracks_per_motion=TEST_PER_MOTION,
                             motion_seed_stride=MOTION_SEED_STRIDE)
        print(name, "full-trajectory replay complete", flush=True)
    truth, baseline_power, baseline_rate, seeds = traces["frozen_6db"]
    assert len(np.unique(np.r_[fitted_seeds, seeds])) == len(fitted_seeds)+len(seeds)
    for record, power, _, ordered in traces.values():
        np.testing.assert_array_equal(ordered, seeds)
        np.testing.assert_array_equal(record[..., :6], truth[..., :6])
        np.testing.assert_allclose(power.sum(axis=-1), 1.)
    _, alternative_power, alternative_rate, _ = traces["full_steady_budget"]
    np.testing.assert_array_equal(baseline_power[:, :3], alternative_power[:, :3])
    np.testing.assert_array_equal(baseline_rate[:, :3], alternative_rate[:, :3])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.concatenate([rng.integers(0, TEST_PER_MOTION, (4000, TEST_PER_MOTION))+i*TEST_PER_MOTION
                            for i in range(len(MOTIONS))], axis=1)
    rows, paired, diagnostics = evaluate(traces, cutoff, draws)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25g_closed_loop.csv", rows)
    write_csv(output/"EXP25g_paired.csv", paired)
    write_csv(output/"EXP25g_calibration.csv", audit_calibration(receivers))
    write_csv(output/"EXP25g_high_power.csv", diagnostics)


if __name__ == "__main__":
    results = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=results/"steady_budget")
    args = parser.parse_args()
    run(args.input, args.out)
