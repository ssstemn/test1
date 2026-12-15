"""EXP25f: independent start-of-service confirmation at 6 dB propagation spread."""
import argparse
from pathlib import Path

from exp25c_startup import BUDGET, StartupHandoff, demand_action, evaluate_action
import numpy as np

from continuous_observations import IDX, interference
from exp23a import MOTIONS, write_csv
from exp24_25b import CLUSTER_MARGIN_Z, DEMAND, POWERS, effective_gains
from exp25e_shadow import CAL_LIMIT, CAL_SEED, CalibratedReceiver, batch
from finite_lp import solve

GUARD_CAL_SEED = 401000
VALIDATION_SEED = 411000
CAL_PER_MOTION = 300
TEST_PER_MOTION = 600
STRIDE = 1000
PHASES = ("frame_1", "frame_2", "frame_3", "startup")
POWER_PREFERENCE = np.argsort(abs(np.arange(len(POWERS)) - len(POWERS)//2), kind="stable")
FAILURE_WEIGHTS = np.array(((1., 1.), (2., 1.), (1., 2.), (4., 1.), (1., 4.), (8., 1.), (1., 8.)))


def power_requirements(samples):
    return np.expm1(DEMAND*np.log(2))*(1+samples)/effective_gains()


def demand_candidates(samples):
    """Pick power splits with fixed positive rates. The first rule is equal power."""
    required = power_requirements(samples)
    risks = (required[:, :, None, :] > POWERS[None, None, :, :]).mean(axis=1)
    scores = risks[:, POWER_PREFERENCE] @ FAILURE_WEIGHTS.T
    choices = POWER_PREFERENCE[scores.argmin(axis=1)]
    return np.column_stack((np.full(len(samples), len(POWERS)//2), choices))


class SecondFrameDemandGuard:
    """Change only the decision made with exactly one observed frame."""
    def __init__(self, baseline, observations, target):
        self.baseline = baseline
        self.short = baseline.short
        choices = self.choices(observations)
        realized = evaluate_action(target[:, None, :], POWERS[choices], np.full(2, DEMAND))
        means = realized.mean(axis=0)
        upper = means[:, 1:3] + CLUSTER_MARGIN_Z*realized[:, :, 1:3].std(axis=0, ddof=1)/np.sqrt(len(observations))
        risk = upper.T[:, None, :]
        self.policy = solve(means[None, :, 0], risk, [CAL_LIMIT, CAL_LIMIT])
        minimum = solve(np.zeros((1, len(means))), risk, [0., 0.])
        calibrated_risk = self.policy.weights @ upper[self.policy.maps[:, 0]]
        self.fallback = bool(calibrated_risk.max() > BUDGET+1e-8)
        self.calibration = dict(calibration_tracks=len(observations), internal_budget=CAL_LIMIT,
                                minimum_adjusted_risk=minimum.slack, selected_adjusted_risk=calibrated_risk.max(),
                                exceeds_service_budget=self.fallback,
                                rules=" ".join(map(str, self.policy.maps[:, 0])),
                                weights=" ".join(map(str, self.policy.weights)))

    def choices(self, observations):
        return demand_candidates(self.short.predict(observations[:, :1])[:, 0])

    def select(self, history, rng):
        if len(history) != 1 or self.fallback:
            return self.baseline.select(history, rng)
        rule = rng.choice(self.policy.maps[:, 0], p=self.policy.weights)
        power = POWERS[self.choices(history[None])[0, rule]]
        return power, np.full(2, DEMAND)


def bootstrap(draws, metrics):
    """Summaries based on the same stratified trajectory draws across receivers."""
    sample = np.concatenate([metrics[batch].mean(axis=1) for batch in np.array_split(draws, 25)])
    lo, hi, family = np.quantile(sample, [.025, .975, 1-.05/6], axis=0)
    return metrics.mean(axis=0), lo, hi, family


def percentile_risk_bounds(result, draws):
    center, lo, hi, family = bootstrap(draws, result)
    zero = np.all(result[:, 1:3] == 0, axis=0)
    count = len(result)
    hi[1:3] = np.where(zero, 1-.025**(1/count), hi[1:3])
    family[1:3] = np.where(zero, 1-(.05/6)**(1/count), family[1:3])
    return center, lo, hi, family


def forecast_diagnostics(observations, power, rate, forecast, actual, quantiles, case, method):
    samples = forecast.predict(observations[:, :1])[:, 0]
    limit = effective_gains()*power / np.expm1(np.log(2)*np.maximum(rate, DEMAND))-1
    predicted = (samples > limit[:, None]).mean(axis=1)
    predicted = np.where(rate < DEMAND, 1, predicted)
    groups = np.searchsorted(quantiles, observations[:, 0, 0, IDX["passive_power"]], side="right")
    return [dict(shadow_db=case, method=method, power_band=i, tracks=int(mask.sum()),
                 predicted_failure_ue1=predicted[mask, 0].mean(),
                 predicted_failure_ue2=predicted[mask, 1].mean(),
                 realized_failure_ue1=actual[mask, 1].mean(), realized_failure_ue2=actual[mask, 2].mean())
            for i in range(len(quantiles)+1) if (mask := groups == i).any()]


def run(archive, output):
    with np.load(archive, allow_pickle=False) as source:
        train, old_cal = source["train"], source["cal_drift"]
        train_seeds, old_seeds = source["train_seeds"], source["cal_seeds"]
    trained_3 = interference(train, train_seeds, 3.)
    trained_6 = interference(train, train_seeds, 6.)
    frozen_3 = StartupHandoff(train, trained_3, old_cal, interference(old_cal, old_seeds, 3.))
    previous_cal, _, _, previous_seeds = batch(CAL_SEED)
    frozen_6 = CalibratedReceiver(train, trained_6, previous_cal, interference(previous_cal, previous_seeds, 6.))
    guard_cal, _, _, guard_seeds = batch(GUARD_CAL_SEED, tracks_per_motion=CAL_PER_MOTION,
                                         motion_seed_stride=STRIDE, frames_observed=2)
    guard = SecondFrameDemandGuard(frozen_6, guard_cal, interference(guard_cal, guard_seeds, 6.)[:, 1])
    quantiles = np.quantile(guard_cal[:, 0, 0, IDX["passive_power"]], [.50, .85])
    receivers = {"equal_demand": None, "frozen_3db": frozen_3, "frozen_6db": frozen_6, "second_frame_guard": guard}
    traces = {}
    for name, receiver in receivers.items():
        traces[name] = batch(VALIDATION_SEED, receiver, tracks_per_motion=TEST_PER_MOTION,
                             motion_seed_stride=STRIDE, frames_observed=3)
        print(name, "startup replay complete", flush=True)
    truth, _, _, seeds = traces["equal_demand"]
    separate = np.r_[train_seeds, old_seeds, previous_seeds, guard_seeds, seeds]
    assert len(separate) == len(np.unique(separate))
    for observations, power, _, ordered in traces.values():
        np.testing.assert_array_equal(observations[..., :6], truth[..., :6])
        np.testing.assert_array_equal(ordered, seeds)
        np.testing.assert_allclose(power.sum(axis=-1), 1.)
    rng = np.random.default_rng(415005)
    draws = np.concatenate([rng.integers(0, TEST_PER_MOTION, (4000, TEST_PER_MOTION))+i*TEST_PER_MOTION
                            for i in range(len(MOTIONS))], axis=1)
    rows, contrasts, diagnostics, floors = [], [], [], []
    for shadow in (3., 6.):
        target = interference(truth, seeds, shadow)
        achieved = {k: evaluate_action(target, p, r) for k, (_, p, r, _) in traces.items()}
        required = power_requirements(target)
        failures = np.maximum((required > 1).sum(axis=2), required.sum(axis=2) > 1)
        for index, phase in enumerate(PHASES):
            part = slice(index, index+1) if index < 3 else slice(None)
            base = achieved["frozen_6db"][:, part].mean(axis=1)
            floors.append(dict(shadow_db=shadow, period=phase, tracks=len(seeds),
                               simultaneous_service_impossible=np.mean(required[:, part].sum(axis=2) > 1),
                               common_risk_oracle_floor=failures[:, part].mean()/2))
            for method, vals in achieved.items():
                metrics = vals[:, part].mean(axis=1)
                point, lo, hi, family = percentile_risk_bounds(metrics, draws)
                rows.append(dict(shadow_db=shadow, period=phase, method=method, tracks=len(seeds),
                                 goodput=point[0], goodput_lower=lo[0], goodput_upper=hi[0],
                                 risk1=point[1], risk2=point[2], risk1_upper=hi[1], risk2_upper=hi[2],
                                 max_risk_upper=max(hi[1:3]), family_upper=max(family[1:3]) if index < 3 else np.nan,
                                 interval_pass=max(hi[1:3]) <= BUDGET))
                if method != "frozen_6db":
                    delta, dl, dh, _ = bootstrap(draws, metrics-base)
                    contrasts.append(dict(shadow_db=shadow, period=phase, method=method, goodput_delta=delta[0],
                                          goodput_delta_lower=dl[0], goodput_delta_upper=dh[0],
                                          risk1_delta=delta[1], risk2_delta=delta[2]))
        for method, (observations, p, r, _) in traces.items():
            short = frozen_3.short if method == "frozen_3db" else frozen_6.short
            diagnostics.extend(forecast_diagnostics(observations, p[:, 1], r[:, 1], short,
                                                    achieved[method][:, 1], quantiles, shadow, method))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25f_prefix.csv", rows)
    write_csv(output/"EXP25f_paired.csv", contrasts)
    write_csv(output/"EXP25f_phase2_diagnostics.csv", diagnostics)
    write_csv(output/"EXP25f_oracle_floor.csv", floors)
    write_csv(output/"EXP25f_guard_calibration.csv", [dict(guard.calibration, first_cut=quantiles[0], second_cut=quantiles[1])])


if __name__ == "__main__":
    results = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=results/"frame2")
    args = parser.parse_args()
    run(args.input, args.out)
