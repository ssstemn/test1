"""EXP25c: qualify cold startup without changing the validated steady policy."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from continuous_observations import IDX, STRESS_SHADOW_DB, interference
from exp23a import write_csv
from exp24_25b import (DEMAND, NUMBER_OF_DRAWS, POWERS, PRICE_PAIRS, RISK_MARGIN,
                       Forecaster, apply_policy, candidate_actions, confidence,
                       effective_gains, fit_policy, physical_floor, policy_outputs,
                       select_next)

BUDGET = .10
TRAIN_PREFIX = 7
CHANNELS = [IDX["passive_power"], IDX["passive_doa"]]
PERIODS = {"frame_1": slice(0, 1), "frame_2": slice(1, 2), "frame_3": slice(2, 3),
           "startup": slice(0, 3), "steady": slice(3, None), "all": slice(None)}


def short_features(samples):
    """Return features from exactly one or two passive measurements per query."""
    power = np.maximum(0, samples[..., 0])
    weighted_angle = (power*samples[..., 1]).sum(axis=-1)/(.02+power.sum(axis=-1))
    features = [np.log1p(power[..., -1])/.20, weighted_angle/7]
    if power.shape[-1] == 2:
        features.append(np.log1p(power[..., 0])/.35)
    return np.stack(features, axis=-1)


class ShortHistoryForecaster:
    def __init__(self, training, interference_targets):
        passive = training[:, :TRAIN_PREFIX-1, 0][:, :, CHANNELS]
        self.banks = {}
        for h in (1, 2):
            histories = np.stack([passive[:, t-h:t] for t in range(h, TRAIN_PREFIX)], axis=1)
            library = short_features(histories)
            targets = interference_targets[:, h:TRAIN_PREFIX]
            self.banks[h] = (library.reshape(-1, library.shape[-1]), targets.reshape(-1, 2))

    def predict(self, history):
        h = history.shape[1]
        bank, target = self.banks[h]
        queries = short_features(history[:, :, 0][:, :, CHANNELS])
        distance = ((queries[:, None, :]-bank[None, :, :])**2).sum(axis=-1)
        nearest = np.argpartition(distance, NUMBER_OF_DRAWS-1, axis=-1)[:, :NUMBER_OF_DRAWS]
        return target[nearest][:, None]


def demand_action():
    return np.full(2, .5), np.full(2, DEMAND)


def evaluate_action(interference_target, power, rate):
    capacity = np.log2(1+effective_gains()*power/(1+interference_target))
    goodput = rate*(rate <= capacity+1e-12)
    failures = goodput < DEMAND
    return np.concatenate((goodput.sum(axis=-1, keepdims=True), failures,
                           failures.any(axis=-1, keepdims=True)), axis=-1)


class StartupHandoff:
    """Fit offline, then dispatch using only the causal prefix of received frames."""
    def __init__(self, train, train_target, calibration, calibration_target, *, steady_method="passive"):
        if steady_method not in ("passive", "gated_projection"):
            raise ValueError("Choose a causal steady receiver")
        self.steady_method = steady_method
        self.short = ShortHistoryForecaster(train, train_target)
        self.steady = Forecaster(train, train_target)
        self.startup_policies = {}
        for h in (1, 2):
            candidates = policy_outputs(self.short.predict(calibration[:, :h]), calibration_target[:, h:h+1])
            self.startup_policies[h] = fit_policy(candidates, BUDGET, cluster_margin=True)
        prediction, _ = self.steady.predict(calibration[:, :-1], self.steady_method)
        self.steady_policy = fit_policy(policy_outputs(prediction, calibration_target[:, 3:]),
                                        BUDGET, cluster_margin=True)
        if self.steady_policy.slack > RISK_MARGIN:
            raise ValueError("No steady policy meets the absolute calibration risk budget")

    def select(self, observed, rng, use_short_history=True):
        h = len(observed)
        if h >= 3:
            return select_next(self.steady, observed[-3:], self.steady_policy, rng, method=self.steady_method)
        if not h or not use_short_history:
            return demand_action()
        policy = self.startup_policies[h]
        if policy.slack > RISK_MARGIN:
            return demand_action()
        j = rng.choice(policy.maps[:, 0], p=policy.weights)
        index, rate = candidate_actions(self.short.predict(observed[None]), (PRICE_PAIRS[j],))
        return POWERS[index[0, 0]].copy(), rate[0, 0]

    def replay_in_expectation(self, observations, target):
        fixed = evaluate_action(target[:, :3], *demand_action())
        adaptive = fixed.copy()
        for h, policy in self.startup_policies.items():
            if policy.slack <= RISK_MARGIN:
                candidates = policy_outputs(self.short.predict(observations[:, :h]), target[:, h:h+1])
                adaptive[:, h:h+1] = apply_policy(policy, candidates)
        forecast, _ = self.steady.predict(observations[:, :-1], self.steady_method)
        tail = apply_policy(self.steady_policy, policy_outputs(forecast, target[:, 3:]))
        return {"fixed_demand": np.concatenate((fixed, tail), axis=1),
                "short_passive": np.concatenate((adaptive, tail), axis=1)}


def risk_interval(track_outcomes, draws):
    center, low, high = confidence(track_outcomes, draws)
    # Avoid a degenerate zero upper limit when the test observes no failures.
    zero = (track_outcomes[:, 1:3] == 0).all(axis=0)
    high[1:3] = np.where(zero, 1-.025**(1/len(track_outcomes)), high[1:3])
    return center, low, high


def report(scheme, nominal, stressed, seeds):
    rows, paired = [], []
    rng = np.random.default_rng(251999)
    draws = rng.integers(0, len(seeds), (4000, len(seeds)))
    for case, observations, shadow in (("nominal", nominal, 0.),
                                      ("stress_3db", stressed, STRESS_SHADOW_DB),
                                      ("stress_6db", stressed, 6.)):
        true = interference(observations, seeds, shadow)
        outcomes = scheme.replay_in_expectation(observations, true)
        for period, interval in PERIODS.items():
            by_track = {}
            for method, outcomes_by_frame in outcomes.items():
                estimates = outcomes_by_frame[:, interval].mean(axis=1)
                by_track[method] = estimates
                point, lo, hi = risk_interval(estimates, draws)
                rows.append(dict(case=case, period=period, method=method, tracks=len(seeds),
                                 decisions=len(seeds)*outcomes_by_frame[:, interval].shape[1],
                                 goodput=point[0], goodput_lower=lo[0], goodput_upper=hi[0],
                                 risk1=point[1], risk2=point[2], joint_failure=point[3],
                                 risk1_upper=hi[1], risk2_upper=hi[2],
                                 risk_interval_pass=bool(np.max(hi[1:3]) <= BUDGET),
                                 physical_risk_floor=physical_floor(true[:, interval])))
            d, low, high = confidence(by_track["short_passive"]-by_track["fixed_demand"], draws)
            paired.append(dict(case=case, period=period, goodput_gain=d[0], goodput_gain_lower=low[0],
                               goodput_gain_upper=high[0], risk1_difference=d[1], risk2_difference=d[2]))
    return rows, paired


def run(archive, validation, out):
    with np.load(archive, allow_pickle=False) as source:
        train, cal = source["train"], source["cal_drift"]
        train_target = interference(train, source["train_seeds"], STRESS_SHADOW_DB)
        cal_target = interference(cal, source["cal_seeds"], STRESS_SHADOW_DB)
        old = np.concatenate([source[f"{group}_seeds"] for group in ("train", "cal", "test")])
    scheme = StartupHandoff(train, train_target, cal, cal_target, steady_method="gated_projection")
    with np.load(validation, allow_pickle=False) as source:
        test, test_drift, seeds = source["test"], source["test_drift"], source["test_seeds"]
    if np.intersect1d(seeds, old).size or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Use independent validation trajectories")
    rows, paired = report(scheme, test, test_drift, seeds)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"EXP25c_startup.csv", rows)
    write_csv(out/"EXP25c_paired.csv", paired)
    write_csv(out/"EXP25c_calibration.csv", [
        dict(history_frames=h, policy_slack=p.slack, adjusted_budget=BUDGET-RISK_MARGIN+p.slack,
             fallback=p.slack > RISK_MARGIN, candidate_indices=" ".join(map(str, p.maps[:, 0])),
             weights=" ".join(map(str, p.weights)))
        for h, p in (*scheme.startup_policies.items(), (3, scheme.steady_policy))])
    print(len(seeds), "validation trajectories", flush=True)


if __name__ == "__main__":
    results = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results/"continuous_observations.npz")
    parser.add_argument("--validation", type=Path, default=results/"startup_observations.npz")
    parser.add_argument("--out", type=Path, default=results/"startup")
    args = parser.parse_args()
    run(args.input, args.validation, args.out)
