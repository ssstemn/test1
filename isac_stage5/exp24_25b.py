"""EXP24 and EXP25b: compact one-step prediction and common-risk decision check."""
import argparse
from itertools import product
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from continuous_observations import IDX, METHODS, STRESS_SHADOW_DB, features, interference
from exp23a import LAM, NOISE, NT, PT, UE, geometry, steering, write_csv
from finite_lp import solve

NUMBER_OF_DRAWS = 64
RISK_MARGIN = .025
CLUSTER_MARGIN_Z = 2.33
DEMAND = .5
BUDGETS = (.10, .20)
P1 = np.linspace(0, 1, 21)
POWERS = np.column_stack((P1, 1-P1))
RATES = np.array([0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6.])
PRICES = (0., 1., 3., 8., 24., 128.)
PRICE_PAIRS = tuple(product(PRICES, repeat=2))
PREDICTORS = ("no_observation", "passive", "gated_projection", "gated_reference",
              "current_state", "future_oracle")


def true_features(data):
    s = data[:, :, 0]
    p = s[..., IDX["jammer_jnr"]]
    return np.stack((np.log1p(p[:, 2:])/.20,
                     np.log1p(.65*p[:, 1:-1]+.35*p[:, :-2])/.35,
                     s[:, 2:, IDX["angle_deg"]]/7, s[:, 2:, IDX["range_m"]]/6,
                     s[:, 2:, IDX["radial_mps"]]/7), axis=-1)


class Forecaster:
    """Replay empirical training transitions, with a gated range/angle update."""
    def __init__(self, train_data, next_interference):
        null = train_data[..., IDX["null_score"]].reshape(-1, len(METHODS))
        self.thresholds = np.nanquantile(null, .95, axis=0, method="higher")
        coarse, _ = features(train_data[:, :-1], self.thresholds)
        self.coarse = coarse.reshape(-1, coarse.shape[-1])
        self.state = true_features(train_data[:, :-1]).reshape(-1, 5)
        self.geometry = train_data[:, 2:-1, 0, [IDX["range_m"], IDX["angle_deg"]]].reshape(-1, 2)
        self.future = next_interference[:, 3:].reshape(-1, 2)
        # Prespecified evenly spread training transitions for the unconditional comparator.
        rng = np.random.default_rng(244000)
        self.unconditional = self.future[rng.choice(len(self.future), NUMBER_OF_DRAWS, replace=False)]

    def predict(self, data, method):
        if data.shape[1] < 3:
            raise ValueError("Prediction needs the current frame and two prior frames")
        coarse, observations = features(data, self.thresholds)
        shape = (*coarse.shape[:2], NUMBER_OF_DRAWS, 2)
        if method == "no_observation":
            return np.broadcast_to(self.unconditional, shape), np.zeros(coarse.shape[:2], bool)
        coarse = coarse.reshape(-1, coarse.shape[-1])
        predicted = np.empty((len(coarse), NUMBER_OF_DRAWS, 2))
        updated = np.zeros(len(coarse), bool)
        if method == "current_state":
            bank = self.state
            queries = true_features(data).reshape(-1, 5)
        else:
            bank = self.coarse
            queries = coarse
        if method.startswith("gated_"):
            gate, r, a = observations[METHODS.index(method.removeprefix("gated_"))]
            measurements = np.column_stack((r.ravel(), a.ravel()))
            updated = gate.ravel()
        if len(bank) < NUMBER_OF_DRAWS:
            raise ValueError("Insufficient training transitions")
        for i, query in enumerate(queries):
            squared = np.sum((bank-query)**2, axis=1)
            closest = np.argpartition(squared, NUMBER_OF_DRAWS-1)[:NUMBER_OF_DRAWS]
            first = self.future[closest[np.argsort(squared[closest], kind="stable")]]
            predicted[i] = first
            if updated[i]:
                geometry_cost = np.sum(((self.geometry-measurements[i])/[4., 5.])**2, axis=1)
                closest = np.argpartition(squared+geometry_cost, NUMBER_OF_DRAWS//2-1)[:NUMBER_OF_DRAWS//2]
                predicted[i, NUMBER_OF_DRAWS//2:] = self.future[closest]
        return predicted.reshape(shape), updated.reshape(shape[:2])


def effective_gains():
    angles = np.array([geometry(p)[1] for p in UE])
    channel = steering(angles, NT).conj()
    precoder = np.linalg.pinv(channel)
    precoder /= np.linalg.norm(precoder, axis=0)
    return PT/NOISE*(LAM/(4*np.pi))**2*np.abs(np.diag(channel@precoder))**2/np.linalg.norm(UE, axis=1)**3


def probability_tables(predictions, self_gain=None, leakage=0.):
    """Convert samples to decoding probabilities for each power and code rate."""
    samples = predictions.reshape(-1, predictions.shape[-2], 2)
    required = np.expm1(RATES[1:]*np.log(2))
    limit = np.empty((len(P1), len(RATES), 2))
    limit[:, 0, :] = np.inf
    direct = POWERS * (effective_gains() if self_gain is None else self_gain)
    cross = POWERS[:, ::-1] * leakage
    limit[:, 1:, :] = direct[:, None, :] / required[None, :, None] - 1 - cross[:, None, :]
    probs = np.empty((len(samples), len(P1), len(RATES), 2))
    for first in range(0, len(samples), 80):
        chunk = samples[first:first+80]
        probs[first:first+len(chunk)] = (chunk[:, :, None, None, :] <= limit).mean(axis=1)
    assert np.all(probs[:, :, 0, :] == 1)
    return probs


def candidate_actions(predict, price_pairs=PRICE_PAIRS, *, self_gain=None, leakage=0.):
    """Return the chosen power index and code rate for each risk-price candidate."""
    p_success = probability_tables(predict, self_gain, leakage)
    utility = p_success*RATES[None, None, :, None]
    positive_service = RATES >= DEMAND
    benefit = p_success*positive_service[None, None, :, None]
    power, rates = [], []
    for pair in price_pairs:
        score = utility + benefit*np.array(pair)
        irate = score.argmax(axis=2)
        best_power = score.max(axis=2).sum(axis=2).argmax(axis=1)
        frame = np.arange(len(p_success))
        power.append(best_power)
        rates.append(RATES[irate[frame, best_power]])
    return np.asarray(power), np.asarray(rates)


def select_next(forecaster, history, calibration_policy, rng, method="gated_projection"):
    """Return two normalized transmit powers and two code rates for the next frame."""
    if len(history) != 3:
        raise ValueError("Pass exactly the last three observed frames")
    pair_index = rng.choice(calibration_policy.maps[:, 0], p=calibration_policy.weights)
    predicted, _ = forecaster.predict(history[None], method)
    power, rates = candidate_actions(predicted, (PRICE_PAIRS[pair_index],))
    return POWERS[power[0, 0]].copy(), rates[0, 0]


def policy_outputs(predict, true):
    power, rates = candidate_actions(predict)
    scale = POWERS * effective_gains()
    capacities = np.log2(1 + scale[None, :, :] / (1+true.reshape(-1, 1, 2)))
    actual = rates*(capacities[np.arange(power.shape[1]), power] >= rates-1e-12)
    failure = actual < DEMAND
    return np.concatenate((actual.sum(axis=-1, keepdims=True), failure,
                           failure.any(axis=-1, keepdims=True)), axis=-1).reshape(-1, *true.shape[:2], 4)


def confidence(by_track, draws):
    boot = by_track[draws].mean(axis=1)
    return by_track.mean(axis=0), *np.quantile(boot, [.025, .975], axis=0)


def prediction_row(p, target, gate):
    n = p.shape[-2]
    flat = np.sort(p, axis=-2)
    # Sample CRPS computed exactly from the sorted empirical distribution.
    w = (2*np.arange(n)+1-n) / (n*n)
    crps = abs(flat-target[..., None, :]).mean(axis=-2) - np.einsum("...mk,m->...k", flat, w)
    row = dict(crps=crps.mean(), active_brier=np.mean(((flat[..., 0] > 0).mean(axis=-1)
               - (target[..., 0] > 0))**2), gated_fraction=gate.mean())
    for prob in [.80, .90, .95]:
        lower, upper = np.quantile(flat, [(1-prob)/2, (1+prob)/2], axis=-2, method="inverted_cdf")
        row[f"coverage{int(prob*100)}"] = np.mean((target >= lower) & (target <= upper))
        row[f"width{int(prob*100)}"] = np.mean(upper-lower)
        high = np.quantile(flat, prob, axis=-2, method="inverted_cdf")
        row[f"above_upper{int(prob*100)}"] = np.mean(target > high)
    return row


def physical_floor(truth):
    required = (2**DEMAND-1)*(1+truth)/effective_gains()
    per_frame = np.maximum((required > 1).sum(axis=2), required.sum(axis=2) > 1)
    return np.mean(per_frame)/2


def fit_policy(outputs, budget, cluster_margin=False):
    measured = outputs.mean(axis=(1, 2))
    risk = measured[:, 1:3]
    if cluster_margin:
        track_mean = outputs[..., 1:3].mean(axis=2)
        risk = risk + CLUSTER_MARGIN_Z*track_mean.std(axis=1, ddof=1)/np.sqrt(track_mean.shape[1])
    return solve(measured[None, :, 0], risk[None, :, :].transpose(2, 0, 1),
                 [budget-RISK_MARGIN]*2)


def apply_policy(policy, candidates):
    return np.einsum("p,ptfm->tfm", policy.weights, candidates[policy.maps[:, 0]])


def run(path, output, confirmation_path=None):
    with np.load(path, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    if confirmation_path is not None:
        with np.load(confirmation_path, allow_pickle=False) as confirmation:
            previous_seeds = np.concatenate([data[f"{part}_seeds"] for part in ("train", "cal", "test")])
            assert not np.intersect1d(previous_seeds, confirmation["test_seeds"]).size
            data.update({name: confirmation[name] for name in confirmation.files})
        scenarios = (("confirmation_nominal", STRESS_SHADOW_DB, 0., True, False),
                     ("confirmation_stress", STRESS_SHADOW_DB, STRESS_SHADOW_DB, True, True))
        predictors = ("passive", "gated_projection")
    else:
        scenarios = (("nominal", 0., 0., False, False),
                     ("shift_uncalibrated", 0., STRESS_SHADOW_DB, False, True),
                     ("stress_calibrated", STRESS_SHADOW_DB, STRESS_SHADOW_DB, True, True))
        predictors = PREDICTORS
    rows, comparisons, accuracy = [], [], []
    rng = np.random.default_rng(245002)
    ntracks = len(data["test"])
    draws = rng.integers(0, ntracks, (4000, ntracks))
    for scenario, training_shadow, testing_shadow, calib_drift, test_drift in scenarios:
        start = perf_counter()
        cal = data["cal_drift" if calib_drift else "cal"]
        test = data["test_drift" if test_drift else "test"]
        target_cal = interference(cal, data["cal_seeds"], training_shadow)[:, 3:]
        target_test = interference(test, data["test_seeds"], testing_shadow)[:, 3:]
        model = Forecaster(data["train"], interference(data["train"], data["train_seeds"], training_shadow))
        per_method = {}
        passive_preds = None
        for method in predictors:
            if method == "future_oracle":
                p_cal, p_test = target_cal[..., None, :], target_test[..., None, :]
            else:
                p_cal, _ = model.predict(cal[:, :-1], method)
                p_test, gates = model.predict(test[:, :-1], method)
                if method == "passive":
                    passive_preds = p_test
                if method.startswith("gated"):
                    np.testing.assert_array_equal(p_test[~gates], passive_preds[~gates])
                accuracy.append(dict(scenario=scenario, method=method, tracks=ntracks,
                                     transitions=np.prod(target_test.shape[:2]), **prediction_row(p_test, target_test, gates)))
            cal_candidates = policy_outputs(p_cal, target_cal)
            test_candidates = policy_outputs(p_test, target_test)
            per_method[method] = {}
            for budget in BUDGETS:
                policy = fit_policy(cal_candidates, budget, cluster_margin=confirmation_path is not None)
                selected_cal = apply_policy(policy, cal_candidates).mean(axis=1)
                selected_test = apply_policy(policy, test_candidates).mean(axis=1)
                per_method[method][budget] = selected_test
                center, low, high = confidence(selected_test, draws)
                assert max(selected_cal.mean(axis=0)[1:3]) <= budget-RISK_MARGIN+policy.slack+1e-7
                rows.append(dict(scenario=scenario, method=method, target_risk=budget,
                                 calibration_reserve=RISK_MARGIN, cluster_margin=confirmation_path is not None,
                                 min_cal_slack=policy.slack,
                                 cal_goodput=selected_cal.mean(axis=0)[0],
                                 cal_risk1=selected_cal.mean(axis=0)[1], cal_risk2=selected_cal.mean(axis=0)[2],
                                 physical_risk_floor=physical_floor(target_test), test_tracks=ntracks,
                                 test_transitions=np.prod(target_test.shape[:2]), test_goodput=center[0],
                                 test_goodput_low=low[0], test_goodput_high=high[0],
                                 test_risk1=center[1], test_risk2=center[2], test_joint_failure=center[3],
                                 test_risk1_upper=high[1], test_risk2_upper=high[2],
                                 test_interval_pass=max(high[1:3]) <= budget, mixture_terms=len(policy.weights)))
        for budget in BUDGETS:
            for method in (x for x in predictors if x not in ("no_observation", "passive")):
                delta = per_method[method][budget] - per_method["passive"][budget]
                center, low, high = confidence(delta, draws)
                comparisons.append(dict(scenario=scenario, target_risk=budget, method=method,
                                        paired_goodput_delta=center[0], paired_low=low[0], paired_high=high[0],
                                        paired_risk1_delta=center[1], paired_risk2_delta=center[2]))
        print(scenario, f"{perf_counter()-start:.2f}s", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP24_prediction.csv", accuracy)
    write_csv(output/"EXP25b_policy.csv", rows)
    write_csv(output/"EXP25b_paired.csv", comparisons)


if __name__ == "__main__":
    here = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=here/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=here)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    run(args.input, args.out, args.confirmation)
