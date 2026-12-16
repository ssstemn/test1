"""EXP25a: fixed-ZF finite-state service contracts from Stage 4 observations."""
import argparse
import csv
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from finite_lp import solve

METHODS = ("none", "passive", "fusion", "current_oracle", "future_oracle")
METRICS = ("goodput", "risk1", "risk2", "joint_fail", "schedule1", "schedule2", "coding_fail1", "coding_fail2")


def actions(stage4, splits, demand):
    """Rates at each capacity breakpoint, plus zero and the demand threshold."""
    p = np.linspace(0, 1, splits)
    powers = np.column_stack((p, 1-p))
    caps = np.log2(1 + powers[:, None, :] * stage4.G / (1+stage4.I))
    assert np.all(powers >= 0) and np.allclose(powers.sum(axis=1), 1, atol=1e-12, rtol=0)
    return breakpoint_metrics(caps, demand)


def breakpoint_metrics(capacities, demand):
    """Build the action tables from rows of per-state capacity breakpoints."""
    rows = []
    for cap in capacities:
        rate1, rate2 = [np.unique(np.r_[0., demand, cap[:, k]]) for k in range(2)]
        r1, r2 = np.meshgrid(rate1, rate2, indexing="ij")
        rates = np.column_stack((r1.ravel(), r2.ravel()))
        success = cap[None, :, :] >= rates[:, None, :]
        goodput = rates[:, None, :] * success
        failed = goodput < demand
        scheduled = np.broadcast_to(rates[:, None, :] > 0, success.shape)
        metrics = np.stack((goodput.sum(axis=2), failed[..., 0], failed[..., 1],
                            failed.any(axis=2), scheduled[..., 0], scheduled[..., 1],
                            scheduled[..., 0] & ~success[..., 0],
                            scheduled[..., 1] & ~success[..., 1]), axis=-1)
        rows.append(metrics)
    result = np.concatenate(rows, axis=0).transpose(2, 1, 0)
    assert np.all(result[1:4, :, 0] == 1) and np.all(result[0, :, 0] == 0)
    return result


def laws(train, test, prior, transition):
    assert np.all(train[..., 1] % 16 == train[..., 0])
    assert np.all(test[..., 1] % 16 == test[..., 0])
    counts = np.stack([np.bincount(state[:, 1].astype(int), minlength=64) for state in train])
    fine = (counts + 4/64) / (train.shape[1] + 4)
    coarse = fine.reshape(-1, 4, 16).sum(axis=1)
    predicted = dict(none=prior[None, :] @ transition,
                     passive=(prior[:, None] * coarse).T @ transition,
                     fusion=(prior[:, None] * fine).T @ transition,
                     current_oracle=prior[:, None] * transition,
                     future_oracle=np.diag(prior @ transition))
    assert np.allclose(predicted["fusion"].reshape(4, 16, -1).sum(axis=0), predicted["passive"])
    assert all(abs(x.sum()-1) < 1e-12 for x in predicted.values())
    return predicted


def continuous_physical_risk(stage4, prior, demand):
    """Future-state power bound, tight for symmetric two-user inputs."""
    required = (2**demand - 1) * (1 + stage4.I) / stage4.G
    unavoidable = np.maximum((required > 1).sum(axis=1), required.sum(axis=1) > 1)
    return float(prior @ unavoidable / 2)


def evaluate(policy, joint_law, metrics):
    def value(observation_law, selected):
        return np.einsum("os,mso->m", observation_law, metrics[:, :, selected])

    return sum(weight * value(joint_law, selected) for weight, selected in zip(policy.weights, policy.maps))


def heldout(policy, method, testing, transition, metrics):
    n_state, n_test = testing.shape[:2]
    if method == "future_oracle":
        # Different action for each future state, which is integrated analytically.
        by_future = sum(w * metrics[:, np.arange(n_state), act]
                        for w, act in zip(policy.weights, policy.maps))
        return np.repeat((by_future @ transition.T)[:, :, None], n_test, axis=2)
    if method == "none":
        labels = np.zeros((n_state, n_test), dtype=int)
    elif method == "current_oracle":
        labels = np.broadcast_to(np.arange(n_state)[:, None], (n_state, n_test))
    else:
        labels = testing[..., int(method == "fusion")].astype(int)
    conditional = transition @ metrics
    return sum(w * conditional[:, np.arange(n_state)[:, None], selected[labels]]
               for w, selected in zip(policy.weights, policy.maps))


def confidence(by_state, prior):
    """Normal-approximation interval for independent observations within each fixed state."""
    standard_error = np.sqrt(np.sum(prior ** 2 * by_state.var(axis=-1, ddof=1) / by_state.shape[-1]))
    return float(prior @ by_state.mean(axis=-1)), float(1.96 * standard_error)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(input_path, output, stage4, splits, quick):
    with np.load(input_path, allow_pickle=False) as archive:
        observations = {key: archive[key] for key in archive.files if "_0.0_" in key}
    benchmark = []
    effects = []
    demands = [.5, 1.] if not quick else [.5]
    budgets = [.1, .2, .3, .4] if not quick else [.1, .3]
    for demand in demands:
        result = actions(stage4, splits, demand)
        for rcs in [.1, 1.] if not quick else [1.]:
            training = observations[f"{rcs}_0.0_0"]
            testing = observations[f"{rcs}_0.0_1"]
            for rho in [.5, 1.] if not quick else [1.]:
                for rp in [.25, .8] if not quick else [.8]:
                    transition = stage4.transition(rho, rp)
                    prior = stage4.B
                    predicted = laws(training, testing, prior, transition)
                    weighted = {k: v @ result for k, v in predicted.items()}
                    condition = dict(rcs_m2=rcs, geometry_rho=rho, power_rho=rp,
                                     demand_bps_hz=demand, power_splits=splits, actions=result.shape[-1],
                                     continuous_oracle_risk_floor=continuous_physical_risk(stage4, prior @ transition, demand))
                    for epsilon in budgets:
                        fits = {}
                        for method in METHODS:
                            start = perf_counter()
                            table = weighted[method]
                            policy = solve(table[0], table[1:3], [epsilon, epsilon])
                            model = evaluate(policy, predicted[method], result)
                            assert max(model[1:3]) <= epsilon + policy.slack + 1e-7
                            observed = heldout(policy, method, testing, transition, result)
                            evaluation = dict(condition, risk_budget=epsilon, method=method,
                                              feasible=policy.slack <= 2e-8, min_common_slack=policy.slack,
                                              dual_gap=policy.gap, mix_components=len(policy.weights),
                                              independent_test_observations=testing.shape[0]*testing.shape[1],
                                              solve_eval_ms=(perf_counter()-start)*1e3)
                            for i, key in enumerate(METRICS):
                                evaluation[f"model_{key}"] = model[i]
                                evaluation[f"test_{key}"], evaluation[f"test_{key}_ci95_half_width"] = (
                                    confidence(observed[i], prior))
                            benchmark.append(evaluation)
                            fits[method] = (policy, model, observed)
                        pp, pm, pt = fits["passive"]
                        jp, jm, jt = fits["fusion"]
                        def lift(maps):
                            return maps[:, np.arange(64) % 16]
                        lifted_policy = type(pp)(lift(pp.maps), pp.weights, pp.slack, pp.gap)
                        assert np.allclose(pm, evaluate(lifted_policy, predicted["fusion"], result))
                        feasible = {k: v[0].slack <= 2e-8 for k, v in fits.items()}
                        ordered = ["none", "passive", "fusion", "current_oracle", "future_oracle"]
                        for left, right in zip(ordered, ordered[1:]):
                            assert fits[left][0].slack >= fits[right][0].slack - 1e-7
                            if feasible[left]:
                                assert feasible[right] and fits[right][1][0] >= fits[left][1][0] - 1e-7
                        f = feasible["passive"] and feasible["fusion"]
                        delta, width = confidence(jt[0]-pt[0], prior)
                        passive_risk = pt[1:3].mean(axis=-1) @ prior
                        fusion_risk = jt[1:3].mean(axis=-1) @ prior
                        effects.append(dict(condition, risk_budget=epsilon, comparable=f,
                                            both_test_point_risks_within_budget=(f and
                                                max(passive_risk.max(), fusion_risk.max()) <= epsilon + 1e-7),
                                            model_fusion_minus_passive=jm[0]-pm[0] if f else np.nan,
                                            test_fusion_minus_passive=delta if f else np.nan,
                                            paired_test_ci95_half_width=width if f else np.nan,
                                            current_oracle_minus_passive=fits["current_oracle"][1][0]-pm[0] if f else np.nan,
                                            future_oracle_min_common_slack=fits["future_oracle"][0].slack))
                        assert fits["future_oracle"][0].slack >= (
                            condition["continuous_oracle_risk_floor"]-epsilon-1e-7)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25a_risk_goodput.csv", benchmark)
    write_csv(output/"EXP25a_effects.csv", effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4", type=Path, default=Path(__file__).resolve().parents[1]/"isac_stage4")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--splits", type=int, default=21)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.splits < 3:
        parser.error("--splits must be at least 3")
    sys.path.insert(0, str(args.stage4.resolve()))
    import run as upstream
    run(args.input or args.stage4/"results"/"observations.npz", args.out,
        upstream, args.splits, args.quick)


if __name__ == "__main__":
    main()
