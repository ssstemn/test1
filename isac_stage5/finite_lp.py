"""Small finite-action LP with two marginal risk constraints and a dual certificate."""
from dataclasses import dataclass

import numpy as np

TOL = 2e-9


@dataclass
class Policy:
    # Each row is one deterministic map of observation to action.
    maps: np.ndarray
    weights: np.ndarray
    slack: float
    gap: float


def restricted_master(columns, objective, b, basis):
    """Primal simplex on three equalities, starting from a feasible basis."""
    matrix = np.column_stack(columns)
    objective = np.array(objective)
    basis = list(basis)
    for _ in range(2000):
        primal = np.linalg.solve(matrix[:, basis], b)
        if min(primal) < -20 * TOL:
            raise RuntimeError("Infeasible basis")
        dual = np.linalg.solve(matrix[:, basis].T, objective[basis])
        reduced_cost = objective - dual @ matrix
        reduced_cost[basis] = 0.
        candidates = np.flatnonzero(reduced_cost > TOL)
        if not candidates.size:
            return basis, np.maximum(0, primal), dual
        entering = candidates[0]
        direction = np.linalg.solve(matrix[:, basis], matrix[:, entering])
        eligible = np.flatnonzero(direction > TOL)
        if not eligible.size:
            raise RuntimeError("Unbounded restricted problem")
        ratio = np.maximum(0, primal[eligible]) / direction[eligible]
        tied = eligible[ratio <= min(ratio) + TOL]
        leaving = tied[np.argmin(np.array(basis)[tied])]
        basis[leaving] = entering
    raise RuntimeError("Restricted simplex iteration limit")


def solve(utility, risks, epsilon):
    """Optimize a common two-user budget on preweighted observation/action tables.

    A restricted master mixes deterministic maps. The pricing step maximizes
    independently per observation, so it certifies against the full action set.
    An explicit phase I minimizes the same additive risk slack for both users.
    """
    if risks.shape != (2, *utility.shape) or len(epsilon) != 2:
        raise ValueError("Expected two user risk matrices with the same shape as utility")
    b = np.array([1., *epsilon])
    obs = np.arange(utility.shape[0])
    best_guess = np.argmin(risks.sum(axis=0), axis=1)[None, :]

    def stats(policy):
        return np.concatenate(([1.], np.sum(risks[:, obs, policy], axis=1))), (
            utility[obs, policy].sum())

    def master(phase_one, initial_maps, initial_weights):
        def initial_stat(maps, weights):
            coefficients = [stats(policy) for policy in maps]
            return (sum(w * coefficient[0] for w, coefficient in zip(weights, coefficients)),
                    sum(w * coefficient[1] for w, coefficient in zip(weights, coefficients)))

        initial_col, initial_utility = initial_stat(initial_maps, initial_weights)
        columns = [np.array([0., 1., 0.]), np.array([0., 0., 1.]), initial_col]
        objective = [0., 0., 0. if phase_one else initial_utility]
        maps_by_index = {2: (initial_maps, initial_weights)}
        basis = [2, 0, 1]
        if phase_one:
            columns.append(np.array([0., -1., -1.]))
            objective.append(-1.)
            excess = initial_col[1:] - b[1:]
            if max(excess) > TOL:
                basis = [2, 3, 1 - int(excess.argmax())]
        utility_price = 0. if phase_one else utility
        for _ in range(1000):
            basis, weights, dual = restricted_master(columns, objective, b, basis)
            scores = utility_price - dual[1] * risks[0] - dual[2] * risks[1]
            pricing = scores.argmax(axis=1)
            gap = max(0., float(scores[obs, pricing].sum() - dual[0]))
            if gap <= TOL:
                out_maps, out_weights = [], []
                slack = 0.
                for index, weight in zip(basis, weights):
                    if index in maps_by_index:
                        maps, mix = maps_by_index[index]
                        out_maps.extend(maps)
                        out_weights.extend(weight * mix)
                    elif phase_one and index == 3:
                        slack = weight
                keep = np.array(out_weights) > TOL
                out_weights = np.array(out_weights)[keep]
                out_weights /= out_weights.sum()
                return Policy(np.array(out_maps)[keep], out_weights, slack, gap)
            col, val = stats(pricing)
            maps_by_index[len(columns)] = (pricing[None, :], np.ones(1))
            columns.append(col)
            objective.append(0. if phase_one else val)
        raise RuntimeError("Column generation iteration limit")

    phase_one = master(True, best_guess, np.ones(1))
    if phase_one.slack > 10 * TOL:
        return phase_one
    return master(False, phase_one.maps, phase_one.weights)
