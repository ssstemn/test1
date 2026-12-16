"""Screen non-ZF beams with archived finite-state observations and unchanged service."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from exp23a import NT, UE, geometry, steering
from exp24_25b import effective_gains
from exp25a import breakpoint_metrics, confidence, evaluate, heldout, laws
from finite_lp import solve


BUDGET = .10
DEMAND = .50


def frozen_model():
    """The 12-state geometry and interference law used by EXP25a."""
    grid = np.array(list(product((65., 95.), (-12., 12.))))
    positions = np.repeat(grid, 3, axis=0)
    powers = np.tile([0., 3., 12.], len(grid))
    interference = powers[:, None]*(40/np.linalg.norm(
        positions[:, None, :]-UE, axis=2))**2.5
    prior = np.full(len(positions), 1/len(positions))
    return positions, powers, interference, prior


def transition(positions, powers, geometry_memory, power_memory):
    same_position_coordinates = positions[:, None, :] == positions[None, :, :]
    motion = np.where(same_position_coordinates, (1+geometry_memory)/2,
                      (1-geometry_memory)/2).prod(axis=2)
    power = power_memory*(powers[:, None] == powers[None, :])+(1-power_memory)/3
    return motion*power


def optimize(metrics, prior, state_transition, observations):
    training, testing = observations
    model = laws(training, testing, prior, state_transition)["passive"]
    utility, risk1, risk2 = (model @ metrics)[:3]
    policy = solve(utility, np.stack((risk1, risk2)), [BUDGET]*2)
    fitted = evaluate(policy, model, metrics)[:3]
    tested = heldout(policy, "passive", testing, state_transition, metrics)[:3]
    tested_points = tested.mean(axis=2) @ prior
    return policy, fitted, tested, tested_points


def small_beam_codebook():
    """ZF and a small angle in the two-user desired gain and leakage trade-off."""
    angles = np.array([geometry(user)[1] for user in UE])
    channel = steering(angles, NT).conj()
    channel /= np.linalg.norm(channel, axis=1, keepdims=True)
    matched = channel.conj().T
    other = matched[:, ::-1]
    overlap = (other.conj()*matched).sum(axis=0)
    rho = abs(overlap[0])
    aligned_other = other*(overlap/rho)
    null_beams = (matched-rho*aligned_other)/np.sqrt(1-rho**2)
    mrt = effective_gains()/(1-rho**2)
    alpha = np.arcsin(rho)
    codebook = []
    for angle in product((0., alpha/8), repeat=2):
        offsets = np.asarray(angle)
        beams = null_beams*np.cos(offsets)+aligned_other*np.sin(offsets)
        np.testing.assert_allclose(np.linalg.norm(beams, axis=0), 1.)
        response = mrt[:, None]*abs(channel @ beams)**2
        direct = np.diag(response)
        leakage = response[np.arange(2), [1, 0]]
        np.testing.assert_allclose(direct, mrt*np.cos(alpha-offsets)**2)
        np.testing.assert_allclose(leakage, mrt*np.sin(offsets[::-1])**2, atol=1e-12)
        codebook.append((beams, direct, leakage))
    return rho, mrt, codebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=Path(__file__).parent/
                        "results"/"stage4_regression"/"observations.npz")
    args = parser.parse_args()
    with np.load(args.observations, allow_pickle=False) as archive:
        observations = (archive["1.0_0.0_0"], archive["1.0_0.0_1"])

    rho, mrt, codebook = small_beam_codebook()
    print(f"rho={rho:.9f}, MRT vs ZF gain={-10*np.log10(1-rho**2):.6f} dB, "
          f"capacity increment cap={-np.log2(1-rho**2):.8f} bit/s/Hz/user")

    positions, jnr, interference, prior = frozen_model()
    split = np.linspace(0, 1, 81)
    powers = np.column_stack((split, 1-split))
    tilt = np.arcsin(rho)/8
    tables = []
    for _, self_gain, leakage in codebook:
        caps = np.log2(1 + self_gain*powers[:, None, :] /
                       (1+interference+leakage*powers[:, None, ::-1]))
        tables.append(breakpoint_metrics(caps, DEMAND))
    metrics = {"zf": tables[0], "beam_bank": np.concatenate(tables, axis=2)}

    # Upper endpoints of each split cell, simultaneously, cover continuous power.
    edges = np.linspace(0, 1, 161)
    upper_powers = np.column_stack((edges[1:], 1-edges[:-1]))
    upper_caps = np.log2(1 + mrt*upper_powers[:, None, :]/(1+interference))
    metrics["optimistic_upper"] = breakpoint_metrics(upper_caps, DEMAND)
    print(f"feasible tilt={np.rad2deg(tilt):.6f} degrees, "
          f"upper power slack={1/(len(edges)-1):.5%}")
    for demand in (DEMAND, 1.):
        required = (2**demand-1)*(1+interference)/mrt
        a = prior @ (required > 1)
        b = prior @ ((required <= 1).all(axis=1) & (required.sum(axis=1) > 1))
        print(f"Optimistic continuous-power oracle, d={demand:.2f}, "
              f"unavoidable mass={a}, conflict mass={b:.8f}, "
              f"min max-user risk={max(*a, (sum(a)+b)/2):.8f}")

    print("geometry_memory,power_memory,mode,model_slack,model_goodput,"
          "test_goodput,test_risk1,test_risk2,pricing_gap")
    for geometry_memory, power_memory in ((1., .8), (.5, .8), (.5, .25)):
        law = transition(positions, jnr, geometry_memory, power_memory)
        result = {}
        for name, table in metrics.items():
            policy, fitted, tested, points = optimize(table, prior, law, observations)
            goodput = f"{fitted[0]:.8f},{points[0]:.8f}" if policy.slack <= 2e-8 else ","
            print(f"{geometry_memory},{power_memory},{name},{policy.slack:.8f},"
                  f"{goodput},{points[1]:.8f},{points[2]:.8f},{policy.gap:.3e}")
            result[name] = (policy.slack, fitted, tested)

        low, feasible, high = (result[name] for name in metrics)
        if not low[0]+1e-7 >= feasible[0] >= high[0]-1e-7:
            raise RuntimeError("The nested models give inconsistent feasibility")
        if low[0] <= 2e-8:
            if not low[1][0]-1e-7 <= feasible[1][0] <= high[1][0]+1e-7:
                raise RuntimeError("The feasible bank falls outside the optimization envelope")
            delta, half_width = confidence(feasible[2][0]-low[2][0], prior)
            print(f"model gain {feasible[1][0]-low[1][0]:.8f}, "
                  f"maximum model gain over grid ZF {high[1][0]-low[1][0]:.8f}, "
                  f"held-out paired delta {delta:.8f}, half-width {half_width:.8f}")


if __name__ == "__main__":
    main()
