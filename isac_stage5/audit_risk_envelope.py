"""Audit propagation-mismatch bounds using saved result tables and exact normal tails."""

import argparse
import csv
import math
from pathlib import Path

LOG_SCALE_SLOPE = 1 / math.sqrt(2 * math.pi * math.e)
SERVICE_BUDGET = 0.10


def find_row(path, **conditions):
    with path.open(encoding="utf-8", newline="") as stream:
        matches = [
            row for row in csv.DictReader(stream)
            if all(row[field] == value for field, value in conditions.items())
        ]
    if len(matches) != 1:
        raise ValueError(f"Expected one row in {path.name} for {conditions}")
    return matches[0]


def normal_tail(z_db, shadow_std_db):
    return 0.5 * math.erfc(z_db / (math.sqrt(2) * shadow_std_db))


def mismatch_interval(reference_db, risk_upper, budget=SERVICE_BUDGET):
    """Return the interval implied by the uniform log-scale bound."""
    if reference_db <= 0 or not 0 <= risk_upper <= budget <= 1:
        raise ValueError("Expected a positive reference and risk upper bound within the budget")
    ratio = math.exp((budget - risk_upper) / LOG_SCALE_SLOPE)
    return reference_db / ratio, reference_db * ratio


def check_formula():
    for z_db in (-20., -7., -1., 0., 1., 7., 20.):
        for sigma in (0.5, 2., 6., 12.):
            z = z_db / sigma
            slope = z * math.exp(-z*z/2) / math.sqrt(2 * math.pi)
            difference = (normal_tail(z_db, sigma*math.exp(1e-5))
                          - normal_tail(z_db, sigma*math.exp(-1e-5))) / (2e-5)
            assert abs(slope - difference) <= 1e-8
            assert abs(slope) <= LOG_SCALE_SLOPE + 1e-12
        observed = abs(normal_tail(z_db, 6.34) - normal_tail(z_db, 6.))
        assert observed <= LOG_SCALE_SLOPE * math.log(6.34/6.) + 1e-12

    def mixture(sigma):
        # In the remaining 84.48% of states, the interferer is off and demand succeeds.
        return .1552 * (normal_tail(3., sigma) + normal_tail(-12., sigma)) / 2

    peak = math.sqrt((12**2-3**2) / (2*math.log(12/3)))
    assert max(mixture(5.), mixture(8.)) < SERVICE_BUDGET < mixture(peak)
    print(f"Analytic nonmonotonic example, peak at {peak:.4f} dB")
    print(f"  5 dB: {mixture(5.):.6f}, peak: {mixture(peak):.6f}, 8 dB: {mixture(8.):.6f}")


def audit(results):
    check_formula()
    archived = results/"steady_budget"/"EXP25g_closed_loop.csv"
    print("Policy | window | 6 dB upper (%) | sufficient sigma interval (dB)")
    for method in ("full_steady_budget", "frozen_6db"):
        for period in ("steady", "all"):
            row = find_row(archived, shadow_db="6.0", method=method, period=period)
            upper = float(row["max_risk_upper"])
            assert upper == max(float(row["risk1_upper"]), float(row["risk2_upper"]))
            lo, hi = mismatch_interval(6., upper)
            for endpoint in (lo, hi):
                assert abs(upper + LOG_SCALE_SLOPE*abs(math.log(endpoint/6.)) - SERVICE_BUDGET) <= 1e-14
            print(f"{method} | {period} | {100*upper:.4f} | [{lo:.4f}, {hi:.4f}]")

    forecast = results/"EXP24_prediction.csv"
    before = find_row(forecast, scenario="shift_uncalibrated", method="passive")
    after = find_row(forecast, scenario="stress_calibrated", method="passive")
    print("Archived passive 95th-percentile exceedance:",
          f"{100*float(before['above_upper95']):.3f}% -> {100*float(after['above_upper95']):.3f}%")

    comparison = results/"startup"/"EXP25d_paired.csv"
    active = find_row(comparison, case="stress_3db", period="steady", baseline="closed_loop_passive")
    print(f"Archived active increment: {float(active['goodput_delta']):.5f}, "
          f"95% interval [{float(active['goodput_delta_lower']):.5f}, "
          f"{float(active['goodput_delta_upper']):.5f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    audit(parser.parse_args().results)
