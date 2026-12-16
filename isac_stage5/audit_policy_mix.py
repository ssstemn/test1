"""Check episode-level policy mixtures against archived EXP25g results."""

import argparse
import ast
import math
from pathlib import Path

from audit_risk_envelope import LOG_SCALE_SLOPE, SERVICE_BUDGET, find_row

REFERENCE_DB = 6.0


def rate_cap():
    """Read the finite rate grid without importing the simulation."""
    path = Path(__file__).with_name("exp24_25b.py")
    for item in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(item, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "RATES" for target in item.targets
        ):
            return max(ast.literal_eval(item.value.args[0]))
    raise ValueError("EXP25g rate grid not found")


def upper_risks(row):
    return tuple(float(row[field]) for field in ("risk1_upper", "risk2_upper"))


def weight_interval(low_risk, high_risk, available_budget):
    """Solve all user/window constraints for the probability of the high policy."""
    lower, upper = 0., 1.
    for low, high in zip(low_risk, high_risk, strict=True):
        slope = high - low
        if slope > 0:
            upper = min(upper, (available_budget-low)/slope)
        elif slope < 0:
            lower = max(lower, (available_budget-low)/slope)
        elif low > available_budget:
            return None
    return (lower, upper) if lower <= upper else None


def audit(results, low_db, high_db, weight):
    if not 0 < low_db <= REFERENCE_DB <= high_db or not 0 <= weight <= 1:
        raise ValueError("Use a positive interval containing 6 dB and a probability in [0, 1]")
    closed_loop = results/"steady_budget"/"EXP25g_closed_loop.csv"
    comparison = results/"steady_budget"/"EXP25g_paired.csv"
    periods = ("steady", "all")
    methods = ("frozen_6db", "full_steady_budget")
    rows = {(method, period): find_row(closed_loop, shadow_db="6.0", method=method, period=period)
            for method in methods for period in periods}
    low_risks, high_risks = (
        tuple(risk for period in periods for risk in upper_risks(rows[method, period]))
        for method in methods
    )
    radius = max(abs(math.log(value/REFERENCE_DB)) for value in (low_db, high_db))
    surcharge = LOG_SCALE_SLOPE*radius
    allowed = weight_interval(low_risks, high_risks, SERVICE_BUDGET-surcharge)
    if allowed is None:
        raise ValueError("The archived risk bounds provide no feasible mixture for this interval")
    if not allowed[0] <= weight <= allowed[1]:
        raise ValueError(f"Requested weight exceeds the feasible interval {allowed}")
    print(f"Feasible probability of high-throughput policy: [{allowed[0]:.9f}, {allowed[1]:.9f}]")
    print(f"Worst-user risk upper bound, conservative alone: {max(low_risks)+surcharge:.9f}")
    print(f"Worst-user risk upper bound, high-throughput alone: {max(high_risks)+surcharge:.9f}")

    cap = rate_cap()
    scheduled = [float(rows[method, "steady"]["goodput_upper"]) + cap*sum(upper_risks(rows[method, "steady"]))
                 for method in methods]
    anchor = float(find_row(comparison, shadow_db="6.0", method=methods[1], period="steady")["goodput_delta_lower"])
    gain_lower = anchor - sum(scheduled)*surcharge
    steady_fraction = int(rows[methods[1], "steady"]["frames"])/int(rows[methods[1], "all"]["frames"])
    full_anchor = float(find_row(comparison, shadow_db="6.0", method=methods[1], period="all")["goodput_delta_lower"])
    for phase in ("frame_1", "frame_2", "frame_3"):
        startup = find_row(comparison, shadow_db="6.0", method=methods[1], period=phase)
        assert float(startup["goodput_delta"]) == 0.
    assert math.isclose(full_anchor, steady_fraction*anchor, abs_tol=1e-12)
    print(f"Scheduled steady sum-rate upper bounds: {scheduled[0]:.9f}, {scheduled[1]:.9f} bit/s/Hz")
    print(f"Pure-policy paired steady gain lower bound: {gain_lower:.9f} bit/s/Hz")

    for period, fraction, offset in (("steady", 1., 0), ("all", steady_fraction, 2)):
        user_risks = [(1-weight)*low_risks[i]+weight*high_risks[i]+surcharge for i in range(offset, offset+2)]
        assert max(user_risks) <= SERVICE_BUDGET + 1e-12
        print(f"{period}: risk upper bounds {[round(value, 9) for value in user_risks]}, "
              f"mixture gain lower bound {fraction*weight*gain_lower:.9f} bit/s/Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--low-db", type=float, default=5.5)
    parser.add_argument("--high-db", type=float, default=6.5)
    parser.add_argument("--weight", type=float, default=.20)
    args = parser.parse_args()
    audit(args.results, args.low_db, args.high_db, args.weight)
