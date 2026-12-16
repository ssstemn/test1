"""Audit shadow-risk bounds using the archived jammer's activity probabilities."""

import argparse
import math
from pathlib import Path
from statistics import mean

from audit_policy_mix import REFERENCE_DB, rate_cap, upper_risks
from audit_risk_envelope import LOG_SCALE_SLOPE, SERVICE_BUDGET, find_row

# Parameters of the finite-horizon activity chain in exp23a.states.
INITIAL_ACTIVE = .65
OFF_TO_ON = .23
ON_TO_OFF = .14
STARTUP_FRAMES = 3


def activity_probabilities(frames, initial=INITIAL_ACTIVE, off_to_on=OFF_TO_ON, on_to_off=ON_TO_OFF):
    """Marginal active probabilities before each frame's service outcome."""
    if frames < 1 or any(not 0 <= value <= 1 for value in (initial, off_to_on, on_to_off)):
        raise ValueError("Use a positive horizon and valid probabilities")
    active = initial
    schedule = []
    for _ in range(frames):
        schedule.append(active)
        active = active*(1-on_to_off) + (1-active)*off_to_on
    return schedule


def audit(results, low_db, high_db):
    if not 0 < low_db <= REFERENCE_DB <= high_db:
        raise ValueError("Use positive bounds containing the 6 dB reference")
    archived = results/"steady_budget"/"EXP25g_closed_loop.csv"
    paired = results/"steady_budget"/"EXP25g_paired.csv"
    prefix = results/"frame2"/"EXP25f_prefix.csv"
    baseline = dict(shadow_db="6.0", method="frozen_6db")
    faster = dict(shadow_db="6.0", method="full_steady_budget")
    rows = {period: find_row(archived, period=period, **faster) for period in ("steady", "all")}
    frames = int(rows["all"]["frames"])
    steady_frames = int(rows["steady"]["frames"])
    assert frames - steady_frames == STARTUP_FRAMES
    probabilities = activity_probabilities(frames)
    radius = max(abs(math.log(scale/REFERENCE_DB)) for scale in (low_db, high_db))
    surcharge = LOG_SCALE_SLOPE*radius

    print("Window | Mean activity | Upper risk at 6 dB | Upper risk on requested interval")
    interval_limits = []
    for i in range(STARTUP_FRAMES):
        phase = f"frame_{i+1}"
        row = find_row(prefix, period=phase, **baseline)
        activity = probabilities[i]
        upper = float(row["family_upper"])
        bound = upper + activity*surcharge
        interval_limits.append((SERVICE_BUDGET-upper)/(LOG_SCALE_SLOPE*activity))
        assert float(find_row(paired, period=phase, **faster)["goodput_delta"]) == 0
        print(f"{phase} | {activity:.9f} | {upper:.9f} | {bound:.9f}")

    activity_by_window = {"steady": mean(probabilities[STARTUP_FRAMES:]), "all": mean(probabilities)}
    for period, row in rows.items():
        activity = activity_by_window[period]
        upper = max(upper_risks(row))
        bound = upper + activity*surcharge
        interval_limits.append((SERVICE_BUDGET-upper)/(LOG_SCALE_SLOPE*activity))
        print(f"{period} | {activity:.9f} | {upper:.9f} | {bound:.9f}")

    common_radius = min(interval_limits)
    interval = (REFERENCE_DB*math.exp(-common_radius), REFERENCE_DB*math.exp(common_radius))
    print(f"Common model interval: [{interval[0]:.6f}, {interval[1]:.6f}] dB")
    print(f"Requested interval passes: {radius <= common_radius}")
    margin = SERVICE_BUDGET-max(upper_risks(rows["steady"]))
    if surcharge:
        print(f"Largest steady activity multiplier at the same reference risk: {margin/surcharge:.9f}")

    # Reuse the previous, independently valid rate-weighted throughput bound.
    cap = rate_cap()
    steady_rows = (find_row(archived, period="steady", **baseline), rows["steady"])
    scheduled = sum(float(row["goodput_upper"])+cap*sum(upper_risks(row)) for row in steady_rows)
    gain_anchor = float(find_row(paired, period="steady", **faster)["goodput_delta_lower"])
    steady_gain = gain_anchor - scheduled*surcharge
    print(f"Steady gain lower: {steady_gain:.9f} bit/s/Hz")
    print(f"Full-trajectory gain lower: {steady_frames/frames*steady_gain:.9f} bit/s/Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--low-db", type=float, default=5.5)
    parser.add_argument("--high-db", type=float, default=6.5)
    args = parser.parse_args()
    audit(args.results, args.low_db, args.high_db)
