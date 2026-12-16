"""Audit fixed-ZF feasibility and EXP25g policy changes from archived CSVs."""

import argparse
import csv
from math import isclose
from pathlib import Path


METHODS = ("none", "passive", "fusion", "current_oracle", "future_oracle")
CONDITION = ("rcs_m2", "geometry_rho", "power_rho", "demand_bps_hz", "risk_budget")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assert_close(observed, expected):
    if not isclose(observed, expected, abs_tol=1e-8, rel_tol=0.):
        raise ValueError(f"Expected {expected:.12g}, got {observed:.12g}")


def by_condition(rows):
    index = {tuple(row[key] for key in CONDITION): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate finite-state conditions")
    return index


def finite_state(results):
    benchmark = read_rows(results/"EXP25a_risk_goodput.csv")
    print("Demand | Budget | Feasible conditions (of 8) in method order")
    print("Order:", ", ".join(METHODS))
    for demand in (.5, 1.):
        for budget in (.1, .2, .3, .4):
            setting = [r for r in benchmark if float(r["demand_bps_hz"]) == demand
                       and float(r["risk_budget"]) == budget]
            counts = []
            for method in METHODS:
                rows = by_condition([r for r in setting if r["method"] == method])
                if len(rows) != 8:
                    raise ValueError("Expected eight conditions per method")
                counts.append(sum(r["feasible"] == "True" for r in rows.values()))
                for row in rows.values():
                    assert_close(float(row["continuous_oracle_risk_floor"]), demand/6)
                    if method == "future_oracle":
                        assert_close(float(row["min_common_slack"]), max(0., demand/6-budget))
            print(f"{demand:.1f} | {budget:.0%} | {counts}")
    print("Max recorded pricing gap:", max(float(r["dual_gap"]) for r in benchmark))

    base = by_condition(read_rows(results/"EXP25a_effects.csv"))
    fine = by_condition(read_rows(results/"refinement"/"EXP25a_effects.csv"))
    if base.keys() != fine.keys():
        raise ValueError("Power grids cover different finite-state conditions")
    comparable = [key for key, row in base.items() if row["comparable"] == "True"]
    fine_comparable = {key for key, row in fine.items() if row["comparable"] == "True"}
    if set(comparable) != fine_comparable:
        raise ValueError("The comparable set changed after refining the power grid")
    differences = [abs(float(base[key]["model_fusion_minus_passive"])
                       - float(fine[key]["model_fusion_minus_passive"])) for key in comparable]
    print(f"Comparable: {len(comparable)}/{len(base)}. "
          f"Max gain change with 81 splits: {max(differences):.8f} bit/s/Hz.")


def closed_loop(results):
    root = results/"steady_budget"
    old, full = "frozen_6db", "full_steady_budget"
    calibration = {(r["method"], int(r["history_frames"])): r
                   for r in read_rows(root/"EXP25g_calibration.csv")}
    for n in (1, 2, 3):
        a, b = (calibration[name, n] for name in (old, full))
        assert_close(float(a["minimum_adjusted_risk"]), float(b["minimum_adjusted_risk"]))
        if n < 3 and any(a[k] != b[k] for k in ("rules", "weights", "selected_adjusted_risk")):
            raise ValueError("A startup rule changed in the steady-only comparison")
        assert_close(float(b["internal_budget"]), .09 if n < 3 else .10)
        print(f"History {n}: internal budget {a['internal_budget']} -> {b['internal_budget']}, "
              f"selected adjusted risk {float(a['selected_adjusted_risk']):.4%} -> "
              f"{float(b['selected_adjusted_risk']):.4%}, "
              f"anchor {float(a['demand_anchor_weight']):.4%} -> "
              f"{float(b['demand_anchor_weight']):.4%}")

    outcomes = {(r["period"], r["method"]): r for r in read_rows(root/"EXP25g_closed_loop.csv")
                if float(r["shadow_db"]) == 6.}
    paired = {r["period"]: r for r in read_rows(root/"EXP25g_paired.csv")
              if float(r["shadow_db"]) == 6. and r["method"] == full}
    for period, frames in (("startup", 3), ("steady", 13), ("all", 16)):
        a, b = (outcomes[period, name] for name in (old, full))
        for row in (a, b):
            if int(row["tracks"]) != 900 or int(row["frames"]) != frames:
                raise ValueError("Unexpected closed-loop sample size")
            if float(row["max_risk_upper"]) > .10 or row["interval_pass"] != "True":
                raise ValueError("The archived user risk upper endpoint exceeds 10%")
        delta = paired[period]
        assert_close(float(b["goodput"])-float(a["goodput"]), float(delta["goodput_delta"]))
        assert_close(float(b["risk1"])-float(a["risk1"]), float(delta["risk1_delta"]))
        assert_close(float(b["risk2"])-float(a["risk2"]), float(delta["risk2_delta"]))
        print(f"{period}: goodput {float(a['goodput']):.5f} -> {float(b['goodput']):.5f}, "
              f"paired gain {float(delta['goodput_delta']):+.5f} "
              f"[{float(delta['goodput_delta_lower']):+.5f}, "
              f"{float(delta['goodput_delta_upper']):+.5f}], max risk upper "
              f"{float(a['max_risk_upper']):.4%} -> {float(b['max_risk_upper']):.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    args = parser.parse_args()
    finite_state(args.results)
    closed_loop(args.results)


if __name__ == "__main__":
    main()
