"""Audit action-threshold calibration using archived second-frame outcomes."""

import argparse
import math
from pathlib import Path

from audit_risk_envelope import find_row

USERS = (1, 2)
BANDS = (0, 1, 2)


def realized_count(row, user):
    expected_integer = int(row["tracks"]) * float(row[f"realized_failure_ue{user}"])
    count = round(expected_integer)
    if not math.isclose(expected_integer, count, rel_tol=0., abs_tol=1e-10):
        raise ValueError("An archived realized rate does not match an integer failure count")
    return count


def group_rows(path, propagation, policy):
    return [find_row(path, shadow_db=propagation, method=policy, power_band=str(band))
            for band in BANDS]


def audit(results):
    directory = results/"frame2"
    diagnostics = directory/"EXP25f_phase2_diagnostics.csv"
    totals = directory/"EXP25f_prefix.csv"
    nominal = group_rows(diagnostics, "3.0", "frozen_3db")
    stressed = group_rows(diagnostics, "6.0", "frozen_3db")
    matched = group_rows(diagnostics, "6.0", "frozen_6db")

    tracks = sum(int(row["tracks"]) for row in nominal)
    stress_count = [0, 0]
    net_extra = [0, 0]
    net_by_band = []
    print("Band | Tracks | Frozen 3 dB predicted risk | Frozen 3 dB realized at 3 dB | "
          "Same actions realized at 6 dB | Net extra UE failures")
    for band, (low, high) in enumerate(zip(nominal, stressed, strict=True)):
        assert low["tracks"] == high["tracks"]
        assert all(low[f"predicted_failure_ue{user}"] == high[f"predicted_failure_ue{user}"] for user in USERS)
        low_count = [realized_count(low, user) for user in USERS]
        high_count = [realized_count(high, user) for user in USERS]
        extra = [after-before for before, after in zip(low_count, high_count, strict=True)]
        stress_count = list(map(sum, zip(stress_count, high_count, strict=True)))
        net_extra = list(map(sum, zip(net_extra, extra, strict=True)))
        net_by_band.append(sum(extra))

        def percent(row, kind):
            return "/".join(f"{100*float(row[f'{kind}_failure_ue{user}']):.4f}%" for user in USERS)

        print(f"{band} | {high['tracks']} | {percent(low, 'predicted')} | "
              f"{percent(low, 'realized')} | {percent(high, 'realized')} | {sum(extra)}")

    aggregate = find_row(totals, shadow_db="6.0", period="frame_2", method="frozen_3db")
    assert int(aggregate["tracks"]) == tracks
    assert all(math.isclose(stress_count[user-1]/tracks, float(aggregate[f"risk{user}"]))
               for user in USERS)
    extra_total = sum(net_extra)
    print(f"Net extra UE failures: {net_extra}, total {extra_total} across {2*tracks} UE-frame outcomes")
    print(f"Mean UE failure rate change: {100*extra_total/(2*tracks):.6f} percentage points")
    print(f"Highest power band: {100*int(stressed[-1]['tracks'])/tracks:.4f}% of tracks")
    if extra_total:
        print(f"Highest power band's share of net extra UE failures: {100*net_by_band[-1]/extra_total:.4f}%")
    for method, rows in (("frozen_3db", stressed), ("frozen_6db", matched)):
        high = rows[-1]
        error = [100*(float(high[f"realized_failure_ue{user}"])-float(high[f"predicted_failure_ue{user}"]))
                 for user in USERS]
        print(f"{method} high-band empirical failure minus prediction: "
              f"{error[0]:+.5f}/{error[1]:+.5f} percentage points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    audit(parser.parse_args().results)
