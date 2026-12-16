"""EXP26a-1 pilot: paired projection matching with and without spatial weighting."""

import argparse
from pathlib import Path

import numpy as np

from exp23a import MOTIONS, Waveform, position, track, write_csv
from exp25f_frame2 import bootstrap


METHODS = ("projection", "whitened_projection")
CAL_SEED = 466000
TEST_SEED = 467000
BOOTSTRAP_SEED = 468001
CAL_PER_MOTION = 12
TEST_PER_MOTION = 18
MOTION_STRIDE = 100
FRAMES = 12


def cohort(wave, base, per_motion, calibration):
    return [row for i, motion in enumerate(MOTIONS) for j in range(per_motion)
            for row in track(wave, base+i*MOTION_STRIDE+j, motion, FRAMES, calibration,
                             methods=METHODS)]


def enrich(rows, threshold, activity):
    frames = []
    for r in rows:
        method = r["method"]
        echo_detection = r["score"] > threshold[method]
        estimate = position(r["estimated_range_m"], r["estimated_angle_deg"])
        pos_error = np.linalg.norm(estimate-[r["x_m"], r["y_m"]])
        range_error = r["estimated_range_m"]-r["range_m"]
        speed_error = r["estimated_radial_mps"]-r["radial_mps"]
        jnr = r["jammer_jnr"]
        fused_power = r["power_with_subtraction"] if echo_detection else r["passive_power"]
        fused_angle = r["doa_with_subtraction"] if echo_detection else r["passive_doa"]
        frames.append(dict(seed=r["seed"], motion=r["motion"], frame=r["frame"], method=method,
                           echo_detected=echo_detection, echo_false_alarm=(r["null_score"] >
                               threshold[method]) if np.isfinite(r["null_score"]) else "",
                           usable_range=bool(echo_detection and abs(range_error) <= 5),
                           bad_lock=bool(not echo_detection or pos_error > 10 or abs(speed_error) > 3),
                           estimated_position_error=pos_error, estimated_range_error=range_error,
                           estimated_speed_error=speed_error, retained_energy=r["retained_energy"],
                           jnr=jnr, beam_jnr_error=max(0, fused_power)-jnr,
                           passive_jnr_error=max(0, r["passive_power"])-jnr,
                           doa_error=fused_angle-r["angle_deg"],
                           activity_detected=bool(fused_power > activity[method]),
                           processing_ms=r["processing_ms"]))
    return frames


def paired_summary(frames):
    measures = ("echo_detected", "usable_range", "bad_lock", "echo_false_alarm")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary, paired = [], []
    for motion in ("all", *MOTIONS):
        by_method = []
        seeds = sorted({r["seed"] for r in frames if motion in ("all", r["motion"])})
        if motion == "all":
            draws = np.concatenate([rng.integers(0, TEST_PER_MOTION, (4000, TEST_PER_MOTION))+
                                    i*TEST_PER_MOTION for i in range(len(MOTIONS))], axis=1)
        else:
            draws = rng.integers(0, len(seeds), (4000, len(seeds)))
        for method in METHODS:
            rows = [r for r in frames if r["method"] == method and motion in ("all", r["motion"])]
            by_seed = {seed:[r for r in rows if r["seed"] == seed] for seed in seeds}
            track_values = np.array([[np.mean([r[k] for r in local if r[k] != ""]) for k in measures]
                                     for local in by_seed.values()])
            by_method.append(track_values)
            stats = track_values.mean(axis=0)
            valid = [r for r in rows if r["echo_detected"]]
            active, inactive = ([r for r in rows if (r["jnr"] > 0) == state] for state in (True, False))
            def rms(group, key):
                return np.sqrt(np.mean([r[key]**2 for r in group])) if group else float("nan")
            summary.append(dict(motion=motion, method=method, tracks=len(seeds), frames=len(rows),
                                **dict(zip(measures, stats, strict=True)),
                                detected_range_rmse=rms(valid, "estimated_range_error"),
                                detected_position_rmse=rms(valid, "estimated_position_error"),
                                detected_speed_rmse=rms(valid, "estimated_speed_error"),
                                jnr_rmse=rms(rows, "beam_jnr_error"),
                                active_doa_rmse=rms(active, "doa_error"),
                                activity_false_alarm=np.mean([r["activity_detected"] for r in inactive]),
                                activity_miss=1-np.mean([r["activity_detected"] for r in active]),
                                time_ms_median=np.median([r["processing_ms"] for r in rows])))
        a, b = by_method
        center, lower, upper, _ = bootstrap(draws, b-a)
        for key, point, low, high in zip(measures, center, lower, upper, strict=True):
            paired.append(dict(motion=motion, metric=key, difference=point, ci_low=low, ci_high=high))
    return summary, paired


def run(output):
    wave = Waveform("per_tone_qpsk")
    init = wave.template(79., 8., 3.)
    sample = steering_snapshot(init)
    a = wave.estimate(sample, "projection")
    b = wave.estimate(sample, "projection", inverse_covariance=np.eye(sample.shape[0]))
    for baseline, weighted in zip(a, b, strict=True):
        np.testing.assert_allclose(weighted, baseline, rtol=1e-6, atol=1e-8)
    cal = cohort(wave, CAL_SEED, CAL_PER_MOTION, True)
    threshold, activity, calibration = {}, {}, []
    for method in METHODS:
        rows = [r for r in cal if r["method"] == method]
        cut = np.quantile([r["null_score"] for r in rows], .95, method="higher")
        off = [r for r in rows if r["jammer_jnr"] == 0.]
        threshold[method] = cut
        activity[method] = np.quantile([r["power_with_subtraction"] if r["score"] > cut
                                       else r["passive_power"] for r in off], .95, method="higher")
        calibration.append(dict(method=method, null_frames=len(rows), inactive_frames=len(off),
                                echo_threshold=cut, activity_threshold=activity[method]))
    tested = cohort(wave, TEST_SEED, TEST_PER_MOTION, False)
    frames = enrich(tested, threshold, activity)
    summary, pairs = paired_summary(frames)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP26a1_whitening_calibration.csv", calibration)
    write_csv(output/"EXP26a1_whitening_frames.csv", frames)
    write_csv(output/"EXP26a1_whitening_summary.csv", summary)
    write_csv(output/"EXP26a1_whitening_paired.csv", pairs)
    write_csv(output/"EXP26a1_whitening_seeds.csv",
              [dict(split=split, seed=seed) for split, cohort_rows in (("calibration", cal), ("test", tested))
               for seed in sorted({r["seed"] for r in cohort_rows})])
    for row in pairs:
        if row["metric"] == "usable_range":
            print(row, flush=True)


def steering_snapshot(template):
    """An analytic same-domain test input for the identity inverse-covariance case."""
    from exp23a import NR, steering
    return steering(8., NR)[:, None, None]*template


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results"/"range_diagnostic")
    args = parser.parse_args()
    run(args.out)
