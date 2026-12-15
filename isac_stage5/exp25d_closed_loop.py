"""EXP25d: replay the receiver with the actual per-frame transmit power."""
import argparse
from functools import lru_cache
from pathlib import Path

from exp25c_startup import BUDGET, PERIODS, StartupHandoff, evaluate_action, risk_interval
import numpy as np
from continuous_observations import FIELDS, FRAMES, STRESS_PHASE, STRESS_SHADOW_DB, features, interference
from exp23a import MOTIONS, Waveform, track, write_csv
from exp24_25b import P1, confidence, fit_policy, policy_outputs, select_next

SEED = 252000
SPLIT_COUNT = 48
METHODS = ("balanced_illumination", "closed_loop_gated", "closed_loop_passive")


@lru_cache(maxsize=len(P1))
def projection_waveform(index):
    if P1[index] == .5:
        return Waveform("per_tone_qpsk")
    return Waveform("per_tone_qpsk", [P1[index], 1-P1[index]])


def replay(scheme, passive_policy, seed, motion, variant):
    history = []
    need = ("passive_power", "passive_doa", "estimated_range_m", "estimated_angle_deg", "score")
    cols = [FIELDS.index(name) for name in need]
    powers, rates, gates, measurements = [], [], [], []
    rng = np.random.default_rng(seed+252999)

    def waveform_for_frame(frame):
        prior = np.asarray(history)
        if len(prior) != frame:
            raise RuntimeError("Current observations must arrive after the action")
        if frame >= 3 and variant == "closed_loop_passive":
            power, rate = select_next(scheme.steady, prior[-3:], passive_policy, rng, method="passive")
        else:
            power, rate = scheme.select(prior, rng, use_short_history=True)
        powers.append(power)
        rates.append(rate)
        if frame >= 3 and variant != "closed_loop_passive":
            _, active = features(prior[None, -3:], scheme.steady.thresholds)
            gates.append(bool(active[0][0][0, 0]))
        else:
            gates.append(False)
        index = 10 if variant == "balanced_illumination" else int(np.argmin(abs(P1-power[0])))
        return projection_waveform(index)

    for row in track(projection_waveform(10), seed, motion, FRAMES, methods=("projection",),
                     clutter_drift=STRESS_PHASE, null_every=0, waveform_for_frame=waveform_for_frame):
        observed = np.zeros((2, len(FIELDS)))
        observed[:, cols] = [row[name] for name in need]
        history.append(observed)
        measurements.append([[row[name] for name in FIELDS]]*2)
    return np.array(measurements), np.array(powers), np.array(rates), np.array(gates)


def run(input_path, output):
    with np.load(input_path, allow_pickle=False) as source:
        train, cal = source["train"], source["cal_drift"]
        train_target = interference(train, source["train_seeds"], STRESS_SHADOW_DB)
        cal_target = interference(cal, source["cal_seeds"], STRESS_SHADOW_DB)
    scheme = StartupHandoff(train, train_target, cal, cal_target, steady_method="gated_projection")
    cal_prediction, _ = scheme.steady.predict(cal[:, :-1], "passive")
    passive = fit_policy(policy_outputs(cal_prediction, cal_target[:, 3:]), BUDGET, cluster_margin=True)
    assert max(scheme.steady_policy.slack, passive.slack) <= .025
    traces = {method: [] for method in METHODS}
    seeds = []
    for i, motion in enumerate(MOTIONS):
        for j in range(SPLIT_COUNT):
            seed = SEED+100*i+j
            seeds.append(seed)
            for method in METHODS:
                traces[method].append(replay(scheme, passive, seed, motion, method))
        print(motion, "complete", flush=True)
    for method, entries in traces.items():
        traces[method] = tuple(np.stack(group) for group in zip(*entries))
    truth = traces[METHODS[0]][0]
    for m in METHODS[1:]:
        np.testing.assert_array_equal(traces[m][0][..., :6], truth[..., :6])
    assert all(np.allclose(traces[m][1].sum(axis=-1), 1) for m in METHODS)

    rng = np.random.default_rng(252001)
    draws = rng.integers(0, len(seeds), (4000, len(seeds)))
    rows, pairs = [], []
    for case, shadow in (("drift_no_shadow", 0.), ("stress_3db", STRESS_SHADOW_DB), ("stress_6db", 6.)):
        target = interference(truth, seeds, shadow)
        outputs = {m: evaluate_action(target, traces[m][1], traces[m][2]) for m in METHODS}
        for period, interval in PERIODS.items():
            by_track = {}
            for method, frames in outputs.items():
                by_track[method] = frames[:, interval].mean(axis=1)
                point, low, high = risk_interval(by_track[method], draws)
                power = traces[method][1][:, interval, 0]
                rows.append(dict(case=case, period=period, method=method,
                                 tracks=len(seeds), frames=len(seeds)*power.shape[1], goodput=point[0],
                                 goodput_lower=low[0], goodput_upper=high[0],
                                 risk1=point[1], risk2=point[2], joint_failure=point[3],
                                 risk1_upper=high[1], risk2_upper=high[2],
                                 risk_interval_pass=bool(max(high[1:3]) <= BUDGET),
                                 active_gate_rate=traces[method][3][:, interval].mean(),
                                 decisions_with_unequal_power=np.mean(np.abs(power-.5) > 1e-7)))
            for baseline in ("balanced_illumination", "closed_loop_passive"):
                point, low, high = confidence(by_track["closed_loop_gated"]-by_track[baseline], draws)
                pairs.append(dict(case=case, period=period, baseline=baseline, goodput_delta=point[0],
                                  goodput_delta_lower=low[0], goodput_delta_upper=high[0],
                                  risk1_delta=point[1], risk2_delta=point[2]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"EXP25d_closed_loop.csv", rows)
    write_csv(output/"EXP25d_paired.csv", pairs)


if __name__ == "__main__":
    results = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results/"continuous_observations.npz")
    parser.add_argument("--out", type=Path, default=results/"startup")
    args = parser.parse_args()
    run(args.input, args.out)
