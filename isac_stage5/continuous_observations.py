"""Replay the Stage 5 receiver on independent continuous trajectory splits."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from exp23a import MOTIONS, UE, Waveform, track

METHODS = ("projection", "reference")
FIELDS = ("x_m", "y_m", "range_m", "angle_deg", "radial_mps", "jammer_jnr",
          "passive_power", "passive_doa", "estimated_range_m", "estimated_angle_deg",
          "score", "null_score")
IDX = {name: i for i, name in enumerate(FIELDS)}
FRAMES = 16
SEEDS = {"train": 241000, "cal": 242000, "test": 243000, "confirmation": 246000, "startup": 251000}
COUNTS = {"train": 36, "cal": 20, "test": 32}
STRESS_PHASE = .35
STRESS_SHADOW_DB = 3.


def capture(wave, group, count, drift=0):
    seeds = np.array([SEEDS[group]+100*i+j for i in range(len(MOTIONS)) for j in range(count)])
    replay = []
    for i, seed in enumerate(seeds):
        motion = MOTIONS[i // count]
        observations = track(wave, int(seed), motion, FRAMES, methods=METHODS, clutter_drift=drift,
                             null_every=3 if group == "train" else 0)
        records = [tuple(row[name] for name in FIELDS) for row in observations]
        replay.append(np.asarray(records).reshape(FRAMES, len(METHODS), len(FIELDS)))
    return np.array(replay), seeds


def generate(path, smoke=False):
    wave = Waveform("per_tone_qpsk")
    sets = {}
    for name, count in COUNTS.items():
        data, seeds = capture(wave, name, 3 if smoke else count)
        sets[name] = data
        sets[f"{name}_seeds"] = seeds
        if name != "train":
            stress, paired = capture(wave, name, 3 if smoke else count, STRESS_PHASE)
            np.testing.assert_array_equal(seeds, paired)
            np.testing.assert_allclose(data[..., :6], stress[..., :6])
            sets[f"{name}_drift"] = stress
        print(name, data.shape[0], "trajectories", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **sets)


def generate_paired_test(path, group, count):
    wave = Waveform("per_tone_qpsk")
    nominal, seeds = capture(wave, group, count)
    drifted, paired = capture(wave, group, count, STRESS_PHASE)
    np.testing.assert_array_equal(seeds, paired)
    np.testing.assert_allclose(nominal[..., :6], drifted[..., :6])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, test=nominal, test_drift=drifted, test_seeds=seeds)
    print(group, len(seeds), "trajectories", flush=True)


def interference(data, seeds, shadow_db):
    pos = data[:, :, 0, :2]
    distance = data[:, :, 0, IDX["range_m"]]
    jbs = data[:, :, 0, IDX["jammer_jnr"]]
    iue = jbs[..., None] * (distance[..., None] / np.linalg.norm(
        pos[:, :, None, :] - UE, axis=-1))**2.5
    if shadow_db:
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(int(seed)+247000)
            innovation = rng.standard_normal((data.shape[1], 3))
            for frame in range(1, len(innovation)):
                innovation[frame] = .6*innovation[frame-1] + .8*innovation[frame]
            log_ratio_db = shadow_db*(innovation[:, :1]+innovation[:, 1:])/np.sqrt(2)
            iue[i] *= 10**(log_ratio_db/10)
    return iue


def features(data, thresholds):
    """Build measurement-only features through frame t, where t starts at 2."""
    passive = data[:, :, 0]
    power = np.maximum(0, passive[..., IDX["passive_power"]])
    angle = passive[..., IDX["passive_doa"]]
    # Power-weighted smoothing discards arbitrary DOAs from inactive frames.
    denominator = .02 + power[:, 2:] + .65*power[:, 1:-1] + .35*power[:, :-2]
    angle_history = (power[:, 2:]*angle[:, 2:]
                     + .65*power[:, 1:-1]*angle[:, 1:-1]
                     + .35*power[:, :-2]*angle[:, :-2]) / denominator
    coarse = np.stack([np.log1p(power[:, 2:])/.20,
                       np.log1p(.65*power[:, 1:-1]+.35*power[:, :-2])/.35,
                       angle_history/7], axis=-1)
    active = []
    for j in range(len(METHODS)):
        columns = data[:, :, j]
        r = columns[..., IDX["estimated_range_m"]]
        a = columns[..., IDX["estimated_angle_deg"]]
        valid = ((columns[..., IDX["score"]] > thresholds[j]) & (r > 51) & (r < 109)
                 & ((power < .12) | (abs(a-angle) <= 8)))
        agree = (abs(r[:, 2:]-r[:, 1:-1]) <= 5) & (abs(a[:, 2:]-a[:, 1:-1]) <= 5)
        gate = valid[:, 2:] & valid[:, 1:-1] & agree
        active.append((gate, r[:, 2:], a[:, 2:]))
    return coarse, active


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument("--confirm", action="store_true")
    splits.add_argument("--startup", action="store_true")
    args = parser.parse_args()
    results = Path(__file__).parent/"results"
    if args.confirm:
        generate_paired_test(args.out or results/"confirmation_observations.npz", "confirmation", COUNTS["test"])
    elif args.startup:
        generate_paired_test(args.out or results/"startup_observations.npz", "startup", 64)
    else:
        generate(args.out or results/"continuous_observations.npz", args.smoke)
