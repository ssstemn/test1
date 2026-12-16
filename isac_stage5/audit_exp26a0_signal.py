"""EXP26a-0: verify the frozen waveform replay and its projection noise scale."""

import argparse
import csv
from pathlib import Path

from exp23a import LAM, M, N, NOISE, NR, PT, Waveform, cn, steering, write_csv
import numpy as np


SEED = 465100
SNAPSHOTS = 48
ANGLE = 9.
DISTANCE = 78.


def compare(archived, replayed):
    metrics = {"EXP23a_summary.csv": ("waveform", "motion", "method"),
               "EXP23a_thresholds.csv": ("waveform", "method"),
               "EXP23a_retention.csv": ("waveform", "radial_mps")}
    comparisons = []
    for name, key in metrics.items():
        def load(root):
            with (root/name).open(newline="", encoding="utf-8") as stream:
                return {tuple(r[k] for k in key): r for r in csv.DictReader(stream)}

        old, new = load(archived), load(replayed)
        if old.keys() != new.keys():
            raise RuntimeError(f"Different settings in {name}")
        for field in old[next(iter(old))]:
            if field in ("processing_ms_median", *key):
                continue
            a, b = ([float(data[k][field]) for k in old] for data in (old, new))
            np.testing.assert_allclose(b, a, rtol=5e-5, atol=2e-6, equal_nan=True,
                                       err_msg=f"{name}: {field}")
            finite = np.isfinite(a) & np.isfinite(b)
            maximum = np.max(abs(np.asarray(a)[finite]-np.asarray(b)[finite]), initial=0.)
            comparisons.append(dict(table=name, metric=field, rows=len(a), max_abs_change=maximum))
    return comparisons


def isolated_components():
    rng = np.random.default_rng(SEED)
    a = steering(ANGLE, NR)
    a_unit = a/np.sqrt(NR)
    output = []
    for mode, powers in (("single_stream", [1., 0.]), ("two_streams", [.5, .5])):
        wave = Waveform("per_tone_qpsk", powers, passive_only=True)
        q = wave.q
        rank = q.shape[-1]
        expected = M*(N-rank)
        if wave.df != expected:
            raise RuntimeError("Projection degrees of freedom do not match waveform rank")
        np.testing.assert_allclose(q.conj().swapaxes(-1, -2) @ q,
                                   np.broadcast_to(np.eye(rank), (M, rank, rank)), atol=2e-6)
        projector = np.eye(N)-q @ q.conj().swapaxes(-1, -2)
        clutter = wave.clutter()
        kept_clutter = np.linalg.norm(wave.transform(clutter, "projection"))**2/np.linalg.norm(clutter)**2
        np.testing.assert_allclose(wave.transform(clutter, "projection"), np.einsum("rmn,mnk->rmk", clutter, projector), atol=2e-6)
        if kept_clutter > 1e-10:
            raise RuntimeError("Static clutter is not removed in the matched waveform domain")

        zero = wave.template(DISTANCE, ANGLE, 0.)
        nonzero = wave.template(DISTANCE, ANGLE, 3.)
        retention = [np.linalg.norm(wave.transform(x, "projection"))**2/np.linalg.norm(x)**2
                     for x in (zero, nonzero)]
        if retention[0] > 1e-10:
            raise RuntimeError("Static same-direction echo leaked into the nullspace")
        amp = np.sqrt(PT*LAM**2/((4*np.pi)**3*DISTANCE**4*NOISE))
        raw_echo = amp*a[:, None, None]*nonzero
        np.testing.assert_allclose(wave.transform(raw_echo, "projection"), np.einsum("rmn,mnk->rmk", raw_echo, projector), atol=2e-6)
        for condition, rcs, jnr in (("both_off", 0., 0.), ("echo_off_jammer_on", 0., 2.),
                                    ("echo_on_jammer_off", 1., 0.)):
            covariance = np.zeros((NR, NR), dtype=complex)
            detected, known = [], []
            true_covariance = np.eye(NR)+jnr*np.outer(a, a.conj())
            for _ in range(SNAPSHOTS):
                noise = cn(rng, clutter.shape)
                random_jammer = np.sqrt(jnr)*a[:, None, None]*cn(rng, (M, N))
                observed = wave.transform(noise+random_jammer+clutter+np.sqrt(rcs)*raw_echo,
                                          "projection")
                flat = observed.reshape(NR, -1)
                covariance += flat @ flat.conj().T/(wave.df*SNAPSHOTS)
                blind, _ = wave.passive(observed)
                detected.append(blind)
                known_direction = a_unit.conj() @ flat
                known.append((np.vdot(known_direction, known_direction).real/wave.df-1)/NR)
            cov_error = np.linalg.norm(covariance-true_covariance)/np.linalg.norm(true_covariance)
            output.append(dict(streams=mode, condition=condition, snapshots=SNAPSHOTS, df=wave.df,
                               static_clutter_retention=kept_clutter, static_echo_retention=retention[0],
                               echo_3mps_retention=retention[1], jnr=jnr, blind_jnr=np.mean(detected),
                               known_doa_jnr=np.mean(known), noise_plus_interference_cov_error=cov_error,
                               mean_diagonal=float(np.trace(covariance).real/NR)))
            if rcs == 0. and cov_error > .035:
                raise RuntimeError("Projected no-echo covariance does not match the simulation noise scale")
    return output


if __name__ == "__main__":
    home = Path(__file__).parent/"results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--archived", type=Path, default=home)
    parser.add_argument("--out", type=Path, default=home/"range_diagnostic")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reconstructed = compare(args.archived, args.replay)
    sanity = isolated_components()
    write_csv(args.out/"EXP26a0_baseline_replay.csv", reconstructed)
    write_csv(args.out/"EXP26a0_signal_checks.csv", sanity)
    print(f"Compared {len(reconstructed)} archived metrics and ran {len(sanity)} signal checks.")
