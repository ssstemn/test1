"""EXP23a: framewise off-grid estimation with a shared OFDM waveform."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

C, FC, TS, M, N, NT, NR = 3e8, 3.5e9, 36e-6, 16, 64, 8, 8
LAM, PT = C / FC, 0.1
NOISE = 10 ** ((-174 + 10 * np.log10(20e6) + 7 - 30) / 10)
F = (np.arange(M) - (M - 1) / 2) * 1.23e6
SLOW = (np.arange(N) - (N - 1) / 2) * TS
UE = np.array([[100., -20.], [100., 20.]])
RANGES = np.arange(50., 111., 5.)
ANGLES = np.arange(-30., 31., 3.)
VELOCITIES = np.arange(-15., 16., 5.)
METHODS = ("projection", "reference", "oracle")
MOTIONS = ("low_radial", "turning", "moving")
REFERENCES = 8
DF = M * (N - 2)


def cn(rng, shape):
    return (rng.standard_normal(shape, dtype=np.float32)
            + 1j * rng.standard_normal(shape, dtype=np.float32)) / np.float32(np.sqrt(2))


def steering(deg, size):
    return np.exp(1j * np.pi * np.sin(np.deg2rad(deg))[..., None] * np.arange(size))


def geometry(pos):
    distance = np.linalg.norm(pos)
    return distance, np.rad2deg(np.arctan2(pos[1], pos[0]))


def position(distance, deg):
    angle = np.deg2rad(deg)
    return distance * np.array([np.cos(angle), np.sin(angle)])


class Waveform:
    def __init__(self, name, power=None, *, precoder=None, passive_only=False):
        rng = np.random.default_rng(20261215)
        if precoder is None:
            user_angles = np.array([geometry(p)[1] for p in UE])
            h = steering(user_angles, NT).conj()
            v = np.linalg.pinv(h)
            v /= np.linalg.norm(v, axis=0)
        else:
            v = np.asarray(precoder)
            if (v.shape != (NT, 2) or not np.all(np.isfinite(v))
                    or not np.allclose(np.linalg.norm(v, axis=0), 1.)):
                raise ValueError("Expected a unit-norm precoder for each user")
        if name == "repeated_training":
            a = rng.standard_normal((N, 3), dtype=np.float32)
            b = rng.standard_normal((N, 3), dtype=np.float32)
            streams = np.linalg.qr(((a + 1j * b) / np.sqrt(2)).astype("complex64"))[0]
            symbols = np.broadcast_to(streams.T[:2] * np.sqrt(N), (M, 2, N))
        elif name == "per_tone_qpsk":
            bits = 2 * rng.integers(0, 2, size=(2, M, 2, N)) - 1
            symbols = (bits[0] + 1j * bits[1]) / np.sqrt(2)
        else:
            raise ValueError(name)
        if power is None:
            self.x = (v @ symbols / np.sqrt(2)).astype("complex64")
            rank = 2
        else:
            power = np.asarray(power)
            if power.shape != (2,) or np.any(power < 0) or not np.isclose(power.sum(), 1):
                raise ValueError("Expected a normalized two-stream power split")
            self.x = (v @ (symbols * np.sqrt(power)[:, None])).astype("complex64")
            rank = np.count_nonzero(power)
        assert abs(np.mean(np.sum(abs(self.x) ** 2, axis=1)) - 1) < .02
        _, sv, vh = np.linalg.svd(self.x, full_matrices=False)
        assert np.all(np.sum(sv > 1e-5, axis=1) == rank)
        self.q = vh[:, :rank].conj().swapaxes(-1, -2)
        self.df = M * (N-rank)
        self.receive = (steering(ANGLES, NR) / np.sqrt(NR)).astype("complex64")
        if passive_only:
            return
        self.transmit_grid = np.einsum("at,mtn->amn", steering(ANGLES, NT).conj(), self.x)
        self.delay_grid = np.exp(-4j * np.pi * RANGES[:, None] * F / C).astype("complex64")
        phase_grid = np.exp(4j * np.pi * VELOCITIES[:, None] * SLOW / LAM)
        raw = (self.transmit_grid[:, None, :, :] * phase_grid[None, :, None, :]).astype("complex64")
        self.grid = {}
        for method in METHODS:
            t = self.transform(raw, method)
            norms = np.einsum("avmn,avmn->av", t.conj(), t).real
            self.grid[method] = t, norms

    def row_component(self, values):
        coords = np.einsum("...mn,mnk->...mk", values, self.q, optimize=True)
        return np.einsum("...mk,mnk->...mn", coords, self.q.conj(), optimize=True)

    def transform(self, values, method):
        if method == "projection":
            return values - self.row_component(values)
        if method == "reference":
            return values + ((1 + 1 / REFERENCES) ** -.5 - 1) * self.row_component(values)
        return values

    def template(self, distance, angle, velocity):
        tx = np.einsum("t,mtn->mn", steering(angle, NT).conj(), self.x)
        delay = np.exp(-4j * np.pi * F * distance / C)
        doppler = np.exp(4j * np.pi * velocity * SLOW / LAM)
        return (tx * delay[:, None] * doppler).astype("complex64")

    def clutter(self):
        distance, angle = geometry(np.array([70., 35.]))
        return (.25 * steering(angle, NR)[:, None, None]
                * self.template(distance, angle, 0.)).astype("complex64")

    def estimate(self, y, method, *, inverse_covariance=None):
        templates, norms = self.grid[method]
        if inverse_covariance is not None:
            y = np.einsum("rs,smn->rmn", inverse_covariance, y, optimize=True)
            weights = np.einsum("ar,rs->as", self.receive.conj(), inverse_covariance)
            norms = norms*np.einsum("ar,ar->a", weights, self.receive).real[:, None]
        beam = np.einsum("ar,rmn->amn", self.receive.conj(), y, optimize=True)
        products = np.einsum("avmn,amn->avm", templates.conj(), beam)
        matched = products @ self.delay_grid.conj().T
        scores = (abs(matched) ** 2 / np.maximum(norms[:, :, None], 1e-7))
        ai, vi, ri = np.unravel_index(np.argmax(scores), scores.shape)
        init = np.array([RANGES[ri], ANGLES[ai], VELOCITIES[vi]])

        def match(par):
            distance, angle, velocity = par
            raw = self.template(distance, angle, velocity)
            t = self.transform(raw, method)
            a = steering(angle, NR).astype("complex64") / np.sqrt(NR)
            basis = a[:, None, None] * t
            norm = np.vdot(basis, basis).real
            if inverse_covariance is not None:
                norm *= np.vdot(a, inverse_covariance @ a).real
            if norm <= 1e-7:
                return 0., 0j
            dot = np.vdot(basis, y)
            return float(abs(dot) ** 2 / norm), dot / norm

        bounds = np.array([[RANGES[0], ANGLES[0], VELOCITIES[0]],
                           [RANGES[-1], ANGLES[-1], VELOCITIES[-1]]])
        steps = np.array([2.5, 1.5, 2.5])
        par = init
        score, coeff = match(par)
        for _ in range(6):
            for axis in range(3):
                previous = par.copy()
                for sign in (-1, 1):
                    candidate = previous.copy()
                    candidate[axis] += sign * steps[axis]
                    if not bounds[0, axis] <= candidate[axis] <= bounds[1, axis]:
                        continue
                    value, trial_coeff = match(candidate)
                    if value > score:
                        par, score, coeff = candidate, value, trial_coeff
            steps *= .5
        return par, score, coeff

    def passive(self, projected, echo=None):
        data = projected if echo is None else projected - self.transform(echo, "projection")
        beams = np.einsum("ar,rmn->amn", self.receive.conj(), data, optimize=True)
        power = np.einsum("amn,amn->a", beams.conj(), beams).real / self.df
        best = int(power.argmax())
        return float((power[best] - 1) / NR), float(ANGLES[best])


def states(seed, motion, frames):
    rng = np.random.default_rng(seed)
    r, angle = rng.uniform(67, 92), rng.uniform(-14, 14)
    pos = position(r, angle)
    vr = rng.uniform(-.8, .8) if motion == "low_radial" else rng.choice([-1, 1]) * rng.uniform(5, 10)
    vt = rng.choice([-1, 1]) * rng.uniform(3, 7)
    vel = vr * position(1, angle) + vt * position(1, angle + 90)
    active = rng.random() < .65
    reference = rng.uniform(2, 9)
    rcs = (.1 if seed % 2 else 1.) * np.exp(.25 * rng.standard_normal())
    for _ in range(frames):
        distance, angle = geometry(pos)
        radial = float(pos @ vel / distance)
        yield pos.copy(), distance, angle, radial, (reference if active else 0.) * (40 / distance) ** 2.5, rcs
        dt = .10
        acc = rng.normal(0, .45, 2)
        if motion == "turning":
            acc += .65 * np.array([-vel[1], vel[0]])
        pos = pos + dt * vel + .5 * dt ** 2 * acc
        vel = vel + dt * acc
        if rng.random() < (.14 if active else .23):
            active = not active
        innovation = rng.normal(0, .4) + (rng.normal(0, 2) if rng.random() < .18 else 0)
        reference = np.clip(5 + .75 * (reference - 5) + innovation, .5, 12.)
        rcs = float(np.clip(rcs * np.exp(rng.normal(0, .12)), .04, 2.5))


def residual_inverse(y, degrees_of_freedom, shrinkage=.15):
    """Shrink the spatial covariance of a projected residual toward its scaled identity."""
    flat = y.reshape(y.shape[0], -1).astype("complex128")
    covariance = flat @ flat.conj().T/degrees_of_freedom
    identity = np.eye(len(covariance))
    loaded = (1-shrinkage)*covariance+shrinkage*covariance.trace().real/len(covariance)*identity
    return np.linalg.solve(loaded, identity)


def track(wave, seed, motion, frames, calibration=False, *, methods=METHODS, clutter_drift=0., null_every=3,
          waveform_for_frame=None):
    if waveform_for_frame is not None and tuple(methods) not in (("projection",), ("passive",)):
        raise ValueError("Varying illumination requires the reference-free projection receiver")
    rng = np.random.default_rng(seed + 70000)
    clutter = wave.clutter()
    # Average eight independent, previously acquired clutter-plus-noise snapshots.
    reference_error = wave.row_component(cn(rng, clutter.shape)) / np.sqrt(REFERENCES)
    for frame, (pos, r, a, v, jbs, rcs) in enumerate(states(seed, motion, frames)):
        if waveform_for_frame is not None:
            wave = waveform_for_frame(frame)
            clutter = wave.clutter()
        ar = steering(a, NR).astype("complex64")
        raw = wave.template(r, a, v)
        amp = np.sqrt(PT * LAM ** 2 * rcs / ((4 * np.pi) ** 3 * r ** 4 * NOISE))
        echo = amp * np.exp(2j * np.pi * rng.random()) * ar[:, None, None] * raw
        noise = cn(rng, clutter.shape)
        jam = ar[:, None, None] * cn(rng, (M, N)) * np.sqrt(jbs)
        base = noise + jam
        phase = clutter_drift * (2 * ((seed // 2) % 2) - 1) * frame / max(1, frames - 1)
        actual_clutter = np.complex64(np.exp(1j * phase)) * clutter
        observed = base + echo + actual_clutter
        projected = wave.transform(observed, "projection")
        p, pa = wave.passive(projected)
        context = dict(motion=motion, seed=seed, frame=frame, x_m=pos[0], y_m=pos[1],
                       range_m=r, angle_deg=a, radial_mps=v, jammer_jnr=jbs, rcs_m2=rcs,
                       passive_power=p, passive_doa=pa)
        yields = []
        for method in methods:
            if method == "passive":
                yields.append(dict(context, method=method, estimated_range_m=np.nan,
                                   estimated_angle_deg=np.nan, score=np.nan, null_score=np.nan))
                continue
            start = perf_counter()
            weighted = method == "whitened_projection"
            domain = "projection" if weighted else method
            if domain == "projection":
                y = projected
            elif method == "reference":
                y = wave.transform(base + echo + (actual_clutter - clutter) - reference_error, method)
            else:
                y = base + echo
            inverse = residual_inverse(y, wave.df) if weighted else None
            par, score, coefficient = wave.estimate(y, domain, inverse_covariance=inverse)
            reconstructed = (coefficient * steering(par[1], NR)[:, None, None]
                             / np.sqrt(NR) * wave.template(*par))
            power, doa = wave.passive(projected, reconstructed)
            processing_ms = 1e3 * (perf_counter() - start)
            null = np.nan
            if calibration or (null_every and frame % null_every == 0):
                null_y = wave.transform(base, domain) if method != "reference" else (
                    wave.transform(base + (actual_clutter - clutter) - reference_error, domain))
                inverse = residual_inverse(null_y, wave.df) if weighted else None
                _, null, _ = wave.estimate(null_y, domain, inverse_covariance=inverse)
            retain = np.linalg.norm(wave.transform(raw, domain)) ** 2 / np.linalg.norm(raw) ** 2
            yields.append(dict(context, method=method,
                               estimated_range_m=par[0], estimated_angle_deg=par[1],
                               estimated_radial_mps=par[2], score=score, null_score=null,
                               power_with_subtraction=power, doa_with_subtraction=doa,
                               retained_energy=retain, processing_ms=processing_ms))
        yield from yields


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    def conditional_mean(values):
        return np.mean(values) if len(values) else np.nan

    report = []
    for wave in sorted({row["waveform"] for row in rows}):
        for motion in MOTIONS:
            for method in METHODS:
                x = [row for row in rows if (row["waveform"], row["motion"], row["method"])
                     == (wave, motion, method)]
                d = np.array([row["echo_detected"] for row in x], bool)
                e = np.array([row["position_error_m"] for row in x])
                v = np.array([row["velocity_error_mps"] for row in x])
                truth = np.array([row["jammer_jnr"] for row in x])
                p = np.array([row["estimated_jnr"] for row in x])
                p0 = np.maximum(0, [row["passive_power"] for row in x])
                theta = np.array([row["estimated_doa_deg"] - row["angle_deg"] for row in x])
                p_error = p - truth
                # Descriptive, conditional on target detection and jammer active.
                both = d & (truth > 0)
                corr = np.corrcoef(e[both], p_error[both])[0, 1] if both.sum() > 2 else np.nan
                null = [row["echo_false_alarm"] for row in x if np.isfinite(row["null_score"])]
                rms = lambda a: np.sqrt(np.mean(a ** 2)) if a.size else np.nan
                report.append(dict(waveform=wave, motion=motion, method=method,
                                   tracks=len({row["seed"] for row in x}), frames=len(x),
                                   abs_radial_median_mps=np.median([abs(row["radial_mps"]) for row in x]),
                                   echo_retention_median=np.median([row["retained_energy"] for row in x]),
                                   echo_detection=np.mean(d), echo_false_alarm=np.mean(null),
                                   echo_null_frames=len(null),
                                   miss_or_bad_lock=np.mean(~d | (e > 10) | (abs(v) > 3)),
                                   position_rmse_detected_m=rms(e[d]), radial_rmse_detected_mps=rms(v[d]),
                                   jnr_rmse=rms(p_error), jnr_bias=np.mean(p_error),
                                   passive_jnr_rmse=rms(p0-truth), doa_rmse_active_deg=rms(theta[truth > 0]),
                                   passive_doa_rmse_active_deg=rms(np.array([
                                       row["passive_doa"] - row["angle_deg"] for row in x])[truth > 0]),
                                   activity_pd=conditional_mean([row["active_detected"] for row in x if row["jammer_jnr"] > 0]),
                                   activity_pfa=conditional_mean([row["active_detected"] for row in x if row["jammer_jnr"] == 0]),
                                   passive_activity_pd=conditional_mean([row["passive_active"] for row in x if row["jammer_jnr"] > 0]),
                                   passive_activity_pfa=conditional_mean([row["passive_active"] for row in x if row["jammer_jnr"] == 0]),
                                   detected_active_pairs=both.sum(), corr_pos_error_signed_jnr_error=corr,
                                   processing_ms_median=np.median([row["processing_ms"] for row in x])))
    return report


def run(out, calibration_tracks, test_tracks, frames):
    if min(calibration_tracks, test_tracks, frames) < 1:
        raise ValueError("Track and frame counts must be positive")
    rows = []
    thresholds = []
    for name in ("repeated_training", "per_tone_qpsk"):
        wave = Waveform(name)
        calibration = [row for i, motion in enumerate(MOTIONS) for j in range(calibration_tracks)
                       for row in track(wave, 230100 + 100*i + j, motion, frames, True)]
        for method in METHODS:
            local = [row for row in calibration if row["method"] == method]
            eth = np.quantile([row["null_score"] for row in local], .95, method="higher")
            no_jam = [row for row in local if row["jammer_jnr"] == 0]
            if not no_jam:
                raise ValueError("Activity calibration requires at least one inactive frame")
            pre = np.quantile([row["passive_power"] for row in no_jam], .95, method="higher")
            pth = np.quantile([row["power_with_subtraction"] if row["score"] > eth
                               else row["passive_power"] for row in no_jam], .95, method="higher")
            thresholds.append(dict(waveform=name, method=method, echo_score=eth,
                                   passive_activity_jnr=pre, fused_activity_jnr=pth,
                                   n_echo_null=len(local), n_activity_null=len(no_jam)))
        method_threshold = {x["method"]: x for x in thresholds if x["waveform"] == name}
        for i, motion in enumerate(MOTIONS):
            for j in range(test_tracks):
                for row in track(wave, 230500 + 100*i + j, motion, frames):
                    threshold = method_threshold[row["method"]]
                    detected = row["score"] > threshold["echo_score"]
                    value = row["power_with_subtraction"] if detected else row["passive_power"]
                    est = position(row["estimated_range_m"], row["estimated_angle_deg"])
                    err = np.linalg.norm(est - [row["x_m"], row["y_m"]])
                    rows.append(dict(waveform=name, **row, echo_detected=detected,
                                     echo_false_alarm=row["null_score"] > threshold["echo_score"],
                                     position_error_m=err,
                                     velocity_error_mps=row["estimated_radial_mps"]-row["radial_mps"],
                                     estimated_jnr=max(0, value),
                                     estimated_doa_deg=row["doa_with_subtraction"] if detected else row["passive_doa"],
                                     active_detected=value > threshold["fused_activity_jnr"],
                                     passive_active=row["passive_power"] > threshold["passive_activity_jnr"]))
        print(name, "complete", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"EXP23a_frames.csv", rows)
    write_csv(out/"EXP23a_thresholds.csv", thresholds)
    write_csv(out/"EXP23a_summary.csv", summarize(rows))
    sweep = []
    for name in ("repeated_training", "per_tone_qpsk"):
        wave = Waveform(name)
        for speed in [0., .1, .25, .5, 1., 2., 5., 10., 15.]:
            raw = wave.template(78., 7., speed)
            sweep.append(dict(waveform=name, radial_mps=speed,
                              projected_energy_fraction=np.linalg.norm(wave.transform(raw, "projection")) ** 2
                              / np.linalg.norm(raw) ** 2, projected_complex_samples=DF, full_complex_samples=M*N))
    write_csv(out/"EXP23a_retention.csv", sweep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--calibration-tracks", type=int, default=6)
    parser.add_argument("--test-tracks", type=int, default=10)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    run(args.out, args.calibration_tracks, args.test_tracks, args.frames)
