"""Generate Stage 5 figures and trajectory-clustered EXP23a intervals."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.pdfgen import canvas

BLUE, ORANGE, GREEN, GRAY = map(colors.HexColor, ["#2355A8", "#B74E18", "#267364", "#576275"])


def read(path):
    with path.open(newline="", encoding="utf-8") as fd:
        return list(csv.DictReader(fd))


def paired_intervals(results, frames):
    groups = defaultdict(dict)
    for row in frames:
        k = (row["waveform"], row["motion"], row["seed"], row["frame"])
        groups[k][row["method"]] = row
    rng = np.random.default_rng(231501)
    rows = []
    for waveform in sorted({k[0] for k in groups}):
        for motion in sorted({k[1] for k in groups}):
            tracks = defaultdict(list)
            for (wave, mov, seed, _), methods in groups.items():
                if (wave, mov) != (waveform, motion):
                    continue
                metrics = []
                for mode in ("projection", "reference"):
                    row = methods[mode]
                    detected = row["echo_detected"] == "True"
                    good = detected and float(row["position_error_m"]) <= 10 and abs(float(row["velocity_error_mps"])) <= 3
                    metrics.append(np.array([detected, good], dtype=float))
                tracks[seed].append(metrics[1] - metrics[0])
            values = np.array([np.mean(track, axis=0) for track in tracks.values()])
            draws = rng.integers(0, len(values), (10000, len(values)))
            lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
            for i, metric in enumerate(("echo_detection", "valid_estimate")):
                rows.append([waveform, motion, metric, len(values), values[:, i].mean(), lo[i], hi[i]])
    with (results/"EXP23a_paired.csv").open("w", newline="", encoding="utf-8") as fd:
        out = csv.writer(fd)
        out.writerow(["waveform", "motion", "metric", "paired_tracks", "reference_minus_projection",
                      "bootstrap_low", "bootstrap_high"])
        out.writerows(rows)


def axes(pdf, x, y, width, height, x_ticks, y_ticks, x_label, y_label, y_tick_labels=None):
    x0, x1 = x_ticks[0], x_ticks[-1]
    y0, y1 = y_ticks[0], y_ticks[-1]
    to_x = lambda u: x + (u-x0)*width/(x1-x0)
    to_y = lambda v: y + (v-y0)*height/(y1-y0)
    pdf.setFont("Helvetica", 9)
    pdf.setLineWidth(.4)
    for v, label in zip(y_ticks, y_tick_labels or y_ticks):
        ycoord = to_y(v)
        pdf.setStrokeColor(colors.HexColor("#DBE1EA"))
        pdf.line(x, ycoord, x+width, ycoord)
        pdf.setFillColor(GRAY)
        pdf.drawRightString(x-7, ycoord-3, str(label))
    for u in x_ticks:
        pdf.drawCentredString(to_x(u), y-14, str(u))
    pdf.setStrokeColor(GRAY)
    pdf.line(x, y, x+width, y)
    pdf.line(x, y, x, y+height)
    pdf.setFont("Helvetica", 10)
    pdf.drawCentredString(x+width/2, y-30, x_label)
    pdf.saveState()
    pdf.translate(x-43, y+height/2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, y_label)
    pdf.restoreState()
    return to_x, to_y


def series(pdf, axis, points, colour, connect=True, bars=None):
    coords = [(axis[0](x), axis[1](y)) for x,y in points]
    pdf.setStrokeColor(colour)
    pdf.setFillColor(colour)
    pdf.setLineWidth(1.65)
    if connect:
        for a,b in zip(coords, coords[1:]):
            pdf.line(*a, *b)
    for i, (x,y) in enumerate(coords):
        if bars is not None:
            lo, hi = bars[i]
            ly, hy = axis[1](lo), axis[1](hi)
            pdf.line(x, ly, x, hy)
            pdf.line(x-3, ly, x+3, ly)
            pdf.line(x-3, hy, x+3, hy)
        pdf.circle(x, y, 2.5, fill=1, stroke=0)


def label(pdf, x, y, value, size=10, bold=False, colour=GRAY):
    pdf.setFillColor(colour)
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawString(x, y, value)


def make(results):
    frames = read(results/"EXP23a_frames.csv")
    paired_intervals(results, frames)
    pdf = canvas.Canvas(str(results/"stage5_waveform_and_service.pdf"), pagesize=(720, 510))
    pdf.setTitle("ISAC Stage 5 | Waveform and service checks")
    label(pdf, 45, 472, "EXP23a   Echo retention and off-grid estimates", 20, True, BLUE)
    label(pdf, 45, 449, "Channel-normalized synthetic OFDM observations · zero dedicated sensing power")
    label(pdf, 55, 414, "Static projection erases low-Doppler echoes", 12, True)
    label(pdf, 387, 414, "Low radial-speed example · seed 230500", 12, True)
    a = axes(pdf, 97, 138, 241, 250, [0, 5, 10, 15], [-4,-3,-2,-1,0],
             "Absolute radial speed (m/s)", "Retained echo energy (%)", ["0.01", "0.1", "1", "10", "100"])
    retention = read(results/"EXP23a_retention.csv")
    for wave, legend, colour, y in [("repeated_training", "Repeated training", BLUE, 77),
                                    ("per_tone_qpsk", "Per-tone QPSK", ORANGE, 59)]:
        points = [(float(r["radial_mps"]), np.log10(float(r["projected_energy_fraction"])))
                  for r in retention if r["waveform"] == wave and float(r["radial_mps"]) >= .25]
        series(pdf, a, points, colour)
        label(pdf, 98, y, legend, colour=colour)
    label(pdf, 98, 38, "At 0 m/s the template lies in the removed subspace.", 8)
    sample = [r for r in frames if r["waveform"] == "per_tone_qpsk" and int(r["seed"]) == 230500]
    def xy(row):
        r = float(row["estimated_range_m"])
        t = np.deg2rad(float(row["estimated_angle_deg"]))
        return r*np.cos(t), r*np.sin(t)
    truth = [(float(r["x_m"]), float(r["y_m"])) for r in sample if r["method"] == "reference"]
    fit = [xy(r) for r in sample if r["method"] == "reference" and r["echo_detected"] == "True"]
    points = np.array(truth + fit)
    ticks = [np.linspace(np.floor(points[:, i].min()-1),
                         np.ceil(points[:, i].max()+1), 5).round(2).tolist() for i in range(2)]
    b = axes(pdf, 438, 138, 233, 250, *ticks, "Horizontal position x (m)", "Horizontal position y (m)")
    series(pdf, b, truth, BLUE)
    series(pdf, b, fit, GREEN, connect=False)
    label(pdf, 435, 77, "True trajectory", colour=BLUE)
    label(pdf, 435, 59, "Detected with a prior clutter reference", colour=GREEN)
    rejected = sum(r["echo_detected"] == "False" for r in sample if r["method"] == "projection")
    label(pdf, 435, 38, f"Projection missed {rejected} of 12 frames for this seed.", 8)
    pdf.showPage()
    label(pdf, 45, 472, "EXP25a   Reliability budget and effective throughput", 20, True, BLUE)
    label(pdf, 45, 449, "RCS 1 m² · geometry memory 1.0 · power memory 0.8 · demand 0.5 bit/s/Hz per user")
    plot = axes(pdf, 110, 130, 485, 263, [10,20,30,40], [3,4,5,6,7],
                "Maximum model service failure per user (%)", "Held-out goodput (bit/s/Hz)")
    target = [r for r in read(results/"EXP25a_risk_goodput.csv") if
              all(float(r[k]) == v for k,v in [("rcs_m2",1.), ("geometry_rho",1.), ("power_rho", .8),
                                               ("demand_bps_hz",.5)])]
    for method, colour, x, display in [("passive", BLUE, 100, "Passive decision ablation"),
                                      ("fusion", GREEN, 270, "Shared active + passive"),
                                      ("current_oracle", ORANGE, 445, "Current-state oracle")]:
        points = [(round(100*float(r["risk_budget"])), float(r["test_goodput"])) for r in target
                  if r["method"] == method and r["feasible"] == "True"]
        series(pdf, plot, points, colour)
        label(pdf, x, 69, display, colour=colour)
    label(pdf, 110, 42, "Oracle knows the current finite state. All curves integrate over the same future transition.", 9)
    label(pdf, 110, 27, "Budget is a model constraint. Empirical user risks and paired intervals are in the CSV files.", 9)
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    make(parser.parse_args().results)
