"""Charts for the real-footage benchmarks (aggregate numbers only; no frames, no people).

    python benchmarks/plots.py --wildtrack results/wildtrack/wildtrack_results.json \
                               --rtsp results/rtsp/rtsp_results.json --out docs/benchmark_figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (validated default palette from the dataviz guidance; colour follows the preset).
COL = {"lightweight": "#2a78d6", "balanced": "#d0621f", "crowded": "#16967a", "balanced+tiles": "#8a5cc2"}
INK, MUTED, GRID = "#1f2328", "#5b636e", "#e3e6ea"


def style(ax, title, xlabel=None, ylabel=None, note=None):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    if note:
        ax.figure.text(0.01, 0.01, note, fontsize=7, color=MUTED)


def save(fig, out, name):
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    print("wrote", out / name)


SRC_WT = "Real footage: WILDTRACK (7 cameras, outdoor, adults), real models, CPU."


def wildtrack(R, out):
    P = R["presets"]
    # 1. ground-plane recall / precision / F1 vs number of cameras
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, key in zip(axes, ("recall", "precision", "f1")):
        for name, r in P.items():
            ks = sorted(int(k) for k in r["ground_plane_by_cameras"])
            m = [r["ground_plane_by_cameras"][str(k)][key]["mean"] for k in ks]
            lo = [r["ground_plane_by_cameras"][str(k)][key]["min"] for k in ks]
            hi = [r["ground_plane_by_cameras"][str(k)][key]["max"] for k in ks]
            c = COL.get(name, INK)
            ax.plot(ks, m, marker="o", ms=4, lw=2, color=c, label=name)
            ax.fill_between(ks, lo, hi, color=c, alpha=0.12, lw=0)
        style(ax, key.capitalize() + " vs cameras fused", "cameras fused", None)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("floor-position match within 0.5 m", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, SRC_WT + " Line = mean over all camera combinations; band = best to worst combination.",
             fontsize=7, color=MUTED)
    save(fig, out, "wt_detection_vs_cameras.png")

    # 2. count MAE vs cameras
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, r in P.items():
        ks = sorted(int(k) for k in r["ground_plane_by_cameras"])
        ax.plot(ks, [r["ground_plane_by_cameras"][str(k)]["count_mae"]["mean"] for k in ks], marker="o", ms=4, lw=2,
                color=COL.get(name, INK), label=name)
    style(ax, "Head-count error vs cameras fused", "cameras fused", "mean absolute error (people per frame)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, SRC_WT, fontsize=7, color=MUTED)
    save(fig, out, "wt_count_mae_vs_cameras.png")

    # 3. single-view recall by distance
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    names = list(P)
    bands = list(next(iter(P.values()))["single_view"]["recall_by_distance_iou0.3"])
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        v = [P[name]["single_view"]["recall_by_distance_iou0.3"][b] or 0 for b in bands]
        ax.bar(np.arange(len(bands)) + i * w, v, w * 0.92, color=COL.get(name, INK), label=name)
    ax.set_xticks(np.arange(len(bands)) + w * (len(names) - 1) / 2, bands)
    ax.set_ylim(0, 1)
    style(ax, "One camera: share of people found, by distance from the camera", None, "recall (box IoU >= 0.3)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, SRC_WT + " Distance stands in for front vs back rows.", fontsize=7, color=MUTED)
    save(fig, out, "wt_recall_by_distance.png")

    # 4. occlusion recovery per camera (first preset that has it, all presets as groups)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    cams = list(next(iter(P.values()))["occlusion_recovery"])
    for i, name in enumerate(names):
        v = [P[name]["occlusion_recovery"][c]["recovery_rate"] or 0 for c in cams]
        ax.bar(np.arange(len(cams)) + i * w, v, w * 0.92, color=COL.get(name, INK), label=name)
    ax.set_xticks(np.arange(len(cams)) + w * (len(names) - 1) / 2, cams)
    ax.set_ylim(0, 1)
    style(ax, "People one camera missed that fusing all 7 cameras found", "camera that missed them", "recovery rate")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, SRC_WT, fontsize=7, color=MUTED)
    save(fig, out, "wt_occlusion_recovery.png")

    # 5. calibration error
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in names:
        ce = P[name]["calibration_error_px"]
        s = sorted(float(k) for k in ce)
        key = lambda x: str(int(x)) if str(int(x)) in ce else str(x)
        axes[0].plot(s, [ce[key(x)]["f1"] for x in s], marker="o", ms=4, lw=2, color=COL.get(name, INK), label=name)
        axes[1].plot(s, [ce[key(x)]["duplicates_per_100_gt"] for x in s], marker="o", ms=4, lw=2, color=COL.get(name, INK))
    style(axes[0], "Fused F1 vs calibration error", "pixel error of the 8 calibration points (SD)", "F1 (0.5 m)")
    style(axes[1], "Double counting vs calibration error", "pixel error of the 8 calibration points (SD)", "duplicates per 100 people")
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, SRC_WT + " Calibration noise is SIMULATED on top of real detections.", fontsize=7, color=MUTED)
    save(fig, out, "wt_calibration_error.png")

    # 6. latency per preset + latency vs people
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, name in enumerate(names):
        L = P[name]["latency_ms"]
        axes[0].bar(i, L["mean"], 0.6, color=COL.get(name, INK))
        axes[0].plot([i, i], [L["median"], L["p95"]], color=INK, lw=1)
        axes[0].text(i, L["p95"], f" p95 {L['p95']:.0f}", fontsize=7, color=MUTED, va="bottom", ha="center")
        lv = P[name]["latency_vs_people"]
        axes[1].plot([x[0] for x in lv], [x[1] for x in lv], marker="o", ms=3, lw=1.5, color=COL.get(name, INK), label=name)
    axes[0].set_xticks(range(len(names)), names)
    style(axes[0], "Inference time per 1920x1080 image", None, "ms (bar = mean, line = median to p95)")
    style(axes[1], "Inference time vs people in the image", "people detected", "mean ms")
    axes[1].legend(frameon=False, fontsize=8)
    hw = R.get("hardware", {})
    fig.text(0.01, 0.01, f"{SRC_WT} {hw.get('cpu_model', '?')}, {hw.get('logical_cpus', '?')} logical CPUs, no GPU.",
             fontsize=7, color=MUTED)
    save(fig, out, "wt_latency.png")

    # 7. coverage map + spatial recall maps (first preset)
    cm = np.array(R["coverage_map"]["counts"])
    first = names[0] if "balanced" not in names else "balanced"
    sp = P[first]["spatial"]
    gt, fs, ff = (np.array(sp[k]) for k in ("gt", "found_best_single", "found_fused"))
    with np.errstate(invalid="ignore", divide="ignore"):
        rs, rf = np.where(gt > 0, fs / gt, np.nan), np.where(gt > 0, ff / gt, np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(10, 5))
    ext = (-3, 9, 27, -9)
    im0 = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=7, extent=ext, aspect="auto")
    for (x, y) in R["coverage_map"]["camera_positions"]:
        axes[0].plot(x, y, marker="^", color=INK, ms=6)
    axes[0].set_xlim(-3, 9); axes[0].set_ylim(27, -9)
    fig.colorbar(im0, ax=axes[0], fraction=0.05, label="cameras that see the spot")
    axes[0].set_title("Camera coverage of the floor", fontsize=10, loc="left")
    for ax, img, t in ((axes[1], rs, f"Found by best single camera ({sp['best_single']})"), (axes[2], rf, "Found by 7-camera fusion")):
        im = ax.imshow(img, cmap="Greens", vmin=0, vmax=1, extent=ext, aspect="auto")
        ax.set_title(t, fontsize=10, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.05, label="share of people found")
    for ax in axes:
        ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8); ax.tick_params(labelsize=7)
    fig.text(0.01, 0.01, SRC_WT + f" Preset: {first}. White = no annotated person there. Triangles = cameras "
             "(those off the map are outside the annotated area).", fontsize=7, color=MUTED)
    save(fig, out, "wt_coverage_maps.png")

    # 8. count confusion (fused, all cameras)
    pairs = np.array(P[first]["fused_count_pairs"])
    lo, hi = int(pairs.min()), int(pairs.max())
    M = np.zeros((hi - lo + 1, hi - lo + 1))
    for g, p in pairs:
        M[p - lo, g - lo] += 1
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(M, cmap="Blues", origin="lower", extent=(lo - 0.5, hi + 0.5, lo - 0.5, hi + 0.5))
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("true people in the area (ground truth)", fontsize=9)
    ax.set_ylabel("people counted by 7-camera fusion", fontsize=9)
    ax.set_title("Head-count confusion, per frame", fontsize=10, loc="left")
    fig.text(0.01, 0.01, SRC_WT + f" Preset: {first}. Diagonal = exact count.", fontsize=7, color=MUTED)
    save(fig, out, "wt_count_confusion.png")


def rtsp(R, out):
    runs = R["runs"]
    src = "Real footage replayed as live RTSP (FFmpeg + MediaMTX), real models, CPU. " + R.get("footage", "")
    # FPS / lag vs cameras per preset
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in sorted({r["preset"] for r in runs if r["kind"] == "scaling"}):
        rr = sorted([r for r in runs if r["kind"] == "scaling" and r["preset"] == name], key=lambda r: r["cameras"])
        axes[0].plot([r["cameras"] for r in rr], [r["analysed_fps_per_camera"] for r in rr], marker="o", ms=4, lw=2,
                     color=COL.get(name, INK), label=name)
        axes[1].plot([r["cameras"] for r in rr], [r["lag_end_s"] for r in rr], marker="o", ms=4, lw=2, color=COL.get(name, INK))
    axes[0].axhline(R.get("target_fps", 2), color=MUTED, ls="--", lw=0.8)
    style(axes[0], "Frames analysed per second, per camera", "camera streams", "fps (dashed = app target)")
    style(axes[1], "How far behind live the app falls", "camera streams", "lag at end of run (s)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, src, fontsize=7, color=MUTED)
    save(fig, out, "rtsp_scaling.png")


def epfl(R, out):
    C = {k: v["count_only"] for k, v in R["presets"].items() if "count_only" in v}
    if C:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for name, c in C.items():
            ks = sorted(int(k) for k in c["by_cameras"])
            axes[0].plot(ks, [c["by_cameras"][str(k)]["count_mae_mean"] for k in ks], marker="o", ms=4, lw=2,
                         color=COL.get(name, INK), label=name)
            g = c["gate_sensitivity_all_cameras"]
            ss = sorted(float(x) for x in g)
            key = lambda x: next(k for k in g if float(k) == x)
            axes[1].plot(ss, [g[key(x)]["count_mae"] for x in ss], marker="o", ms=4, lw=2, color=COL.get(name, INK), label=name)
            axes[1].axhline(g[key(ss[0])]["best_single_camera_mae"], color=COL.get(name, INK), lw=0.8, ls="--")
        axes[1].set_xscale("log", base=2)
        style(axes[0], "Head-count error vs cameras fused", "cameras fused", "MAE (people per frame)")
        style(axes[1], "4-camera fused count vs fusion gate", "assumed foot-point error (px, log scale)", "MAE (dashed = best single camera)")
        axes[0].set_xticks([1, 2, 3, 4]); axes[0].legend(frameon=False, fontsize=8)
        fig.text(0.01, 0.01, "Real footage: EPFL Laboratory (indoor, 4 cameras, 360x288, adults), real models, CPU. "
                 "Gate sweep = sensitivity analysis on the same data, not a tuned result.", fontsize=7, color=MUTED)
        save(fig, out, "epfl_count_and_gate.png")
    P = {k: v for k, v in R["presets"].items() if "ground_plane_by_cameras" in v}
    if not P:
        return
    src = ("Real footage: EPFL Laboratory (indoor, 4 cameras, 6 adults, 360x288), real models, CPU. "
           f"GT convention residual {R['gt_convention']['median_residual_m']} m.")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, key in zip(axes, ("recall", "precision", "f1")):
        for name, r in P.items():
            ks = sorted(int(k) for k in r["ground_plane_by_cameras"])
            c = COL.get(name, INK)
            ax.plot(ks, [r["ground_plane_by_cameras"][str(k)][key]["mean"] for k in ks], marker="o", ms=4, lw=2, color=c, label=name)
            ax.fill_between(ks, [r["ground_plane_by_cameras"][str(k)][key]["min"] for k in ks],
                            [r["ground_plane_by_cameras"][str(k)][key]["max"] for k in ks], color=c, alpha=0.12, lw=0)
        style(ax, key.capitalize() + " vs cameras fused", "cameras fused")
        ax.set_ylim(0, 1); ax.set_xticks([1, 2, 3, 4])
    axes[0].set_ylabel("floor-position match within 0.5 m", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, src, fontsize=7, color=MUTED)
    save(fig, out, "epfl_detection_vs_cameras.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wildtrack"); ap.add_argument("--rtsp"); ap.add_argument("--epfl"); ap.add_argument("--out", default="docs/benchmark_figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.wildtrack and Path(a.wildtrack).exists():
        wildtrack(json.loads(Path(a.wildtrack).read_text()), out)
    if a.epfl and Path(a.epfl).exists():
        epfl(json.loads(Path(a.epfl).read_text()), out)
    if a.rtsp and Path(a.rtsp).exists():
        rtsp(json.loads(Path(a.rtsp).read_text()), out)


if __name__ == "__main__":
    main()
