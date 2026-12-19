"""Plots and metrics from a run's CSV log.

    python -m tools.plot_run                       # newest log
    python -m tools.plot_run logs/run_X.csv --step # also step-response numbers (static target, head starts off-centre)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tracker.utils.config import ROOT

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#dc3c3d"
WITHIN_PX = 20
SETTLED_DEG = 1.0
LOST_STATES = ("LOST", "REACQUIRE")
NUMERIC = ("t", "e_px_x", "e_px_y", "e_deg_pan", "e_deg_tilt", "pan_cmd", "tilt_cmd", "pan_actual", "tilt_actual",
           "fps_capture", "fps_detect", "fps_control", "latency_ms", "conf")


def load(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise SystemExit(f"{path} has no data")
    out = {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in NUMERIC}
    out["state"] = np.array([r["state"] for r in rows])
    out["t"] -= out["t"][0]
    return out


def metrics(d: dict[str, np.ndarray]) -> dict[str, float]:
    """Error numbers cover LOCKED ticks only; `within` counts every tick after the first lock."""
    t, state = d["t"], d["state"]
    locked = state == "LOCKED"
    out = {f"{k} {name}": f(d[f"fps_{k}"][len(t) // 10:]) for k in ("capture", "detect", "control")
           for name, f in (("FPS mean", np.nanmean), ("FPS median", np.nanmedian))}
    if not locked.any():
        return out
    first = int(np.argmax(locked))
    ex, ey, ep, et = (d[k][locked] for k in ("e_px_x", "e_px_y", "e_deg_pan", "e_deg_tilt"))
    after = slice(first, None)
    inside = (abs(d["e_px_x"][after]) <= WITHIN_PX) & (abs(d["e_px_y"][after]) <= WITHIN_PX)
    out |= {
        "latency mean (ms)": np.nanmean(d["latency_ms"]), "latency p95 (ms)": np.nanpercentile(d["latency_ms"], 95),
        "mean error (px)": np.nanmean(np.hypot(ex, ey)), "RMS error (px)": np.sqrt(np.nanmean(ex ** 2 + ey ** 2)),
        "mean error (deg)": np.nanmean(np.hypot(ep, et)), "RMS error (deg)": np.sqrt(np.nanmean(ep ** 2 + et ** 2)),
        f"within {WITHIN_PX} px after first lock (%)": 100 * inside.mean(),
        "target lost after first lock (%)": 100 * np.isin(state[after], (*LOST_STATES, "SEARCH", "ACQUIRING")).mean()}
    searching = np.flatnonzero(np.isin(state[:first], ("SEARCH", "ACQUIRING")))
    if searching.size:
        out["time to lock (s)"] = t[first] - t[searching[0]]
    change = np.flatnonzero(state[1:] != state[:-1]) + 1
    gaps, lost_at = [], None
    for i in change:
        if state[i] == "LOST" and lost_at is None:
            lost_at = t[i]
        elif state[i] == "LOCKED" and lost_at is not None:
            gaps.append(t[i] - lost_at)
            lost_at = None
        elif state[i] in ("IDLE", "SAFE", "HOMING"):
            lost_at = None
    out["losses"] = float(np.sum(state[change] == "LOST"))
    if gaps:
        out["mean time to re-acquire (s)"] = float(np.mean(gaps))
    return out


def step_metrics(d: dict[str, np.ndarray]) -> dict[str, float]:
    """From the first lock on: how fast and how cleanly the initial error disappears."""
    first = int(np.argmax(d["state"] == "LOCKED"))
    out = {}
    for axis in ("pan", "tilt"):
        e, t = d[f"e_deg_{axis}"][first:], d["t"][first:] - d["t"][first]
        start = e[~np.isnan(e)][0]
        if abs(start) < 3 * SETTLED_DEG:
            continue            # this axis hardly had to move
        outside = np.flatnonzero(~(abs(e) <= SETTLED_DEG))
        out[f"{axis} step (deg)"] = start
        out[f"{axis} settling time (s)"] = t[outside[-1]] if outside.size else 0.0
        out[f"{axis} overshoot (%)"] = max(0.0, float(np.nanmax(-e * np.sign(start))) / abs(start) * 100)
        out[f"{axis} steady-state error (deg)"] = abs(float(np.nanmean(e[-len(e) // 5:])))
    return out


def plot(d: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlecolor": INK,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10, "lines.linewidth": 2,
        "lines.solid_capstyle": "round", "legend.frameon": False, "legend.labelcolor": INK2})
    t = d["t"]
    lost = np.isin(d["state"], LOST_STATES)
    files = []

    def figure(name: str, title: str, panels: list, share_y: bool = True) -> None:
        """panels: (y label, [(series name, values, colour, dashed)])"""
        fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.5 * len(panels) + 0.6), sharex=True, sharey=share_y,
                                 squeeze=False)
        for ax, (label, series) in zip(axes[:, 0], panels):
            if lost.any():
                ax.fill_between(t, 0, 1, where=lost, transform=ax.get_xaxis_transform(), color=RED, alpha=0.1,
                                linewidth=0, label="target lost")
            for s_name, values, colour, dashed in series:
                ax.plot(t, values, color=colour, label=s_name, linestyle=(0, (4, 2.5)) if dashed else "-")
            ax.set_ylabel(label)
            if len(ax.get_legend_handles_labels()[0]) > 1:
                ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, borderaxespad=0.1)
        axes[0, 0].set_title(title)
        axes[-1, 0].set_xlabel("time (s)")
        save(fig, name)

    def save(fig, name: str) -> None:
        fig.tight_layout()
        files.append(out_dir / f"{name}.png")
        fig.savefig(files[-1], dpi=150)
        plt.close(fig)

    figure("error", "Centring error", [("pan error (px)", [("error", d["e_px_x"], BLUE, False)]),
                                       ("tilt error (px)", [("error", d["e_px_y"], BLUE, False)])])
    figure("angles", "Head angles", [
        (f"{a} (deg)", [("commanded", d[f"{a}_cmd"], BLUE, False), ("reported", d[f"{a}_actual"], ORANGE, True)])
        for a in ("pan", "tilt")], share_y=False)
    figure("fps", "Loop rates", [(f"{k} (FPS)", [("rate", d[f"fps_{k}"], BLUE, False)])
                                 for k in ("capture", "detect", "control")])
    error = np.hypot(d["e_px_x"], d["e_px_y"])[d["state"] == "LOCKED"]
    error = error[~np.isnan(error)]
    if error.size:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.hist(error, bins=30, color=BLUE, edgecolor=SURFACE, linewidth=2)
        p95 = np.percentile(error, 95)
        ax.axvline(p95, color=INK2, linewidth=1.5, linestyle=(0, (4, 2.7)))
        ax.annotate(f"95% below {p95:.0f} px", (p95, 1), xycoords=("data", "axes fraction"), xytext=(5, -12),
                    textcoords="offset points", color=INK)
        ax.set(title="Distance from the frame centre while locked", xlabel="error (px)", ylabel="control ticks")
        ax.grid(axis="x", visible=False)
        save(fig, "histogram")
    return files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", type=Path, help="default: the newest log")
    p.add_argument("--out", type=Path, help="output folder (default: next to the log)")
    p.add_argument("--step", action="store_true")
    args = p.parse_args()
    logs = sorted((ROOT / "logs").glob("run_*.csv"))
    path = args.csv or (logs[-1] if logs else None)
    if path is None:
        raise SystemExit("no logs yet; run the tracker first")
    data = load(path)
    out = args.out or path.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{path}\n\n| Metric | Value |\n|---|---|")
    for name, value in (metrics(data) | (step_metrics(data) if args.step else {})).items():
        print(f"| {name} | {value:.2f} |")
    print("\n" + "\n".join(str(f) for f in plot(data, out)))


if __name__ == "__main__":
    main()
