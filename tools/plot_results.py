#!/usr/bin/env python3
"""TrafficMinds - turn results/*.csv into report charts (PNG) in results/plots/.

    python3 tools/plot_results.py            # every chart whose CSV exists
    python3 tools/plot_results.py --dir results --out results/plots

Charts (each made only if its CSV is present):
  omp.csv          omp_speedup.png       speedup vs threads, one line per schedule
                   omp_schedule.png      junction-phase time: static vs dynamic vs guided
  mpi.csv          mpi_speedup.png       speedup vs processes, rebalancing off / on
  cuda.csv         cuda_vs_openmp.png    total time vs number of cars
                   cuda_breakdown.png    where the time goes (OpenMP vs CUDA per size)
  cuda_before.csv  cuda_optimization.png CUDA total time before / after optimisation
  signals.csv      signals.png           fixed-time vs max-pressure signals
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (light mode), assigned in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if any(c in v for c in ".e") else int(v)
            except (ValueError, TypeError):
                pass
    return rows


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def end_label(ax, x, y, text, color_dot):
    ax.plot([x], [y], "o", color=color_dot, markersize=7, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)


def cars_label(n):
    return f"{n // 1000}k" if n < 1_000_000 else f"{n / 1e6:g}M"


# ----------------------------------------------------------------------------- OpenMP
def plot_omp(rows, out):
    base = [r for r in rows if r["version"] == "serial"]
    par = [r for r in rows if r["version"] == "openmp"]
    if not base or not par:
        print("omp.csv: needs a serial baseline and openmp rows, skipped")
        return
    t_serial = base[-1]["sim_s"]
    by = defaultdict(dict)
    for r in par:
        by[r["schedule"]][r["threads"]] = r          # last run wins
    colors = {"static": BLUE, "dynamic": ORANGE, "guided": AQUA}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    threads_all = sorted({t for d in by.values() for t in d})
    ax.plot(threads_all, threads_all, "--", color="#aaaaaa", linewidth=1.2, label="ideal")
    for sch in ("static", "dynamic", "guided"):
        if sch not in by:
            continue
        ts = sorted(by[sch])
        sp = [t_serial / by[sch][t]["sim_s"] for t in ts]
        ax.plot(ts, sp, "-o", color=colors[sch], label=sch, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("speedup over serial")
    ax.set_xticks(threads_all)
    ax.set_title("OpenMP speedup")
    ax.legend(loc="upper left")
    save(fig, out, "omp_speedup.png")

    # junction loops are the ones whose schedule changes: queues + junctions time
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    scheds = [s for s in ("static", "dynamic", "guided") if s in by]
    w = 0.8 / len(scheds)
    for i, sch in enumerate(scheds):
        ts = sorted(by[sch])
        xs = [threads_all.index(t) + (i - (len(scheds) - 1) / 2) * w for t in ts]
        ys = [by[sch][t]["t_queues"] + by[sch][t]["t_junctions"] for t in ts]
        ax.bar(xs, ys, width=w, color=colors[sch], label=sch, edgecolor="white", linewidth=2)
    ax.set_xticks(range(len(threads_all)), [str(t) for t in threads_all])
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("junction phases (queues + signals), s")
    ax.set_title("Loop scheduling for the junction phases", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, out, "omp_schedule.png")


# ----------------------------------------------------------------------------- MPI
def plot_mpi(rows, out):
    base = [r for r in rows if r["version"] == "serial"]
    par = [r for r in rows if str(r["version"]).startswith("mpi")]
    if not base or not par:
        print("mpi.csv: needs a serial baseline and mpi rows, skipped")
        return
    t_serial = base[-1]["sim_s"]
    by = defaultdict(dict)
    for r in par:
        procs = int(str(r["version"]).split("-")[1].split("x")[0])
        by[r["label"]][procs] = r
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    procs_all = sorted({p for d in by.values() for p in d})
    ax.plot(procs_all, procs_all, "--", color="#aaaaaa", linewidth=1.2, label="ideal")
    names = {"rebalance0": ("no rebalancing", BLUE), "rebalance100": ("rebalancing every 100 steps", ORANGE)}
    for lab, d in sorted(by.items()):
        name, col = names.get(lab, (lab, AQUA))
        ps = sorted(d)
        ax.plot(ps, [t_serial / d[p]["sim_s"] for p in ps], "-o", color=col, label=name,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(procs_all)
    ax.set_xlabel("MPI processes")
    ax.set_ylabel("speedup over serial")
    ax.set_title("MPI speedup (city zones)")
    ax.legend(loc="upper left")
    save(fig, out, "mpi_speedup.png")


# ----------------------------------------------------------------------------- CUDA
def cuda_pairs(rows):
    """{cars: {"openmp": row, "cuda": row}} (last run of each wins)."""
    d = defaultdict(dict)
    for r in rows:
        if r["version"] in ("openmp", "cuda"):
            d[r["vehicles"]][r["version"]] = r
    return dict(sorted(d.items()))


def plot_cuda(rows, out):
    d = cuda_pairs(rows)
    sizes = [n for n in d if "openmp" in d[n] and "cuda" in d[n]]
    if not sizes:
        print("cuda.csv: needs openmp and cuda rows, skipped")
        return
    thr = d[sizes[0]]["openmp"]["threads"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for ver, col, name in (("openmp", BLUE, f"OpenMP ({thr} threads)"), ("cuda", ORANGE, "CUDA")):
        ys = [d[n][ver]["sim_s"] for n in sizes]
        ax.plot(sizes, ys, "-o", color=col, label=name, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes, [cars_label(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("cars in the city")
    ax.set_ylabel("simulation time, s (log)")
    ax.set_title("CUDA vs OpenMP: total time")
    ax.legend(loc="upper left")
    save(fig, out, "cuda_vs_openmp.png")

    # stacked breakdown: car update | queues | junctions | copies & sync (rest)
    parts = [("car update", BLUE), ("queues", ORANGE), ("signals & crossings", AQUA), ("GPU copies & sync", YELLOW)]

    def split(r):
        car = r["t_vehicles"] + r["t_occupancy"]
        rest = max(0.0, r["sim_s"] - car - r["t_queues"] - r["t_junctions"])
        return [car, r["t_queues"], r["t_junctions"], rest]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels, xs = [], []
    for i, n in enumerate(sizes):
        for j, ver in enumerate(("openmp", "cuda")):
            x = i * 2.6 + j * 1.05
            xs.append(x)
            labels.append(f"{'OMP' if ver == 'openmp' else 'GPU'}\n{cars_label(n)}")
            bottom = 0
            vals = split(d[n][ver])
            for k, ((pname, col), v) in enumerate(zip(parts, vals)):
                ax.bar(x, v, bottom=bottom, width=0.95, color=col, edgecolor="white", linewidth=2,
                       label=pname if i == 0 and j == 1 else None)
                bottom += v
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("seconds")
    ax.set_title("Where the time goes")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, out, "cuda_breakdown.png")


def plot_cuda_opt(before, after, out):
    b = {n: v["cuda"] for n, v in cuda_pairs(before).items() if "cuda" in v}
    a = {n: v["cuda"] for n, v in cuda_pairs(after).items() if "cuda" in v}
    sizes = [n for n in sorted(b) if n in a]
    if not sizes:
        print("cuda_before.csv: no sizes in common with cuda.csv, skipped")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    w = 0.38
    for i, n in enumerate(sizes):
        ax.bar(i - w / 2 - 0.01, b[n]["sim_s"], w, color=BLUE, edgecolor="white", linewidth=2,
               label="before" if i == 0 else None)
        ax.bar(i + w / 2 + 0.01, a[n]["sim_s"], w, color=ORANGE, edgecolor="white", linewidth=2,
               label="after" if i == 0 else None)
        gain = b[n]["sim_s"] / a[n]["sim_s"]
        ax.annotate(f"{gain:.2f}x", (i + w / 2, a[n]["sim_s"]), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(sizes)), [cars_label(n) for n in sizes])
    ax.set_xlabel("cars in the city")
    ax.set_ylabel("CUDA simulation time, s")
    ax.set_title("CUDA version before / after optimisation")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, out, "cuda_optimization.png")


# ----------------------------------------------------------------------------- signals
def plot_signals(rows, out):
    by = defaultdict(dict)
    for r in rows:
        by[r["vehicles"]][r["signal"]] = r
    sizes = [n for n in sorted(by) if {"fixed", "maxpressure"} <= set(by[n])]
    if not sizes:
        print("signals.csv: needs fixed and maxpressure rows, skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    metrics = [("mean_wait", "mean stopped time per trip, s"), ("completed", "trips completed")]
    w = 0.38
    for ax, (key, ylabel) in zip(axes, metrics):
        for i, n in enumerate(sizes):
            ax.bar(i - w / 2 - 0.01, by[n]["fixed"][key], w, color=BLUE, edgecolor="white", linewidth=2,
                   label="fixed-time" if i == 0 else None)
            ax.bar(i + w / 2 + 0.01, by[n]["maxpressure"][key], w, color=ORANGE, edgecolor="white",
                   linewidth=2, label="max-pressure (adaptive)" if i == 0 else None)
        ax.set_xticks(range(len(sizes)), [cars_label(n) for n in sizes])
        ax.set_xlabel("cars in the city")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Signal control: fixed-time vs adaptive", fontweight="bold", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(out, "signals.png"), facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(out, "signals.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.dir, "plots")
    os.makedirs(out, exist_ok=True)
    found = False
    omp, mpi, cuda = (read(os.path.join(a.dir, f)) for f in ("omp.csv", "mpi.csv", "cuda.csv"))
    before, sig = read(os.path.join(a.dir, "cuda_before.csv")), read(os.path.join(a.dir, "signals.csv"))
    if omp: plot_omp(omp, out); found = True
    if mpi: plot_mpi(mpi, out); found = True
    if cuda: plot_cuda(cuda, out); found = True
    if cuda and before: plot_cuda_opt(before, cuda, out)
    if sig: plot_signals(sig, out); found = True
    if not found:
        sys.exit(f"no result CSVs in {a.dir}/ - run the scripts/bench_*.sh scripts first")


if __name__ == "__main__":
    main()
