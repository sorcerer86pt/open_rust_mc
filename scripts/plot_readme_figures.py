# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.15"  # h5py ships no 3.15 wheels yet
# dependencies = ["matplotlib>=3.9", "numpy>=2.0", "h5py>=3.11"]
# ///
"""Render the benchmark figures embedded in README.md, in one shared style.

Run from the repo root:

    uv run scripts/plot_readme_figures.py

Writes docs/images/{icsbep_5090_sweep, pwr_four_way, throughput_godiva,
throughput_pwr, xs_memory, svd_spectrum}.png.

Data sources:
  - ICSBEP: results/icebsp_run_5090_full.txt (RTX 5090 GPU sweep, May 2026,
    112 completed cases before the run was stopped). Parsed from the per-case
    PASS/FAIL lines.
  - Throughput, memory, four-way: the measured values already used for the
    paper figures in scripts/plot_memory_throughput.py (copied verbatim, with
    the same source notes).
  - SVD spectrum: data/endfb-vii.1-hdf5/neutron/*.h5, read with h5py.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
ICSBEP_LOG = ROOT / "results" / "icebsp_run_5090_full.txt"
VII1 = ROOT / "data" / "endfb-vii.1-hdf5" / "neutron"

# Palette: categorical slots 1-3 (validated all-pairs, light surface) plus chrome.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BAND = "#efefef"
DPI = 200

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 24,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def subtitle(ax: plt.Axes, text: str) -> None:
    """Secondary line under the left-aligned title."""
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


# ── ICSBEP sweep ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Case:
    name: str
    passed: bool
    k: float
    delta_pcm: float
    bound_pcm: float

    @property
    def family(self) -> str:
        # "heu-met-fast-003_case-4" -> "heu-met-fast-003"
        return self.name.split("_")[0]

    @property
    def spectrum(self) -> str:
        return self.family.split("-")[2]


CASE_RE = re.compile(
    r"^(?P<name>\S+): (?P<status>PASS|FAIL) -- k=(?P<k>[\d.]+)\+/-[\d.]+, "
    r"delta=(?P<delta>[+-]?\d+)pcm, bound=\+/-(?P<bound>\d+)pcm"
)

SPECTRA = [("fast", "Fast", ORANGE), ("inter", "Intermediate", AQUA), ("therm", "Thermal", BLUE)]


def read_icsbep(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := CASE_RE.match(line):
            cases.append(
                Case(
                    name=m["name"],
                    passed=m["status"] == "PASS",
                    k=float(m["k"]),
                    delta_pcm=float(m["delta"]),
                    bound_pcm=float(m["bound"]),
                )
            )
    return cases


def case_sort_key(c: Case) -> tuple[int, str, int]:
    order = [s for s, _, _ in SPECTRA].index(c.spectrum)
    m = re.search(r"_case-(\d+)$", c.name)
    return order, c.family, int(m[1]) if m else 0


def plot_icsbep() -> None:
    cases = sorted(read_icsbep(ICSBEP_LOG), key=case_sort_key)
    n_pass = sum(c.passed for c in cases)
    x = np.arange(len(cases))

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.grid(axis="x", visible=False)
    # Acceptance interval per case: the experiment's own uncertainty bound.
    for xi, c in zip(x, cases):
        ax.plot([xi, xi], [-c.bound_pcm, c.bound_pcm], color="#d6d6d6", lw=3.2, solid_capstyle="round", zorder=1)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)

    for key, label, color in SPECTRA:
        sel = [i for i, c in enumerate(cases) if c.spectrum == key]
        ok = [i for i in sel if cases[i].passed]
        bad = [i for i in sel if not cases[i].passed]
        ax.scatter(x[ok], [cases[i].delta_pcm for i in ok], s=34, color=color, edgecolor="white", lw=1, zorder=3)
        ax.scatter(
            x[bad], [cases[i].delta_pcm for i in bad], s=40, facecolor="white", edgecolor=color, lw=1.8, zorder=3
        )

    # Family separators and labels along the bottom.
    families: list[tuple[str, int, int]] = []
    for i, c in enumerate(cases):
        if families and families[-1][0] == c.family:
            families[-1] = (c.family, families[-1][1], i)
        else:
            families.append((c.family, i, i))
    for _, lo, _ in families[1:]:
        ax.axvline(lo - 0.5, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(
        [(lo + hi) / 2 for _, lo, hi in families],
        [fam.upper().removeprefix("HEU-").replace("-0", "-") for fam, _, _ in families],
        rotation=90,
        fontsize=7,
    )
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)

    ax.set_xlim(-1, len(cases))
    ax.set_ylim(-1700, 1700)
    ax.set_ylabel("k_calc − k_ref  (pcm)")
    ax.set_title(f"ICSBEP on the GPU: {n_pass} of {len(cases)} HEU cases inside their acceptance band")
    subtitle(
        ax,
        "RTX 5090, 5 seeds × 150 batches × 250k particles, ENDF/B-VIII.1. Grey bar: the case's ± acceptance bound. "
        "May 2026 run, before the June (n,2n) fixes.",
    )
    handles = [Line2D([], [], ls="", marker="o", ms=7, color=c, mec="white", label=lbl) for _, lbl, c in SPECTRA]
    handles.append(Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=INK2, mew=1.6, label="outside band"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=4)
    save(fig, "icsbep_5090_sweep.png")


# ── PWR four-way honesty test ─────────────────────────────────────────────


def plot_pwr_four_way() -> None:
    # Source: outputs/full_test_run/{04,10,11}_pwr_*.txt, single seed × 100 batches × 20k,
    # post-correction. OpenMC 0.15.3 on the same HDF5: 1.32770 ± 0.00150 (5 seeds × 50b × 10k).
    labels = ["Pointwise table", "SVD rank 5", "Hybrid SVD + WMP", "Table + WMP (ACE-style)"]
    k = np.array([1.32903, 1.32817, 1.32795, 1.32821])
    sig = np.array([0.00093, 0.00100, 0.00103, 0.00098])
    openmc_k, openmc_sig = 1.32770, 0.00150
    gaps = (k - k[3]) * 1e5

    fig, ax = plt.subplots(figsize=(9, 3.4))
    y = np.arange(len(labels))[::-1]
    ax.axvspan(openmc_k - openmc_sig, openmc_k + openmc_sig, color=BAND, zorder=0)
    ax.axvline(openmc_k, color=AXIS, lw=1, zorder=1)
    ax.text(openmc_k, len(labels) - 0.45, "OpenMC 0.15.3 ± 1σ", ha="center", fontsize=8.5, color=INK2)
    ax.errorbar(k, y, xerr=sig, fmt="none", ecolor=BLUE, elinewidth=2, capsize=0, zorder=2)
    ax.scatter(k, y, s=60, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for yi, ki, si, g in zip(y, k, sig, gaps):
        note = "reference" if g == 0 else f"{g:+.0f} pcm vs Table + WMP"
        ax.text(ki + si + 0.00012, yi, f"{ki:.5f}   {note}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.set_xlim(1.3258, 1.3318)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("k∞  (bars: ±1σ)")
    ax.set_title("PWR pin cell: all four cross-section providers agree with OpenMC")
    subtitle(ax, "Single seed × 100 batches × 20k particles, same ENDF/B HDF5 library as OpenMC")
    save(fig, "pwr_four_way.png")


# ── Throughput ────────────────────────────────────────────────────────────


def hbar_labels(ax: plt.Axes, bars, values, fmt: str) -> None:
    span = ax.get_xlim()[1]
    for b, v in zip(bars, values):
        if v is None:
            continue
        ax.text(v + span * 0.008, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=8.5, color=INK)


def style_hbar(ax: plt.Axes) -> None:
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)


def plot_throughput_godiva() -> None:
    # Post-correction desktop benchmark (20042026_1836 log, 150/20/50k, 10 seeds), Ryzen 9800X3D + RTX 3080.
    # HEU-MET-FAST-001 reference k_eff = 1.0000 ± 0.0010.
    labels = ["CPU pointwise", "CPU SVD rank 5", "GPU pointwise", "GPU SVD rank 5"]
    ns = [1207, 846, 302, 378]
    keff = np.array([1.00330, 1.00325, 1.00339, 1.00362])
    sig = np.array([0.00048, 0.00055, 0.00065, 0.00053])
    colors = [BLUE, BLUE, ORANGE, ORANGE]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.4), gridspec_kw={"wspace": 0.45})
    y = np.arange(len(labels))[::-1]
    a1.set_xlim(0, 1450)
    bars = a1.barh(y, ns, height=0.62, color=colors, edgecolor="white", lw=2)
    hbar_labels(a1, bars, ns, "{:,} ns")
    a1.set_yticks(y, labels)
    style_hbar(a1)
    a1.set_xlabel("ns per particle (lower is better)")
    a1.set_title("Godiva: time per history")
    subtitle(a1, "Ryzen 9800X3D + RTX 3080, 10 seeds × 150 batches × 50k")

    a2.axvspan(0.999, 1.001, color=BAND, zorder=0)
    a2.text(1.0, len(labels) - 0.45, "experiment ± 1σ", ha="center", fontsize=8.5, color=INK2)
    a2.errorbar(keff, y, xerr=sig, fmt="none", ecolor=INK2, elinewidth=2, zorder=2)
    a2.scatter(keff, y, s=55, color=colors, edgecolor="white", lw=1.5, zorder=3)
    a2.set_yticks(y, labels)
    a2.set_ylim(-0.6, len(labels) - 0.1)
    a2.set_xlim(0.9985, 1.0048)
    style_hbar(a2)
    a2.set_xlabel("k_eff  (bars: ±1σ across seeds)")
    a2.set_title("Same runs: k_eff")
    subtitle(a2, "The backends agree within 1σ; all sit ~330 pcm above the experiment")
    save(fig, "throughput_godiva.png")


def plot_throughput_pwr() -> None:
    # Laptop (i7-12800H + RTX A1000): table / SVD / GPU rows 5 seeds × 50b × 10k post-correction;
    #   hybrid and ACE+WMP single seed × 100b × 20k post-correction.
    # Desktop (Ryzen 9800X3D + RTX 3080): 10 seeds × 150b × 50k post-correction;
    #   hybrid row is the pre-correction 5-seed run; ACE+WMP not run.
    rows = [
        ("CPU pointwise", 54430, 21316),
        ("CPU SVD rank 5", 28651, 15511),
        ("GPU pointwise", 38104, 5967),
        ("GPU SVD rank 5", 50738, 7754),
        ("Hybrid SVD + WMP", 26662, 33051),
        ("Table + WMP", 26317, None),
    ]
    labels = [r[0] for r in rows]
    laptop = [r[1] for r in rows]
    desktop = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(rows))[::-1] * 1.0
    h = 0.36
    ax.set_xlim(0, 62000)
    b1 = ax.barh(y + h / 2, laptop, height=h, color=BLUE, edgecolor="white", lw=1.5, label="i7-12800H + RTX A1000")
    b2 = ax.barh(
        y - h / 2,
        [v or 0 for v in desktop],
        height=h,
        color=ORANGE,
        edgecolor="white",
        lw=1.5,
        label="Ryzen 9800X3D + RTX 3080",
    )
    hbar_labels(ax, b1, laptop, "{:,}")
    hbar_labels(ax, b2, desktop, "{:,}")
    ax.text(600, y[-1] - h / 2, "not run", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels)
    style_hbar(ax)
    ax.set_xlabel("ns per particle (lower is better)")
    ax.set_title("PWR pin cell: time per history on two machines")
    subtitle(ax, "9 nuclides with S(α,β). Desktop hybrid bar is from the older pre-correction run.")
    ax.legend(loc="lower right")
    save(fig, "throughput_pwr.png")


def plot_memory() -> None:
    # Live in-engine measurement, 9-nuclide PWR set, rank 5 (outputs/full_test_run/{04,11,12}_pwr_*.txt).
    labels = ["Pointwise table", "SVD basis, all reactions", "Hybrid SVD + WMP", "Hybrid, smooth-only rebuild"]
    mb = [100.6, 517.9, 519.0, 487.6]

    fig, ax = plt.subplots(figsize=(9, 3.0))
    y = np.arange(len(labels))[::-1]
    ax.set_xlim(0, 600)
    bars = ax.barh(y, mb, height=0.62, color=BLUE, edgecolor="white", lw=2)
    hbar_labels(ax, bars, mb, "{:.1f} MB")
    ax.set_yticks(y, labels)
    style_hbar(ax)
    ax.set_xlabel("cross-section working set (MB)")
    ax.set_title("PWR pin cell, one temperature: SVD costs ~5× the table's memory")
    subtitle(
        ax,
        "Measured on the loaded kernels, 9 nuclides, rank 5. A table grows linearly with temperatures; SVD does not.",
    )
    save(fig, "xs_memory.png")


# ── SVD singular spectrum (ENDF/B-VII.1) ──────────────────────────────────


def temperatures(f: h5py.Group) -> list[str]:
    ts = [t for t in f["energy"] if t.endswith("K") and float(t[:-1]) > 0]
    return sorted(ts, key=lambda t: float(t[:-1]))


def log_xs_matrix(nuc: h5py.Group, rx: h5py.Group) -> np.ndarray | None:
    """log10 σ(E, T) on the union energy grid, one column per library temperature."""
    temps = temperatures(nuc)
    if len(temps) < 2 or any(t not in rx for t in temps):
        return None
    union = np.unique(np.concatenate([nuc["energy"][t][()] for t in temps]))
    cols = []
    for t in temps:
        e = nuc["energy"][t][()]
        ds = rx[t]["xs"]
        xs = ds[()]
        start = int(ds.attrs.get("threshold_idx", 0))
        grid = e[start : start + len(xs)]
        cols.append(np.maximum(np.interp(union, grid, xs, left=0.0, right=xs[-1]), 1e-30))
    return np.log10(np.column_stack(cols))


def singular_values(a: np.ndarray) -> np.ndarray:
    return np.linalg.svd(a, compute_uv=False)


def open_nuclide(fn: str) -> tuple[h5py.File, h5py.Group]:
    f = h5py.File(VII1 / f"{fn}.h5", "r")
    return f, f[next(iter(f))]


def plot_svd_spectrum() -> None:
    if not VII1.is_dir():
        print(f"skip svd_spectrum: {VII1} not found", file=sys.stderr)
        return
    picks = [("U235", 18, "U-235 fission"), ("U238", 102, "U-238 capture"), ("H1", 2, "H-1 elastic")]
    colors = [BLUE, ORANGE, AQUA]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    for (fn, mt, label), color in zip(picks, colors):
        f, nuc = open_nuclide(fn)
        with f:
            a = log_xs_matrix(nuc, nuc["reactions"][f"reaction_{mt:03d}"])
        s = singular_values(a)
        k = np.arange(1, len(s) + 1)
        a1.semilogy(k, s / s[0], "-", color=color, lw=2)
        a1.scatter(k, s / s[0], s=40, color=color, edgecolor="white", lw=1.5, zorder=3)
        a1.text(k[-1] + 0.12, s[-1] / s[0], label, va="center", fontsize=8.5, color=INK)
    a1.set_xlim(0.7, len(s) + 1.6)
    a1.set_ylim(1e-7, 2)
    a1.set_xticks(k)
    a1.grid(axis="x", visible=False)
    a1.set_xlabel("singular index k")
    a1.set_ylabel("σ_k / σ_1")
    a1.set_title("Singular values fall off fast")
    subtitle(a1, f"log10 σ(E,T) over the {len(s)} ENDF/B-VII.1 library temperatures")

    f, nuc = open_nuclide("U235")
    ratios = []
    with f:
        for name, rx in nuc["reactions"].items():
            if rx.attrs.get("redundant", 0):
                continue
            a = log_xs_matrix(nuc, rx)
            if a is None:
                continue
            s = singular_values(a)
            if s[0] > 0:
                ratios.append(s[1] / s[0])
    r = np.clip(np.array(ratios), 1e-16, 1)
    n_rank1 = int(np.sum(r < 1e-13))
    bins = np.logspace(-16, 0, 17)
    a2.hist(r, bins=bins, color=BLUE, edgecolor="white", lw=2)
    a2.set_xscale("log")
    a2.axvline(1e-13, color=INK2, lw=1, ls=(0, (2, 2)))
    a2.text(1.4e-13, a2.get_ylim()[1] * 0.92, "machine precision", fontsize=8.5, color=INK2, va="top")
    a2.grid(axis="x", visible=False)
    a2.set_xlabel("σ_2 / σ_1 per reaction")
    a2.set_ylabel("reactions")
    a2.set_title(f"U-235: {n_rank1} of {len(r)} reactions are rank 1")
    subtitle(a2, "Non-redundant reactions; rank 1 means σ_2/σ_1 below 1e-13")
    save(fig, "svd_spectrum.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_icsbep()
    plot_pwr_four_way()
    plot_throughput_godiva()
    plot_throughput_pwr()
    plot_memory()
    plot_svd_spectrum()


if __name__ == "__main__":
    main()
