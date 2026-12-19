"""Ex1. EUV L/S (32 nm pitch) printed across a 15 nm substrate step.

Shows how local resist thickness (planarization) and focus shift change CD
on the low vs high side of the step, for a CAR and a MOR.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semisim import pipeline as P, resist as R, viz  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
viz.style()

base = dict(topo="step", topo_height=15.0, length_y=256.0, n_lines=4)
cases = {
    "CAR, conformal (L=10 nm)": P.PatterningConfig(**base, planarization_length=10, dose=55,
                                                   thickness=30, resist=R.preset("EUV-CAR")),
    "CAR, planarizing (L=80 nm)": P.PatterningConfig(**base, planarization_length=80, dose=55,
                                                     thickness=30, resist=R.preset("EUV-CAR")),
    "MOR, planarizing (L=80 nm)": P.PatterningConfig(**base, planarization_length=80, dose=25,
                                                     thickness=20, resist=R.preset("EUV-MOR")),
}
from dataclasses import replace  # noqa: E402

SEEDS = 4  # average CD(y) over seeds so the deterministic topography effect shows through
results, cd_curves = {}, {}
for k, c in cases.items():
    runs = [P.run(replace(c, seed=s)) for s in range(SEEDS)]
    results[k] = runs[0]
    cd_curves[k] = np.nanmean([np.nanmean(r["R"] - r["L"], axis=0) for r in runs], axis=0)

# --- CD along y (across the step) -------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, (k, r) in enumerate(results.items()):
    cd_y = cd_curves[k]
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(np.nan_to_num(cd_y, nan=np.nanmean(cd_y)), 9, mode="wrap")
    ax.plot(r["grid"].y, sm, color=viz.SERIES[i], label=k)
ax.axvline(128, color=viz.TEXT2, lw=1, ls="--")
ax.text(130, ax.get_ylim()[1] * 0.97, "step edge", color=viz.TEXT2, va="top", fontsize=8)
ax.set_xlabel("y (nm)  — low side | high side")
ax.set_ylabel("CD at mid-height (nm)")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
ax.set_title(f"CD across a 15 nm step ({SEEDS} seeds x 4 lines, 9-row running mean)", loc="left")
fig.tight_layout()
fig.savefig(OUT / "ex1_cd_across_step.png")

# --- cross sections ----------------------------------------------------------
fig, axs = plt.subplots(len(results), 3, figsize=(10, 2.4 * len(results)),
                        gridspec_kw=dict(width_ratios=[1, 1, 2]))
for row, (k, r) in zip(axs, results.items()):
    g = r["grid"]
    viz.cross_section(row[0], r, iy=g.ny // 4, title=f"{k}\nx-z, low side")
    viz.cross_section(row[1], r, iy=3 * g.ny // 4, title="x-z, high side")
    viz.cross_section(row[2], r, ix=int(8 / g.dx), title="y-z along a line (step at y=128)")
fig.tight_layout()
fig.savefig(OUT / "ex1_cross_sections.png")

fig, axs = plt.subplots(1, len(results), figsize=(10, 3.6))
for a, (k, r) in zip(axs, results.items()):
    viz.topview(a, r["fp_mid"], r["grid"], title=k)
fig.tight_layout()
fig.savefig(OUT / "ex1_topview.png")

for k, r in results.items():
    t = r["top"] - r["substrate"]
    print(f"{k:32s} CD={r['cd']:.1f} nm  LER3s={r['ler3s']:.2f}  LWR3s={r['lwr3s']:.2f}  "
          f"P_break={r['p_break']:.3f} P_bridge={r['p_bridge']:.3f}  "
          f"thk low/high={t[:, 30].mean():.1f}/{t[:, -30].mean():.1f} nm  ({r['runtime_s']:.1f}s)")
