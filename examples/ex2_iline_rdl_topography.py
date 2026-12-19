"""Ex2. Packaging RDL: 2/2 um L/S in thick i-line positive resist over a 3 um Cu step.

High topography is where i-line/packaging litho differs from front-end:
  * thick resist -> large absorption and defocus through the film
  * resist thickness differs on the pad vs the field -> swing curve / dose shift
  * Cu (reflective) vs Si/SiO2 under the resist -> standing waves, notching
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semisim import optics, pipeline as P, resist as R, viz  # noqa: E402
from semisim.materials import nk  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
viz.style()

cfg = P.PatterningConfig(
    wavelength=365.0, NA=0.16, source="conventional", sigma=0.6, src_n=9,
    pitch=4000.0, cd_mask=2000.0, n_lines=2, length_y=16000.0,
    dx=100.0, dz=50.0, thickness=5000.0, planarization_length=4000.0,
    topo="step", topo_height=3000.0, substrate_low="SiO2", substrate_high="Cu",
    resist=R.preset("iline-DNQ"), dose=150.0, focus=0.0,
)

# --- swing curve on each substrate ------------------------------------------
T = np.linspace(4000, 4600, 600)
n_bleached = complex(1.70, cfg.resist.dill_B * 365 / (4 * np.pi))  # after bleaching
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, sub in enumerate(["SiO2", "Si", "Cu"]):
    ax.plot(T / 1000, optics.swing_curve(T, n_bleached, nk(sub, 365), 365) / optics.swing_curve(T, n_bleached, nk(sub, 365), 365).mean(), label=f"on {sub}",
            color=viz.SERIES[i])
ax.set_xlabel("resist thickness (um)")
ax.set_ylabel("absorbed energy / mean")
ax.set_title("Swing curve, bleached i-line resist (period = λ/2n ≈ 107 nm)", loc="left")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig(OUT / "ex2_swing_curve.png")

# --- dose sweep and cross-sections ------------------------------------------
doses = [150, 250, 350, 450]
res = {d: P.run(replace(cfg, dose=d)) for d in doses}
fig, axs = plt.subplots(len(doses), 3, figsize=(10, 2.1 * len(doses)),
                        gridspec_kw=dict(width_ratios=[1, 1, 2.2]))
for row, d in zip(axs, doses):
    r = res[d]
    g = r["grid"]
    viz.cross_section(row[0], r, iy=g.ny // 4, title=f"{d} mJ/cm²: x-z, field (SiO2)")
    viz.cross_section(row[1], r, iy=3 * g.ny // 4, title="x-z, on Cu pad")
    viz.cross_section(row[2], r, ix=int(3000 / cfg.dx), title="y-z through a SPACE (Cu pad right)")
fig.tight_layout()
fig.savefig(OUT / "ex2_cross_sections_dose.png")

fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, d in enumerate(doses):
    r = res[d]
    W = r["R"] - r["L"]
    ax.plot(r["grid"].y / 1000, np.nanmean(W, axis=0) / 1000, color=viz.SERIES[i], label=f"{d} mJ/cm²")
ax.axvline(8, color=viz.TEXT2, ls="--", lw=1)
ax.set_xlabel("y (um) — field (SiO2) | Cu pad")
ax.set_ylabel("line CD at mid-height (um)")
ax.set_title("Line CD over the Cu step vs dose", loc="left")
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig(OUT / "ex2_cd_vs_dose.png")

for d, r in res.items():
    W = np.nanmean(r["R"] - r["L"], axis=0)
    ny = len(W)
    print(f"dose {d:4d}: CD field={np.nanmean(W[ny//8:3*ny//8]):.0f} nm, "
          f"CD on Cu={np.nanmean(W[5*ny//8:7*ny//8]):.0f} nm, p_bridge={r['p_bridge']:.2f} "
          f"({r['runtime_s']:.1f}s)")
