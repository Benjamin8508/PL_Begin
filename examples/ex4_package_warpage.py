"""Ex4. Package thermo-mechanics: filler loading -> CTE/modulus -> warpage & stress.

(0) validation: bilayer strip vs Timoshenko closed form
(a) silica loading in underfill & EMC -> composite properties (Mori-Tanaka, Kerner, Lewis-Nielsen)
(b) cool-down from cure (150 C) to 25 C: warpage and peak stresses vs EMC / underfill loading
(c) stress maps for a reference package, and operating hot-spot temperature with die power
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semisim import formulation as fm, thermomech as tm, viz  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
viz.style()

# ------------------------------------------------------------- (0) validation
Si, Cu = tm.MaterialProps.lib("Si"), tm.MaterialProps.lib("Cu")
r = tm.solve(tm.bilayer_strip(L=40e-3, t1=0.5e-3, t2=0.5e-3), T_ref=150, T_uniform=25)
x, uy = r.warpage
k_fem = 2 * np.polyfit(x[x < 5e-3], uy[x < 5e-3], 2)[0]
k_th = tm.timoshenko_curvature(Si.E, Si.nu, Si.cte, 0.5e-3, Cu.E, Cu.nu, Cu.cte, 0.5e-3, -125)
print(f"[validation] Si/Cu bilayer curvature: FEM {k_fem:.4f} 1/m, Timoshenko {k_th:.4f} 1/m "
      f"(error {abs(k_fem / k_th - 1) * 100:.2f}%)")

# ------------------------------------------------------- (a) composite props
wts = np.linspace(0, 0.85, 35)
props = [fm.filled_polymer(fm.EPOXY, fm.FUSED_SILICA, w) for w in wts]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
axs[0].plot(wts * 100, [p["cte_kerner"] * 1e6 for p in props], color=viz.SERIES[0], label="Kerner")
axs[0].plot(wts * 100, [p["cte_turner"] * 1e6 for p in props], color=viz.SERIES[1], label="Turner")
axs[0].axhline(17, color=viz.TEXT2, ls=":", lw=1)
axs[0].text(1, 18, "Cu (17 ppm/K)", fontsize=7, color=viz.TEXT2)
axs[0].axhline(2.6, color=viz.TEXT2, ls=":", lw=1)
axs[0].text(1, 3.6, "Si (2.6 ppm/K)", fontsize=7, color=viz.TEXT2)
axs[0].set_ylabel("CTE below Tg (ppm/K)")
axs[0].legend(fontsize=8)
axs[1].plot(wts * 100, [p["E"] / 1e9 for p in props], color=viz.SERIES[0])
axs[1].set_ylabel("Young's modulus (GPa), Mori-Tanaka")
axs[2].plot(wts * 100, [p["k"] for p in props], color=viz.SERIES[0])
axs[2].set_ylabel("thermal conductivity (W/m/K)")
for a in axs:
    a.set_xlabel("fused silica (wt%)")
axs[0].set_title("(a) epoxy + silica", loc="left")
fig.tight_layout()
fig.savefig(OUT / "ex4a_composite.png")


# ----------------------------------------------------- (b) warpage sweeps
def package(emc_wt, uf_wt, die_t=0.3e-3, power=0.0):
    uf = tm.MaterialProps(**fm.filled_polymer_props(wt=uf_wt))
    # bump layer = underfill with ~20 vol% Cu pillars, homogenised (Mori-Tanaka again)
    cu = fm.Phase(E=117e9, nu=0.34, cte=17e-6, k=390, rho=8.96)
    m = fm.Phase(E=uf.E, nu=uf.nu, cte=uf.cte, k=uf.k, rho=1.8, cte2=uf.cte2, E2=uf.E2, Tg=uf.Tg)
    cu_wt = 0.2 * 8.96 / (0.2 * 8.96 + 0.8 * 1.8)          # 20 vol% Cu -> wt fraction
    bump = tm.MaterialProps(**fm.filled_polymer_props(m, cu, wt=cu_wt))
    emc = tm.MaterialProps(**fm.filled_polymer_props(fm.Phase(E=3.5e9, nu=0.35, cte=55e-6, k=0.25,
                                                              rho=1.2, cte2=170e-6, E2=0.05e9, Tg=165.0),
                                                     fm.FUSED_SILICA, wt=emc_wt))
    return tm.flip_chip_package(die_t=die_t, mold_cap=0.1e-3, power_W_per_m=power,
                                mats={"bump_layer": bump, "mold": emc})


emc_wts = [0.50, 0.60, 0.70, 0.78, 0.85, 0.90]
uf_wts = [0.40, 0.55, 0.70]
W = np.zeros((len(uf_wts), len(emc_wts)))
S = np.zeros_like(W)
for i, u in enumerate(uf_wts):
    for j, e in enumerate(emc_wts):
        res = tm.solve(package(e, u), T_ref=150, T_uniform=25)
        W[i, j] = tm.warpage_um(res)
        S[i, j] = tm.block_stat(res, "bump_layer", "von_mises") / 1e6
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for i, u in enumerate(uf_wts):
    axs[0].plot(np.array(emc_wts) * 100, W[i], "o-", color=viz.SERIES[i], label=f"underfill {u*100:.0f} wt%")
    axs[1].plot(np.array(emc_wts) * 100, S[i], "o-", color=viz.SERIES[i], label=f"underfill {u*100:.0f} wt%")
axs[0].axhline(0, color=viz.TEXT2, lw=1)
axs[0].set_ylabel("warpage at 25 °C (µm)\n<0: crying (centre high) | >0: smile")
axs[1].set_ylabel("max von Mises in bump/underfill layer (MPa)")
for a in axs:
    a.set_xlabel("EMC silica loading (wt%)")
axs[0].set_title("(b) cool-down 150→25 °C, 16 mm package", loc="left")
axs[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ex4b_warpage_sweep.png")

# ----------------------------------------------------- (c) maps
ref = tm.solve(package(0.85, 0.55), T_ref=150, T_uniform=25)
fig, axs = plt.subplots(3, 1, figsize=(9, 7.5))
viz.field_map(axs[0], ref.pkg, ref.cells, "von_mises", 1e-6, label="von Mises (MPa)")
axs[0].set_title("(c) cool-down stresses, EMC 85 wt%, UF 55 wt%", loc="left")
viz.field_map(axs[1], ref.pkg, ref.cells, "syy", 1e-6, label="σ_yy peel (MPa)", sym=True)
viz.field_map(axs[2], ref.pkg, ref.cells, "sxy", 1e-6, label="σ_xy shear (MPa)", sym=True)
for a in axs:
    a.set_xlim(3.5, 6.5)
    a.set_ylim(0.2, 0.9)
    a.set_aspect("auto")
fig.tight_layout()
fig.savefig(OUT / "ex4c_stress_maps.png")

hot = tm.solve(package(0.85, 0.55, power=200.0), T_ref=150, T_uniform=None, h_top=3000.0, h_bot=300.0)
fig, ax = plt.subplots(figsize=(9, 2.8))
viz.field_map(ax, hot.pkg, hot.cells, "T", 1.0, label="T (°C)")
ax.set_title("operating: 200 W/m die power, h_top=3000, h_bot=300 W/m²K", loc="left")
fig.tight_layout()
fig.savefig(OUT / "ex4d_temperature.png")

print("warpage (um) rows=UF wt", uf_wts, "cols=EMC wt", emc_wts, "\n", W.round(1))
print("max von Mises in bump layer (MPa)\n", S.round(1))
print(f"operating: Tmax={hot.T.max():.1f} C, warpage={tm.warpage_um(hot):.1f} um "
      f"(vs {tm.warpage_um(ref):.1f} um at 25 C uniform)")
