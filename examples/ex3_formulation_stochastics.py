"""Ex3. Formulation levers vs stochastics (flat substrate, EUV 32 nm pitch).

(a) Composition -> EUV absorption (xraydb): why metals (Sn, Hf, ...) help.
(b) CAR vs MOR dose sweep: CD, LER and the stochastic 'cliff' in failure rate.
(c) CAR PAG loading and quencher ratio: the RLS (resolution-LER-sensitivity) trade-off.
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semisim import formulation as fm, pipeline as P, resist as R, viz  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
viz.style()
SEEDS = 3
base = P.PatterningConfig(length_y=192.0)


def sweep(model, doses, thickness=30.0, seeds=SEEDS):
    rows = []
    cache = None
    for d in doses:
        acc = []
        for s in range(seeds):
            r = P.run(replace(base, resist=model, dose=d, seed=s, thickness=thickness),
                      keep_fields=False, aerial_cache=cache)
            cache = r["aerial"]
            acc.append([r["cd"], r["ler3s"], r["lwr3s"], r["p_break"], r["p_bridge"]])
        rows.append(np.nanmean(acc, axis=0))
    return np.array(rows)


def dose_to_size(doses, cd, target=16.0):
    """Interpolated dose where CD crosses target; NaN if the sweep never crosses it."""
    ok = np.isfinite(cd)
    d, c = np.asarray(doses)[ok], cd[ok]
    if len(c) < 2 or not (c.min() <= target <= c.max()):
        return float("nan")
    order = np.argsort(c)
    return float(np.interp(target, c[order], d[order]))


# ---------------- (a) composition -> absorption ------------------------------
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
labels, alphas = [], []
for name, f in [("PHS polymer", fm.ResistFormulation([fm.Component("p", "C8H8O", 1)], 1.15)),
                ("CAR (10 wt% PAG)", fm.example_car(0.10)),
                ("CAR (+20 wt% Sn salt)", fm.ResistFormulation([
                    fm.Component("p", "C11H14O2", 0.7), fm.Component("PAG", "C22H15F9O3S2", 0.1, "PAG"),
                    fm.Component("Sn", "C12H30Sn2O", 0.2, "additive")], 1.35)),
                ("BuSn-oxo MOR, 2.6 g/cc", fm.example_mor(density=2.6)),
                ("SnOx-rich MOR, 3.5 g/cc", fm.ResistFormulation([fm.Component("m", "SnO1.6C1.5H3.4", 1)], 3.5)),
                ("HfOx MOR, 4.5 g/cc", fm.ResistFormulation([fm.Component("m", "HfO2C2H4", 1)], 4.5))]:
    n = f.euv_index()
    labels.append(name)
    alphas.append(4 * np.pi * n.imag / 13.5e-3)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.barh(labels[::-1], alphas[::-1], color=viz.SERIES[0], height=0.6)
for i, a in enumerate(alphas[::-1]):
    ax.text(a + 0.3, i, f"{a:.1f}", va="center", fontsize=8, color=viz.TEXT)
ax.set_xlabel("EUV absorption coefficient α (1/µm), xraydb/Chantler")
ax.set_title("(a) Composition sets photon absorption", loc="left")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "ex3a_absorption.png")

# ---------------- (b) CAR vs MOR dose sweeps --------------------------------
d_car = np.array([35, 42, 50, 58, 66, 76, 88])
d_mor = np.array([12, 15, 18, 21, 25, 30, 36])
car = sweep(R.preset("EUV-CAR"), d_car)
mor = sweep(R.preset("EUV-MOR"), d_mor, thickness=20.0)

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
for i, (name, d, res) in enumerate([("CAR (30 nm)", d_car, car), ("MOR (20 nm)", d_mor, mor)]):
    c = viz.SERIES[i]
    axs[0].plot(d, res[:, 0], "o-", color=c, label=name)
    axs[1].plot(d, res[:, 1], "o-", color=c, label=name)
    pf = res[:, 3] + res[:, 4]
    axs[2].semilogy(d, np.clip(pf, 1 / (SEEDS * 192 * 4), None), "o-", color=c, label=name)
axs[0].axhline(16, color=viz.TEXT2, ls="--", lw=1)
axs[0].set_ylabel("CD (nm)")
axs[1].set_ylabel("LER 3σ (nm)")
axs[2].set_ylabel("P(break)+P(bridge) per site")
for a in axs:
    a.set_xlabel("dose (mJ/cm²)")
axs[0].legend(fontsize=8)
axs[0].set_title("(b) CD vs dose", loc="left")
axs[1].set_title("LER vs dose", loc="left")
axs[2].set_title("stochastic failure (floor = 1/samples)", loc="left")
fig.tight_layout()
fig.savefig(OUT / "ex3b_car_vs_mor.png")

# ---------------- (c) PAG loading & quencher ratio: RLS ---------------------
doses = np.geomspace(15, 260, 11).round(1)
rls = []
for pag in [0.05, 0.10, 0.20]:
    for qr in [0.15, 0.25, 0.40]:
        model = fm.example_car(pag, qr).to_model(R.preset("EUV-CAR"))
        res = sweep(model, doses, seeds=2)
        e = dose_to_size(doses, res[:, 0])
        ler = float(np.interp(e, doses, res[:, 1]))
        pf = float(np.interp(e, doses, res[:, 3] + res[:, 4]))
        rls.append((pag, qr, e, ler, pf))
        print(f"PAG {pag:.2f} wt  Q/PAG {qr:.2f}:  E_size={e:5.1f} mJ/cm²  LER3s={ler:.2f} nm  Pfail={pf:.3f}")
rls = np.array(rls)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, pag in enumerate([0.05, 0.10, 0.20]):
    s = (rls[:, 0] == pag) & np.isfinite(rls[:, 2])
    ax.plot(rls[s, 2], rls[s, 3], "o-", color=viz.SERIES[i], label=f"PAG {pag*100:.0f} wt%")
    for e, l, q in zip(rls[s, 2], rls[s, 3], rls[s, 1]):
        ax.annotate(f"Q/PAG {q:.2f}", (e, l), textcoords="offset points", xytext=(4, 4), fontsize=7,
                    color=viz.TEXT2)
ax.set_xlabel("dose-to-size for 16 nm lines (mJ/cm²)  ← more sensitive")
ax.set_ylabel("LER 3σ at size (nm)")
ax.set_title("(c) RLS trade-off from formulation", loc="left")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ex3c_rls.png")
np.savetxt(OUT / "ex3c_rls.csv", rls, delimiter=",", header="pag_wt,quencher_ratio,dose_to_size,ler3s,p_fail",
           comments="")
print("CAR sweep [dose, CD, LER, LWR, Pbreak, Pbridge]:\n", np.c_[d_car, car].round(3))
print("MOR sweep:\n", np.c_[d_mor, mor].round(3))
