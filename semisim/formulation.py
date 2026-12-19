"""Formulation -> model parameters. The chemist's knobs.

Resist
------
`ResistFormulation` turns a recipe (polymer, PAG, quencher, metal cluster,
weight fractions, film density) into what the simulator needs:
  * complex index n + ik at EUV from the *elemental* composition (xraydb)
  * PAG / quencher / cluster number densities (per nm^3)

Filled polymers (underfill, EMC, die-attach)
--------------------------------------------
`filled_polymer` combines matrix + spherical filler (e.g. fused silica):
  * wt% -> vol%                     (densities)
  * modulus  : Mori-Tanaka (spherical inclusions), bulk & shear
  * CTE      : Turner (rigid-bond, upper-ish) and Kerner (with shear coupling)
  * k        : Maxwell-Garnett (dilute) / Lewis-Nielsen (high loading)
  * Tg       : carried through; CTE above Tg (alpha2) mixed the same way
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

N_A = 6.02214076e23

ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
               "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Br": 79.904,
               "I": 126.904, "Sn": 118.71, "Hf": 178.49, "Zr": 91.224,
               "Sb": 121.76, "Te": 127.60, "In": 114.82, "Zn": 65.38, "Bi": 208.98,
               "Al": 26.982, "Ti": 47.867}


def parse_formula(f: str) -> dict:
    out = defaultdict(float)
    for el, num in re.findall(r"([A-Z][a-z]?)([0-9.]*)", f):
        out[el] += float(num) if num else 1.0
    return dict(out)


def molar_mass(f: str) -> float:
    return sum(ATOMIC_MASS[e] * n for e, n in parse_formula(f).items())


@dataclass
class Component:
    name: str
    formula: str
    wt_frac: float
    role: str = "matrix"   # 'matrix' | 'PAG' | 'quencher' | 'cluster' | 'solvent-free additive'


@dataclass
class ResistFormulation:
    components: list[Component] = field(default_factory=list)
    density: float = 1.2   # g/cm^3 of dried film

    def normalized(self):
        s = sum(c.wt_frac for c in self.components)
        return [Component(c.name, c.formula, c.wt_frac / s, c.role) for c in self.components]

    def elemental_formula(self) -> str:
        """Average formula per gram, as a string xraydb understands."""
        tot = defaultdict(float)
        for c in self.normalized():
            mol = c.wt_frac / molar_mass(c.formula)
            for e, n in parse_formula(c.formula).items():
                tot[e] += n * mol
        scale = 1.0 / min(v for v in tot.values() if v > 0)
        return "".join(f"{e}{v * scale:.4g}" for e, v in tot.items())

    def number_density(self, role: str) -> float:
        """Molecules per nm^3 of a given role."""
        n = 0.0
        for c in self.normalized():
            if c.role == role:
                n += c.wt_frac * self.density / molar_mass(c.formula) * N_A * 1e-21
        return n

    def euv_index(self, wavelength=13.5) -> complex:
        from .materials import euv_nk
        return euv_nk(self.elemental_formula(), self.density, wavelength)

    def to_model(self, base, **overrides):
        """Fill a ResistModel's n / site / quencher densities from the recipe."""
        from dataclasses import replace
        site_role = "cluster" if base.chemistry == "MOR" else "PAG"
        kw = dict(n=self.euv_index(), site_density=self.number_density(site_role),
                  quencher_density=self.number_density("quencher"))
        kw.update(overrides)
        return replace(base, **kw)


# Example recipes (illustrative structures)
def example_car(pag_wt=0.10, quencher_mol_ratio=0.15):
    """PHS/methacrylate-type polymer + TPS-nonaflate PAG + trioctylamine quencher."""
    pag_f, q_f = "C22H15F9O3S2", "C24H51N"
    q_wt = pag_wt * quencher_mol_ratio * molar_mass(q_f) / molar_mass(pag_f)
    return ResistFormulation([
        Component("polymer", "C11H14O2", 1 - pag_wt - q_wt, "matrix"),
        Component("TPS-Nf PAG", pag_f, pag_wt, "PAG"),
        Component("amine quencher", q_f, q_wt, "quencher"),
    ], density=1.20)


def example_mor(sn_cluster_wt=1.0, density=2.6):
    """Butyltin-oxo cage ([(BuSn)12O14(OH)6]-type) film."""
    return ResistFormulation([
        Component("BuSn-oxo cluster", "Sn12O20C48H114", sn_cluster_wt, "cluster"),
    ], density=density)


# --------------------------------------------------------------- filled polymer
@dataclass
class Phase:
    E: float      # Pa
    nu: float
    cte: float    # 1/K (glassy)
    k: float      # W/m/K
    rho: float    # g/cm^3
    cte2: float | None = None   # above Tg
    E2: float | None = None     # rubbery modulus above Tg
    Tg: float | None = None     # degC


EPOXY = Phase(E=3.0e9, nu=0.35, cte=60e-6, k=0.20, rho=1.18, cte2=180e-6, E2=0.03e9, Tg=130.0)
FUSED_SILICA = Phase(E=72e9, nu=0.17, cte=0.5e-6, k=1.4, rho=2.20)
ALUMINA = Phase(E=370e9, nu=0.22, cte=7.0e-6, k=30.0, rho=3.95)


def wt_to_vol(wt, rho_f, rho_m):
    return (wt / rho_f) / (wt / rho_f + (1 - wt) / rho_m)


def _bulk_shear(E, nu):
    return E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))


def mori_tanaka(Em, num, Ef, nuf, vf):
    Km, Gm = _bulk_shear(Em, num)
    Kf, Gf = _bulk_shear(Ef, nuf)
    K = Km + vf * (Kf - Km) / (1 + (1 - vf) * (Kf - Km) / (Km + 4 * Gm / 3))
    zeta = Gm * (9 * Km + 8 * Gm) / (6 * (Km + 2 * Gm))
    G = Gm + vf * (Gf - Gm) / (1 + (1 - vf) * (Gf - Gm) / (Gm + zeta))
    E = 9 * K * G / (3 * K + G)
    nu = (3 * K - 2 * G) / (2 * (3 * K + G))
    return E, nu, K, G


def cte_turner(am, Km, vm, af, Kf, vf):
    return (am * Km * vm + af * Kf * vf) / (Km * vm + Kf * vf)


def cte_kerner(am, Km, Gm, af, Kf, vf):
    vm = 1 - vf
    a_rom = am * vm + af * vf
    K_rom = Km * vm + Kf * vf
    return a_rom + vf * vm * (af - am) * (Kf - Km) / (vm * Km + vf * Kf + 3 * Kf * Km / (4 * Gm))


def k_lewis_nielsen(km, kf, vf, A=1.5, phi_max=0.82):
    """phi_max: max packing (0.637 random monodisperse; ~0.8+ for broad, EMC-type size distributions)."""
    B = (kf / km - 1) / (kf / km + A)
    psi = 1 + (1 - phi_max) / phi_max ** 2 * vf
    return km * (1 + A * B * vf) / (1 - B * psi * vf)


def filled_polymer(matrix: Phase = EPOXY, filler: Phase = FUSED_SILICA, wt: float = 0.6,
                   above_tg: bool = False) -> dict:
    vf = wt_to_vol(wt, filler.rho, matrix.rho)
    Em = matrix.E2 if (above_tg and matrix.E2) else matrix.E
    am = matrix.cte2 if (above_tg and matrix.cte2) else matrix.cte
    E, nu, K, G = mori_tanaka(Em, matrix.nu, filler.E, filler.nu, vf)
    Km, Gm = _bulk_shear(Em, matrix.nu)
    Kf, _ = _bulk_shear(filler.E, filler.nu)
    a_k = cte_kerner(am, Km, Gm, filler.cte, Kf, vf)
    a_t = cte_turner(am, Km, 1 - vf, filler.cte, Kf, vf)
    k = k_lewis_nielsen(matrix.k, filler.k, vf)
    rho = vf * filler.rho + (1 - vf) * matrix.rho
    return dict(wt=wt, vf=vf, E=E, nu=nu, cte_kerner=a_k, cte_turner=a_t, k=k, rho=rho)


def filled_polymer_props(matrix=EPOXY, filler=FUSED_SILICA, wt=0.6):
    """MaterialProps-ready dict (glassy + rubbery) for thermomech."""
    g = filled_polymer(matrix, filler, wt, above_tg=False)
    r = filled_polymer(matrix, filler, wt, above_tg=True)
    return dict(E=g["E"], nu=g["nu"], cte=g["cte_kerner"], k=g["k"],
                Tg=matrix.Tg, cte2=r["cte_kerner"], E2=r["E"])
