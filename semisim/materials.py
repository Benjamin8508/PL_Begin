"""Material data.

Optical constants
-----------------
* EUV (13.5 nm): computed from composition + density with `xraydb`
  (Chantler tables) when available -- e.g. `euv_nk("C10H14O2", 1.2)`.
* DUV / i-line: small built-in table of representative values.
All values are illustrative defaults; override them with your own data.

Package materials (SI units) for thermomech: E [Pa], nu, CTE [1/K], k [W/m/K].
"""
from __future__ import annotations

import warnings

import numpy as np

HC_EV_NM = 1239.841984  # photon energy (eV) * wavelength (nm)


def euv_nk(formula: str, density: float, wavelength_nm: float = 13.5) -> complex:
    """Complex refractive index n + ik from composition via xraydb."""
    import xraydb

    energy = HC_EV_NM / wavelength_nm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        delta, beta, _ = xraydb.xray_delta_beta(formula, density, energy)
    return complex(1 - delta, beta)


def absorption_coefficient(n: complex, wavelength_nm: float) -> float:
    """Intensity absorption coefficient alpha (1/nm) = 4 pi k / lambda."""
    return 4 * np.pi * n.imag / wavelength_nm


# Representative optical constants n + ik at common exposure wavelengths.
NK_TABLE = {
    13.5: {
        "vacuum": 1 + 0j,
        "CAR": 0.975 + 0.0042j,      # alpha ~ 3.9 /um (polymer, ~1.2 g/cc)
        "MOR": 0.94 + 0.019j,        # alpha ~ 18 /um (Sn-oxo resist)
        "Si": 1.0035 + 0.0015j,
        "SiO2": 0.978 + 0.0108j,
        "Cu": 0.95 + 0.061j,
    },
    193.0: {
        "vacuum": 1 + 0j,
        "CAR": 1.70 + 0.015j,
        "Si": 0.88 + 2.78j,
        "SiO2": 1.56 + 0j,
        "BARC": 1.80 + 0.40j,
        "Cu": 0.96 + 1.37j,
    },
    365.0: {
        "vacuum": 1 + 0j,
        "PI": 1.70 + 0.010j,        # photo-definable polyimide (RDL dielectric)
        "DNQ": 1.70 + 0.020j,       # i-line novolac positive resist
        "Si": 6.41 + 2.66j,
        "Cu": 1.27 + 1.95j,
        "SiO2": 1.47 + 0j,
    },
}


def nk(material: str, wavelength_nm: float) -> complex:
    table = NK_TABLE[min(NK_TABLE, key=lambda w: abs(w - wavelength_nm))]
    return table[material]


# Package materials for thermo-mechanical FEM (SI units).
PACKAGE_MATERIALS = {
    #            E (Pa)   nu    CTE (1/K)  k (W/m/K)
    "Si":        (130e9, 0.28, 2.6e-6, 150.0),
    "Cu":        (117e9, 0.34, 17.0e-6, 390.0),
    "underfill": (9e9,   0.30, 30e-6,   0.6),
    "mold":      (22e9,  0.30, 9e-6,    0.9),
    "substrate": (25e9,  0.30, 15e-6,   0.6),   # organic laminate (in-plane CTE)
    "bump_layer": (20e9, 0.32, 24e-6,   15.0),  # homogenised Cu bumps + underfill
    "glass":     (73e9,  0.22, 3.3e-6,  1.1),   # glass core substrate
    "TIM":       (0.5e9, 0.35, 100e-6,  5.0),
    "lid":       (117e9, 0.34, 17.0e-6, 390.0),
}
