"""Stochastic resist model: exposure -> chemistry -> development.

Sources of randomness (all explicit, all seedable):
  1. photon shot noise        : absorbed photons per voxel ~ Poisson
  2. chemical / site disorder : PAG, quencher or metal-cluster counts per voxel
                                ~ Poisson (quenched disorder, fixed per sample)
  3. activation statistics    : activated sites ~ Binomial(site count, p)
Deterministic parts: secondary-electron blur, PEB reaction-diffusion,
Mack dissolution kinetics, development front by Fast Marching (scikit-fmm).

Units: lengths nm, dose mJ/cm^2, PEB time dimensionless (t = 1).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from .materials import HC_EV_NM, absorption_coefficient


@dataclass
class ResistModel:
    name: str = "EUV-CAR"
    chemistry: str = "CAR"          # 'CAR' (acid amplified) | 'MOR' (direct crosslink)
    tone: str = "positive"          # CAR: positive; MOR: negative
    n: complex = 0.975 + 0.0042j    # complex index at exposure wavelength
    quantum_yield: float = 1.0      # activations per absorbed photon (EUV: SE cascade)
    blur_nm: float = 1.5            # secondary-electron blur (Gaussian sigma)
    site_density: float = 0.12      # PAG or metal-cluster sites per nm^3
    quencher_density: float = 0.03  # base quencher per nm^3 (CAR only)
    diffusion_length: float = 4.0   # acid diffusion sigma in PEB (CAR) / aggregation (MOR)
    amplification: float = 4.0      # CAR: k_amp * t_PEB (per normalised acid)
    crosslink_gain: float = 3.0     # MOR: activations needed ~ sites/gain
    quench_rate: float = 50.0       # acid-base neutralisation (dimensionless)
    peb_mode: str = "fast"          # 'fast' (Gaussian) | 'rd' (explicit reaction-diffusion)
    # Mack dissolution model (nm/s), inhibitor variable m in [0,1]
    rmax: float = 100.0
    rmin: float = 0.01
    mack_n: float = 8.0
    m_th: float = 0.5
    dev_time: float = 30.0          # s
    # Dill ABC bleaching (chemistry='DNQ'): alpha = A*M + B ; dM/dE = -C*I*M
    dill_A: float = 0.8e-3          # 1/nm   (bleachable absorption)
    dill_B: float = 0.05e-3         # 1/nm   (non-bleachable)
    dill_C: float = 0.015           # cm^2/mJ


# Ready-made presets (illustrative numbers, tune/calibrate before trusting).
PRESETS = {
    "EUV-CAR": ResistModel(),
    "EUV-MOR": ResistModel(name="EUV-MOR", chemistry="MOR", tone="negative",
                           n=0.94 + 0.019j, quantum_yield=1.5, blur_nm=1.0,
                           site_density=0.25, quencher_density=0.0,
                           diffusion_length=2.0, crosslink_gain=4.0,
                           rmax=50.0, mack_n=10.0, m_th=0.3),
    "ArF-CAR": ResistModel(name="ArF-CAR", n=1.70 + 0.015j, quantum_yield=0.3,
                           blur_nm=0.0, site_density=0.05, quencher_density=0.01,
                           diffusion_length=8.0, amplification=4.0),
    "iline-DNQ": ResistModel(name="iline-DNQ", chemistry="DNQ", tone="positive",
                             n=1.70 + 0.020j, blur_nm=0.0, site_density=0.3,
                             quencher_density=0.0, diffusion_length=40.0,  # PEB smoothing
                             rmax=200.0, rmin=0.3, mack_n=5.0, m_th=0.4, dev_time=60.0,
                             dill_A=0.8e-3, dill_B=0.05e-3, dill_C=0.015),
}


def preset(name: str, **overrides) -> ResistModel:
    return replace(PRESETS[name], **overrides)


# ------------------------------------------------------------------ helpers
def masked_gaussian(field, mask, sigma_vox, mode=("wrap", "wrap", "nearest")):
    """Gaussian smoothing confined to `mask` (normalised convolution => no-flux,
    mass is kept inside the resist instead of leaking into air/substrate)."""
    if np.all(np.asarray(sigma_vox) == 0):
        return field * mask
    m = mask.astype(float)
    num = ndimage.gaussian_filter(field * m, sigma_vox, mode=list(mode))
    den = ndimage.gaussian_filter(m, sigma_vox, mode=list(mode))
    return np.where(mask, num / np.maximum(den, 1e-12), 0.0)


def photons_per_nm2(dose_mj_cm2: float, wavelength_nm: float) -> float:
    e_photon_J = HC_EV_NM / wavelength_nm * 1.602176634e-19
    return dose_mj_cm2 * 1e-3 / e_photon_J / 1e14


# ------------------------------------------------------------------ steps
def expose(I3, mask, grid, model: ResistModel, dose, wavelength, rng):
    """Absorbed photons per voxel (Poisson) from the relative intensity I3."""
    alpha = absorption_coefficient(model.n, wavelength)       # 1/nm
    fluence = photons_per_nm2(dose, wavelength) * grid.dx ** 2
    mean_abs = fluence * alpha * grid.dz * I3 * mask
    return rng.poisson(mean_abs).astype(float), mean_abs


def generate_sites(mask, grid, model, rng):
    lam = model.site_density * grid.voxel_volume
    sites = rng.poisson(lam, size=mask.shape) * mask
    quench = rng.poisson(model.quencher_density * grid.voxel_volume, size=mask.shape) * mask
    return sites.astype(float), quench.astype(float), lam


def activate(photons, sites, lam, mask, grid, model, rng):
    """Secondary-electron blur + Binomial activation of available sites."""
    sig = (model.blur_nm / grid.dx, model.blur_nm / grid.dx, model.blur_nm / grid.dz)
    A = masked_gaussian(photons * model.quantum_yield, mask, sig)
    if model.chemistry == "MOR":
        A = A * model.crosslink_gain
    p = 1.0 - np.exp(-A / max(lam, 1e-12))
    return rng.binomial(sites.astype(np.int64), np.clip(p, 0, 1)).astype(float)


def peb_fast(acid, quench, mask, grid, model, lam):
    sig = (model.diffusion_length / grid.dx, model.diffusion_length / grid.dx,
           model.diffusion_length / grid.dz)
    a = masked_gaussian(acid, mask, sig) / lam
    q = masked_gaussian(quench, mask, sig) / lam
    a_eff = np.clip(a - q, 0, None)
    return np.where(mask, np.exp(-model.amplification * a_eff), 1.0)


def peb_reaction_diffusion(acid, quench, mask, grid, model, lam, max_steps=4000):
    """Explicit FD:  da/dt = D lap a - kq a q ;  dq/dt = D lap q - kq a q ;
    dm/dt = -k_amp a m.  No-flux at resist boundaries, periodic laterally."""
    a = acid / lam
    q = quench / lam
    m = np.ones_like(a)
    D = model.diffusion_length ** 2 / 2.0         # so that sqrt(2 D t) = L at t = 1
    h2 = min(grid.dx, grid.dz) ** 2
    dt = min(0.9 * h2 / (6 * D), 0.2 / model.quench_rate, 0.05 / max(model.amplification, 1e-9))
    nsteps = int(np.ceil(1.0 / dt))
    if nsteps > max_steps:
        nsteps = max_steps
        dt = 1.0 / nsteps
    mk = mask.astype(float)
    links = []
    for ax, h in ((0, grid.dx), (1, grid.dx), (2, grid.dz)):
        for s in (1, -1):
            l = mk * np.roll(mk, s, axis=ax)
            if ax == 2:
                if s == 1:
                    l[:, :, 0] = 0
                else:
                    l[:, :, -1] = 0
            links.append((ax, s, l / h ** 2))

    def lap(u):
        out = np.zeros_like(u)
        for ax, s, l in links:
            out += l * (np.roll(u, s, axis=ax) - u)
        return out

    for _ in range(nsteps):
        r = model.quench_rate * a * q
        a, q, m = (a + dt * (D * lap(a) - r),
                   q + dt * (D * lap(q) - r),
                   m * np.exp(-dt * model.amplification * a))
        np.clip(a, 0, None, out=a)
        np.clip(q, 0, None, out=q)
    return np.where(mask, m, 1.0)


def mor_crosslink(activated, mask, grid, model, lam):
    sig = (model.diffusion_length / grid.dx,) * 2 + (model.diffusion_length / grid.dz,)
    x = masked_gaussian(activated, mask, sig) / lam
    return np.where(mask, np.clip(x, 0, 1), 0.0)


def dill_exposure(I_rel, mask, grid, model, dose, n_steps=40):
    """Dill ABC exposure with bleaching (thick i-line / g-line DNQ resists).

    I_rel : intensity *without* bleachable absorption (aerial x standing wave,
            film computed with k from B only).
    Light reaching depth z is attenuated by exp(-int_top^z A*M dz'); as M
    bleaches the film becomes transparent, which is why 5-20 um DNQ films can
    be exposed at all. Column-wise (vertical) integration, lateral = aerial."""
    M = mask.astype(float)
    dE = dose / n_steps
    for _ in range(n_steps):
        a = model.dill_A * M * mask * grid.dz
        # cumulative absorption from the top of the column down to each voxel
        above = np.cumsum(a[:, :, ::-1], axis=2)[:, :, ::-1] - 0.5 * a
        I = I_rel * np.exp(-above)
        M = M * np.exp(-model.dill_C * I * dE)
    sig = (model.diffusion_length / grid.dx,) * 2 + (model.diffusion_length / grid.dz,)
    M = masked_gaussian(M, mask, sig)      # PEB smoothing of standing waves
    return np.where(mask, M, 1.0)


def mack_rate(m, model):
    n = model.mack_n
    a = (n + 1) / (n - 1) * (1 - model.m_th) ** n
    u = (1 - m) ** n
    return model.rmax * (a + 1) * u / (a + u) + model.rmin


def develop(inhibitor, mask, substrate_mask, grid, model):
    """Development front by Fast Marching (scikit-fmm).

    Arrival time t(x) of the developer front solves |grad t| = 1/R(x) from the
    resist top surface; resist with t > dev_time remains. Dissolution has to
    *percolate* from the surface -- isolated soluble pockets stay buried.
    """
    import skfmm

    R = mack_rate(inhibitor, model)
    R = np.where(mask, R, model.rmax * 10)       # air: fast
    phi = np.where(mask, 1.0, -1.0)
    phi[substrate_mask] = 1.0
    phi = np.ma.MaskedArray(phi, substrate_mask)
    t = skfmm.travel_time(phi, R, dx=[grid.dx, grid.dx, grid.dz],
                          periodic=[True, True, False], order=1)
    t = np.ma.filled(t, np.inf)
    remaining = mask & (t > model.dev_time)
    return remaining, t
