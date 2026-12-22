"""End-to-end patterning simulation over topography."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import metrics, optics, resist, topography
from .materials import nk
from .resist import ResistModel


@dataclass
class PatterningConfig:
    # exposure tool
    wavelength: float = 13.5
    NA: float = 0.33
    source: str = "dipole_x"
    sigma: float = 0.9
    sigma_in: float = 0.6
    src_n: int = 15
    focus: float = 0.0              # focal plane, nm above mean resist mid-height
    dose: float = 40.0              # mJ/cm^2
    # layout: L/S, lines along y
    pitch: float = 32.0
    cd_mask: float = 16.0
    n_lines: int = 4
    length_y: float = 128.0
    mask_att: float = 0.0           # attenuated-PSM transmission (0 = binary)
    mask_phase: float = 0.0
    # grid
    dx: float = 1.0
    dz: float = 1.0
    # stack
    resist: ResistModel = field(default_factory=ResistModel)
    thickness: float = 30.0         # mean resist thickness
    planarization_length: float = 50.0
    topo: str = "flat"              # 'flat' | 'step' | 'trench'
    topo_height: float = 0.0
    topo_width: float = 0.0         # trench width
    sidewall_angle: float = 90.0
    substrate_low: str = "Si"       # optical material of low substrate
    substrate_high: str = "Si"      # optical material on raised topography (e.g. 'Cu')
    seed: int = 0


def build_stack(cfg: PatterningConfig):
    nx = int(round(cfg.n_lines * cfg.pitch / cfg.dx))
    ny = int(round(cfg.length_y / cfg.dx))
    zmax = cfg.topo_height + cfg.thickness * 1.6 + 4 * cfg.dz
    grid = topography.Grid(nx, ny, int(np.ceil(zmax / cfg.dz)), cfg.dx, cfg.dz)
    if cfg.topo == "flat":
        sub = topography.flat(grid)
    elif cfg.topo == "step":
        sub = topography.step(grid, cfg.topo_height, sidewall_angle_deg=cfg.sidewall_angle)
    elif cfg.topo == "trench":
        sub = topography.trench(grid, cfg.topo_height, cfg.topo_width)
    else:
        raise ValueError(cfg.topo)
    top = topography.spin_coat(sub, cfg.thickness, cfg.planarization_length, cfg.dx)
    return grid, sub, top


def run(cfg: PatterningConfig, keep_fields: bool = True, aerial_cache=None):
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    m = cfg.resist
    grid, sub, top = build_stack(cfg)
    mask3 = topography.resist_mask(grid, sub, top)
    sub_mask = grid.z[None, None, :] < sub[..., None]

    # --- optics -----------------------------------------------------------
    n_res = m.n
    if m.chemistry == "DNQ":   # bleachable part handled by Dill integration below
        n_res = complex(m.n.real, m.dill_B * cfg.wavelength / (4 * np.pi))
    n_sub = np.where(sub > sub.min() + 1e-9, nk(cfg.substrate_high, cfg.wavelength),
                     nk(cfg.substrate_low, cfg.wavelength))
    mid = 0.5 * (sub + top).mean()
    z_focus = mid + cfg.focus
    defoc = np.linspace(grid.z[0] - z_focus, grid.z[-1] - z_focus, 9) / n_res.real
    if aerial_cache is None:
        mtone = "dark_line" if m.tone == "positive" else "bright_line"
        mask2 = optics.line_space_mask(grid, cfg.pitch, cfg.cd_mask, tone=mtone,
                                       att_transmission=cfg.mask_att, phase_deg=cfg.mask_phase)
        src = optics.source_points(cfg.source, cfg.sigma, cfg.sigma_in, cfg.src_n)
        aerial = optics.aerial_image_stack(mask2, cfg.dx, cfg.wavelength, cfg.NA, src, defoc,
                                           n_medium=n_res.real)
    else:
        aerial = aerial_cache
    I3 = optics.intensity_in_resist(grid, aerial, defoc * n_res.real, sub, top, z_focus,
                                    n_res, n_sub, cfg.wavelength)
    I3 = I3 * mask3

    # --- exposure + chemistry ----------------------------------------------
    photons, mean_abs = resist.expose(I3, mask3, grid, m, cfg.dose, cfg.wavelength, rng)
    sites, quench, lam = resist.generate_sites(mask3, grid, m, rng)
    if m.chemistry == "CAR":
        acid = resist.activate(photons, sites, lam, mask3, grid, m, rng)
        if m.peb_mode == "rd":
            inhib = resist.peb_reaction_diffusion(acid, quench, mask3, grid, m, lam)
        else:
            inhib = resist.peb_fast(acid, quench, mask3, grid, m, lam)
    elif m.chemistry == "MOR":
        act = resist.activate(photons, sites, lam, mask3, grid, m, rng)
        inhib = resist.mor_crosslink(act, mask3, grid, m, lam)
    elif m.chemistry == "DNQ":
        inhib = resist.dill_exposure(I3, mask3, grid, m, cfg.dose)
    else:
        raise ValueError(m.chemistry)

    # --- development -------------------------------------------------------
    remaining, tdev = resist.develop(inhib, mask3, sub_mask, grid, m)

    # --- metrology ---------------------------------------------------------
    cd_design = cfg.cd_mask
    fp_mid = metrics.footprint(remaining, sub, top, grid, 0.5)
    fp_bot = metrics.footprint(remaining, sub, top, grid, 0.05)
    L, R = metrics.line_edges(fp_mid, grid, cfg.pitch, cfg.n_lines, 0.0, cd_design)
    out = dict(cfg=cfg, grid=grid, substrate=sub, top=top, aerial=aerial, defocus=defoc,
               **metrics.roughness(L, R),
               **metrics.defects(fp_bot, grid, cfg.pitch, cfg.n_lines, cd_design),
               L=L, R=R, fp_mid=fp_mid, fp_bot=fp_bot,
               margins=metrics.site_margins(tdev, sub, top, grid, cfg.pitch, cfg.n_lines,
                                            cd_design, m.dev_time),
               absorbed_photons_per_nm3=float(photons[mask3].mean() / grid.voxel_volume),
               runtime_s=time.time() - t0)
    if keep_fields:
        out.update(I3=I3, inhibitor=inhib, remaining=remaining, mask3=mask3, tdev=tdev)
    return out
