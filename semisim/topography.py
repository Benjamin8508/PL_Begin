"""Substrate topography and resist spin-coat model.

All lengths in nm. Arrays are indexed [ix, iy] (lateral) and [ix, iy, iz] (3D).
Lines of the mask run along y; the topography step (if any) varies along y,
so every line crosses the step -- the classic "line over step" test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    dx: float  # lateral pixel (nm)
    dz: float  # vertical voxel (nm)

    @property
    def x(self):
        return (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y(self):
        return (np.arange(self.ny) + 0.5) * self.dx

    @property
    def z(self):
        return (np.arange(self.nz) + 0.5) * self.dz

    @property
    def voxel_volume(self):
        return self.dx * self.dx * self.dz


def flat(grid: Grid, base: float = 0.0) -> np.ndarray:
    return np.full((grid.nx, grid.ny), base, dtype=float)


def step(grid: Grid, height: float, y0: float | None = None,
         sidewall_angle_deg: float = 90.0, base: float = 0.0) -> np.ndarray:
    """Step of `height` rising along +y at y0 (periodic domain: it also
    steps down at the boundary, which is why y0 defaults to the middle)."""
    y = grid.y
    y0 = grid.ny * grid.dx / 2 if y0 is None else y0
    if sidewall_angle_deg >= 89.9:
        prof = np.where(y >= y0, height, 0.0)
    else:
        run = height / np.tan(np.deg2rad(sidewall_angle_deg))
        prof = np.clip((y - y0 + run / 2) / run, 0, 1) * height
    return base + np.broadcast_to(prof, (grid.nx, grid.ny)).copy()


def trench(grid: Grid, depth: float, width: float, y0: float | None = None,
           base: float | None = None) -> np.ndarray:
    """Trench of `depth` and `width` (along y), centred at y0."""
    y = grid.y
    y0 = grid.ny * grid.dx / 2 if y0 is None else y0
    base = depth if base is None else base
    prof = np.where(np.abs(y - y0) <= width / 2, base - depth, base)
    return np.broadcast_to(prof, (grid.nx, grid.ny)).copy()


def spin_coat(substrate: np.ndarray, mean_thickness: float,
              planarization_length: float, dx: float) -> np.ndarray:
    """Resist top surface after spin coat + bake.

    Linear planarization model: the free surface follows the substrate
    low-pass filtered with a Gaussian of width `planarization_length`
    (L -> 0: conformal coat; L -> inf: perfectly planar). Volume is
    conserved because the periodic Gaussian filter preserves the mean.
    Degree of planarization DOP = 1 - (surface step)/(substrate step).
    """
    smooth = ndimage.gaussian_filter(substrate, planarization_length / dx, mode="wrap")
    return smooth + mean_thickness


def resist_mask(grid: Grid, substrate: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Boolean 3D occupancy: True where resist exists."""
    z = grid.z[None, None, :]
    return (z >= substrate[..., None]) & (z < top[..., None])


def degree_of_planarization(substrate, top):
    ds = substrate.max() - substrate.min()
    return float("nan") if ds == 0 else 1 - (top.max() - top.min()) / ds
