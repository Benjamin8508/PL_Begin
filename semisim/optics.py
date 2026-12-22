"""Scalar partially-coherent imaging (Abbe) + thin-film standing waves.

Model (separable "thin-mask / local film" approximation):

    I(x, y, z) = I_aerial(x, y; defocus(z)) * F(z | local film stack at x, y)

* I_aerial : Abbe sum over source points, pupil with defocus phase, normalised
  so a clear mask gives 1.
* F        : normal-incidence field intensity inside an absorbing film on a
  reflective substrate (Fabry-Perot). Uses the *local* resist thickness, so
  over topography the swing curve / reflective-notching effects appear.

Limitations (honest list): scalar (no polarisation, fine for NA <~ 0.6),
thin mask (no EUV mask-3D shadowing), no lateral scattering from substrate
topography sidewalls. Good enough for trends; not a replacement for rigorous
EM (use RCWA/FDTD, e.g. `torcwa`, `meep`, for that).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- masks
def line_space_mask(grid, pitch: float, cd: float, tone: str = "dark_line",
                    att_transmission: float = 0.0, phase_deg: float = 0.0) -> np.ndarray:
    """1D L/S mask (lines along y) as complex transmission, wafer-scale dims.

    tone='dark_line': chrome lines (resist lines for positive tone).
    att_transmission / phase_deg: attenuated PSM absorber (e.g. 0.06, 180).
    """
    x = grid.x
    in_line = (np.mod(x, pitch) < cd)
    absorber = np.sqrt(att_transmission) * np.exp(1j * np.deg2rad(phase_deg))
    if tone == "dark_line":
        t = np.where(in_line, absorber, 1.0)
    else:
        t = np.where(in_line, 1.0, absorber)
    return np.broadcast_to(t[:, None], (grid.nx, grid.ny)).astype(complex).copy()


def contact_mask(grid, pitch: float, size: float) -> np.ndarray:
    x, y = grid.x, grid.y
    ix = np.mod(x, pitch) < size
    iy = np.mod(y, pitch) < size
    return (ix[:, None] & iy[None, :]).astype(complex)


# ------------------------------------------------------------------- illumination
def source_points(kind: str = "conventional", sigma: float = 0.8,
                  sigma_in: float = 0.5, n: int = 15, pole_angle_deg: float = 30.0):
    """Source points (sx, sy) in units of NA/lambda, sampled on an n x n grid."""
    s = np.linspace(-1, 1, n)
    SX, SY = np.meshgrid(s, s, indexing="ij")
    R = np.hypot(SX, SY)
    TH = np.degrees(np.arctan2(SY, SX))
    if kind == "coherent":
        return np.array([[0.0, 0.0]])
    if kind == "conventional":
        keep = R <= sigma
    elif kind == "annular":
        keep = (R <= sigma) & (R >= sigma_in)
    elif kind == "dipole_x":  # poles on the x axis: best for lines along y
        ang = np.minimum(np.abs(TH), 180 - np.abs(TH))
        keep = (R <= sigma) & (R >= sigma_in) & (ang <= pole_angle_deg / 2)
    elif kind == "quasar":
        ang = np.abs(((TH - 45) % 90) - 45)
        keep = (R <= sigma) & (R >= sigma_in) & (ang <= pole_angle_deg / 2)
    else:
        raise ValueError(kind)
    pts = np.stack([SX[keep], SY[keep]], axis=1)
    if len(pts) == 0:
        raise ValueError("no source points; increase n")
    return pts


# ------------------------------------------------------------------- Abbe imaging
def aerial_image_stack(mask: np.ndarray, dx: float, wavelength: float, NA: float,
                       src: np.ndarray, defocus: np.ndarray, n_medium: float = 1.0,
                       aberration=None) -> np.ndarray:
    """Abbe imaging. Returns I[k, ix, iy] for each defocus[k] (nm, in medium)."""
    nx, ny = mask.shape
    fx = np.fft.fftfreq(nx, dx)
    fy = np.fft.fftfreq(ny, dx)
    FX, FY = np.meshgrid(fx, fy, indexing="ij")
    M = np.fft.fft2(mask)
    fc = NA / wavelength
    kz0 = n_medium / wavelength
    out = np.zeros((len(defocus), nx, ny))
    for sx, sy in src:
        gx, gy = FX + sx * fc, FY + sy * fc
        g2 = gx ** 2 + gy ** 2
        pupil = (g2 <= fc ** 2).astype(complex)
        kz = np.sqrt(np.maximum(kz0 ** 2 - g2, 0.0))
        if aberration is not None:
            pupil = pupil * np.exp(2j * np.pi * aberration(gx / fc, gy / fc) / wavelength)
        Mp = M * pupil
        for k, d in enumerate(defocus):
            E = np.fft.ifft2(Mp * np.exp(2j * np.pi * d * (kz - kz0)))
            out[k] += np.abs(E) ** 2
    return out / len(src)


def image_contrast(I):
    return float((I.max() - I.min()) / (I.max() + I.min()))


# ------------------------------------------------------------------ film optics
def film_intensity(depth: np.ndarray, thickness: np.ndarray, n_film: complex,
                   n_sub: complex, wavelength: float, n_amb: complex = 1.0) -> np.ndarray:
    """Relative absorbed-intensity factor n*|E|^2 at `depth` below the film top.

    Normal-incidence Airy formula for ambient / absorbing film / substrate.
    Arrays broadcast; thickness is the *local* film thickness (topography!).
    """
    r12 = (n_amb - n_film) / (n_amb + n_film)
    t12 = 2 * n_amb / (n_amb + n_film)
    r23 = (n_film - n_sub) / (n_film + n_sub)
    beta = 2 * np.pi * n_film / wavelength
    num = np.exp(1j * beta * depth) + r23 * np.exp(1j * beta * (2 * thickness - depth))
    den = 1 + r12 * r23 * np.exp(2j * beta * thickness)
    E = t12 * num / den
    return (n_film.real / np.real(n_amb)) * np.abs(E) ** 2


def swing_curve(thicknesses, n_film, n_sub, wavelength, n_amb=1.0, nz=200):
    """Fraction of incident light absorbed in the film vs thickness."""
    alpha = 4 * np.pi * np.imag(n_film) / wavelength
    out = []
    for T in np.atleast_1d(thicknesses):
        z = np.linspace(0, T, nz)
        f = film_intensity(z, T, n_film, n_sub, wavelength, n_amb)
        out.append(np.trapezoid(alpha * f, z))
    return np.array(out)


# ------------------------------------------------------------ 3D intensity in resist
def intensity_in_resist(grid, aerial: np.ndarray, defocus_samples: np.ndarray,
                        substrate: np.ndarray, top: np.ndarray, z_focus: float,
                        n_resist: complex, n_sub: complex | np.ndarray, wavelength: float,
                        n_amb: complex = 1.0) -> np.ndarray:
    """Combine aerial-image stack and local film optics into I(x, y, z)."""
    z = grid.z[None, None, :]
    # defocus at every voxel, linear interpolation in the image stack
    d = np.clip(z - z_focus, defocus_samples[0], defocus_samples[-1])
    d = np.broadcast_to(d, (grid.nx, grid.ny, grid.nz))
    k = np.interp(d, defocus_samples, np.arange(len(defocus_samples)))
    k0 = np.clip(np.floor(k).astype(int), 0, len(defocus_samples) - 2)
    w = k - k0
    ix = np.arange(grid.nx)[:, None, None]
    iy = np.arange(grid.ny)[None, :, None]
    Ia = (1 - w) * aerial[k0, ix, iy] + w * aerial[k0 + 1, ix, iy]

    thickness = (top - substrate)[..., None]
    depth = top[..., None] - z
    nsub = n_sub[..., None] if np.ndim(n_sub) == 2 else n_sub
    F = film_intensity(np.clip(depth, 0, None), thickness, n_resist, nsub, wavelength, n_amb)
    return Ia * F
