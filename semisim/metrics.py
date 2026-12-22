"""Pattern metrology on simulated resist: CD, LER/LWR, PSD, stochastic defects."""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")


def footprint(remaining, substrate, top, grid, height_frac=0.5):
    """2D resist map at a fraction of the *local* resist thickness above the
    substrate (height_frac=0.05 -> scum/bridges at the bottom)."""
    z_cut = substrate + height_frac * (top - substrate)
    iz = np.clip(np.floor(z_cut / grid.dz).astype(int), 0, grid.nz - 1)
    ix, iy = np.indices(iz.shape)
    return remaining[ix, iy, iz]


def line_edges(fp, grid, pitch, n_lines, line_left=0.0, cd_design=None):
    """Left/right edge x-position of each line for every y row.

    Lines are searched in windows centred on the design line centres, so
    a missing line gives NaN (break) and a merged line is clipped (bridge
    detected separately). Returns arrays (n_lines, ny)."""
    cd_design = pitch / 2 if cd_design is None else cd_design
    x = grid.x
    L = np.full((n_lines, grid.ny), np.nan)
    R = np.full((n_lines, grid.ny), np.nan)
    for i in range(n_lines):
        c = line_left + i * pitch + cd_design / 2
        win = np.abs(((x - c + pitch / 2) % (grid.nx * grid.dx)) - pitch / 2) < pitch / 2
        idx = np.where(win)[0]
        xs = ((x[idx] - c + pitch / 2) % (grid.nx * grid.dx)) - pitch / 2  # relative to centre
        order = np.argsort(xs)
        idx, xs = idx[order], xs[order]
        col = fp[idx, :]                                    # (nwin, ny)
        centre = np.argmin(np.abs(xs))
        for j in range(grid.ny):
            if not col[centre, j]:
                continue
            k = centre
            while k > 0 and col[k - 1, j]:
                k -= 1
            l = centre
            while l < len(xs) - 1 and col[l + 1, j]:
                l += 1
            L[i, j] = xs[k] - grid.dx / 2 + c
            R[i, j] = xs[l] + grid.dx / 2 + c
    return L, R


def roughness(L, R):
    """3-sigma LER (per edge, mean-removed) and LWR, plus mean CD."""
    W = R - L
    def s3(a):
        a = a[:, np.all(np.isfinite(a), axis=0)] if a.ndim == 2 else a
        if a.size == 0:
            return np.nan
        return 3 * np.nanmean(np.nanstd(a, axis=1))
    ler = 0.5 * (s3(L) + s3(R))
    return dict(cd=float(np.nanmean(W)), ler3s=float(ler), lwr3s=float(s3(W)))


def edge_psd(L, dy):
    """Average one-sided PSD of line-edge deviation (nm^2 * nm) vs frequency."""
    good = L[:, np.all(np.isfinite(L), axis=0)]
    if good.shape[1] < 8:
        return None, None
    dev = good - good.mean(axis=1, keepdims=True)
    F = np.fft.rfft(dev, axis=1)
    n = dev.shape[1]
    psd = (np.abs(F) ** 2).mean(axis=0) * dy / n
    f = np.fft.rfftfreq(n, dy)
    return f[1:], psd[1:]


def defects(fp_bottom, grid, pitch, n_lines, cd_design, line_left=0.0):
    """Stochastic failure probabilities from the bottom footprint.

    break  : design line centre has no resist (line missing / pinched)
    bridge : design space centre still has resist at the bottom (scum/bridge)
    Probabilities are per (row, site): rows are statistically ~independent
    samples once spaced by more than the roughness correlation length."""
    x = grid.x
    def col(xc):
        return int(np.argmin(np.abs(((x - xc + grid.nx * grid.dx / 2) % (grid.nx * grid.dx))
                                    - grid.nx * grid.dx / 2)))
    lines = [col(line_left + i * pitch + cd_design / 2) for i in range(n_lines)]
    spaces = [col(line_left + i * pitch + cd_design + (pitch - cd_design) / 2) for i in range(n_lines)]
    p_break = float(np.mean(~fp_bottom[lines, :]))
    p_bridge = float(np.mean(fp_bottom[spaces, :]))
    return dict(p_break=p_break, p_bridge=p_bridge)


def site_margins(tdev, substrate, top, grid, pitch, n_lines, cd_design, dev_time,
                 height_frac=0.05, line_left=0.0):
    """Continuous per-site failure margins from development arrival times.

    The development front arrival time t(x) is a first-passage time through
    the random dissolution-rate medium. At the same sites `defects()` uses:

        bridge  g = ln(t_space / t_dev)   (fails if the bottom is reached too late)
        break   g = ln(t_dev / t_line)    (fails if the line bottom is reached in time)

    failure  <=>  g > 0, exactly matching p_bridge / p_break. g is a continuous
    'distance to failure', so its distribution tail can be extrapolated far
    below the 1/N resolution of counting failures. Returns arrays (n_lines, ny)."""
    z_cut = substrate + height_frac * (top - substrate)
    iz = np.clip(np.floor(z_cut / grid.dz).astype(int), 0, grid.nz - 1)
    x = grid.x
    Lx = grid.nx * grid.dx

    def col(xc):
        return int(np.argmin(np.abs(((x - xc + Lx / 2) % Lx) - Lx / 2)))

    lines = [col(line_left + i * pitch + cd_design / 2) for i in range(n_lines)]
    spaces = [col(line_left + i * pitch + cd_design + (pitch - cd_design) / 2) for i in range(n_lines)]
    iy = np.arange(grid.ny)
    with np.errstate(divide="ignore"):
        t_sp = np.array([tdev[c, iy, iz[c, iy]] for c in spaces])
        t_ln = np.array([tdev[c, iy, iz[c, iy]] for c in lines])
        g_bridge = np.log(t_sp / dev_time)
        g_break = np.log(dev_time / t_ln)
    return dict(bridge=g_bridge, brk=g_break)
