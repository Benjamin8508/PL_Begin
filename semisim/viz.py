"""Matplotlib helpers with a consistent, colour-blind-checked palette."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0",
                                                      "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#257de0", "#efefef", "#f47230", "#9c3a0c"])
RESIST, SUBSTRATE, AIR = "#f2a600", "#9c9c9c", "#ffffff"


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "lines.markersize": 5, "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=SERIES),
        "font.family": ["DejaVu Sans"],
    })


def cross_section(ax, res, iy=None, ix=None, title=""):
    """x-z (or y-z) cut through the 3D result: substrate / resist / air."""
    g = res["grid"]
    rem, mask3 = res["remaining"], res["mask3"]
    sub = res["substrate"]
    if ix is None:
        iy = g.ny // 2 if iy is None else iy
        r, m, s, h = rem[:, iy, :], mask3[:, iy, :], sub[:, iy], g.x
        xl = "x (nm)"
    else:
        r, m, s, h = rem[ix, :, :], mask3[ix, :, :], sub[ix, :], g.y
        xl = "y (nm)"
    img = np.zeros(r.shape + (3,))
    img[:] = matplotlib.colors.to_rgb(AIR)
    zz = g.z[None, :]
    img[zz < s[:, None]] = matplotlib.colors.to_rgb(SUBSTRATE)
    img[m & ~r] = matplotlib.colors.to_rgb("#fde7b0")   # dissolved resist (ghost)
    img[r] = matplotlib.colors.to_rgb(RESIST)
    ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", aspect="auto",
              extent=[h[0] - g.dx / 2, h[-1] + g.dx / 2, 0, g.nz * g.dz], interpolation="nearest")
    ax.set_xlabel(xl)
    ax.set_ylabel("z (nm)")
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left", fontsize=9)


def topview(ax, fp, g, title=""):
    ax.imshow(fp.T, origin="lower", cmap=LinearSegmentedColormap.from_list("r", [AIR, RESIST]),
              extent=[0, g.nx * g.dx, 0, g.ny * g.dx], interpolation="nearest", aspect="equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left", fontsize=9)


def field_map(ax, pkg, cells, key, scale=1.0, cmap=None, label="", sym=False, um=True):
    f = cells[key] * scale
    s = 1e3 if um else 1.0
    vmax = np.nanmax(np.abs(f)) if sym else None
    im = ax.pcolormesh(pkg.xs * s, pkg.ys * s, f.T, cmap=cmap or (DIV if sym else SEQ),
                       vmin=-vmax if sym else None, vmax=vmax, shading="flat")
    for b in pkg.blocks:
        ax.plot(np.array([b.x0, b.x1, b.x1, b.x0, b.x0]) * s,
                np.array([b.y0, b.y0, b.y1, b.y1, b.y0]) * s, color="#191919", lw=0.5)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label)
    return im
