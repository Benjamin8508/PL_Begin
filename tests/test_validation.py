"""Physics sanity checks. Run:  python -m pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semisim import formulation as fm, optics, thermomech as tm, topography  # noqa: E402


def test_open_frame_is_one():
    g = topography.Grid(64, 32, 1, 1.0, 1.0)
    mask = np.ones((g.nx, g.ny), complex)
    I = optics.aerial_image_stack(mask, g.dx, 13.5, 0.33, optics.source_points("conventional", 0.8),
                                  np.array([0.0, 50.0]))
    assert np.allclose(I, 1.0, atol=1e-10)


def test_three_beam_coherent_image():
    # pitch 64, binary 1:1 L/S, coherent; NA/lambda passes orders 0 and +-1 only:
    # E(x) = 1/2 - (2/pi) cos(2 pi (x - cd/2)/p) for dark lines centred at cd/2
    g = topography.Grid(64, 8, 1, 1.0, 1.0)
    mask = optics.line_space_mask(g, 64, 32)
    I = optics.aerial_image_stack(mask, g.dx, 13.5, 0.33, optics.source_points("coherent"),
                                  np.array([0.0]))[0, :, 0]
    E = 0.5 - (2 / np.pi) * np.cos(2 * np.pi * (g.x - 16) / 64)
    assert np.allclose(I, E ** 2, atol=2e-3)  # residual = pixelated (sampled) mask edges


def test_swing_period():
    n = 1.7 + 0.001j
    T = np.linspace(1000, 1400, 801)
    s = optics.swing_curve(T, n, 6.4 + 2.6j, 365.0)
    peaks = T[1:-1][(s[1:-1] > s[:-2]) & (s[1:-1] > s[2:])]
    assert abs(np.diff(peaks).mean() - 365 / (2 * 1.7)) < 3


def test_timoshenko():
    Si, Cu = tm.MaterialProps.lib("Si"), tm.MaterialProps.lib("Cu")
    r = tm.solve(tm.bilayer_strip(L=40e-3, t1=0.5e-3, t2=0.5e-3), T_ref=150, T_uniform=25)
    x, uy = r.warpage
    k = 2 * np.polyfit(x[x < 5e-3], uy[x < 5e-3], 2)[0]
    k_th = tm.timoshenko_curvature(Si.E, Si.nu, Si.cte, 0.5e-3, Cu.E, Cu.nu, Cu.cte, 0.5e-3, -125)
    assert abs(k / k_th - 1) < 0.02


def test_composite_limits():
    p0 = fm.filled_polymer(fm.EPOXY, fm.FUSED_SILICA, 0.0)
    assert abs(p0["E"] - fm.EPOXY.E) / fm.EPOXY.E < 1e-9
    p = fm.filled_polymer(fm.EPOXY, fm.FUSED_SILICA, 0.6)
    assert fm.FUSED_SILICA.cte < p["cte_kerner"] < fm.EPOXY.cte
    assert fm.EPOXY.E < p["E"] < fm.FUSED_SILICA.E
