"""2D plane-strain thermo-mechanical FEM for package cross-sections (scikit-fem).

Workflow
  1. steady heat conduction: div(k grad T) + q = 0, convective (Robin) top/bottom
  2. thermoelasticity       : div sigma = 0, sigma = C:(eps - eps_th I)
     with eps_th(T) = integral_{T_ref}^{T} alpha(T') dT'  (bilinear alpha around Tg)
     T_ref = stress-free temperature (e.g. underfill / mold cure temperature)
Outputs warpage of the bottom surface, von Mises, sigma_zz, interfacial
peel (sigma_yy) and shear (sigma_xy).

Half model, symmetry plane at x = 0. SI units (m, Pa, K, W).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .materials import PACKAGE_MATERIALS


@dataclass
class MaterialProps:
    E: float
    nu: float
    cte: float
    k: float
    Tg: float | None = None     # degC
    cte2: float | None = None   # CTE above Tg
    E2: float | None = None     # modulus above Tg (used if T_eval > Tg)

    @classmethod
    def lib(cls, name):
        E, nu, a, k = PACKAGE_MATERIALS[name]
        return cls(E, nu, a, k)


@dataclass
class Block:
    name: str
    mat: MaterialProps
    x0: float
    x1: float
    y0: float
    y1: float
    heat: float = 0.0            # W/m^3


@dataclass
class Package:
    blocks: list[Block]
    xs: np.ndarray               # mesh x-coordinates (aligned with block edges)
    ys: np.ndarray

    def field(self, x, y, getter):
        out = np.zeros_like(x, dtype=float)
        for b in self.blocks:
            sel = (x >= b.x0) & (x <= b.x1) & (y >= b.y0) & (y <= b.y1)
            out = np.where(sel, getter(b), out)
        return out


def _axis(breaks, h):
    """Node coordinates through `breaks`; h is a float or a per-segment list."""
    hs = h if np.ndim(h) else [h] * (len(breaks) - 1)
    pts = [breaks[0]]
    for a, b, h in zip(breaks[:-1], breaks[1:], hs):
        n = max(2, int(np.ceil((b - a) / h)))
        pts.extend(np.linspace(a, b, n + 1)[1:])
    return np.array(pts)


def flip_chip_package(die_w=10e-3, die_t=0.3e-3, sub_w=16e-3, sub_t=0.4e-3,
                      bump_t=0.06e-3, mold_cap=0.0, mats=None, power_W_per_m=0.0,
                      h=0.1e-3):
    """Half cross-section of a molded flip-chip package (x >= 0).

    mats: dict overriding any of 'substrate', 'bump_layer', 'die', 'mold'
    power_W_per_m: die heat per unit out-of-plane depth (full die)."""
    m = {"substrate": MaterialProps.lib("substrate"),
         "bump_layer": MaterialProps.lib("bump_layer"),
         "die": MaterialProps.lib("Si"),
         "mold": MaterialProps.lib("mold")}
    if mats:
        m.update(mats)
    hw, sw = die_w / 2, sub_w / 2
    y1, y2, y3 = sub_t, sub_t + bump_t, sub_t + bump_t + die_t
    y4 = y3 + mold_cap
    q = power_W_per_m / (die_w * die_t) if power_W_per_m else 0.0
    blocks = [
        Block("substrate", m["substrate"], 0, sw, 0, y1),
        Block("bump_layer", m["bump_layer"], 0, hw, y1, y2),
        Block("die", m["die"], 0, hw, y2, y3, heat=q),
        Block("mold", m["mold"], hw, sw, y1, y3),
    ]
    if mold_cap > 0:
        blocks.append(Block("mold", m["mold"], 0, sw, y3, y4))
    ybr = [0, y1, y2, y3] + ([y4] if mold_cap > 0 else [])
    hf = h / 5                                    # refine around the die edge (stress singularity)
    xs = _axis([0, hw - 0.5e-3, hw, hw + 0.5e-3, sw], [h, hf, hf, h])
    ys = _axis(ybr, min(h / 4, bump_t / 4))
    return Package(blocks, xs, ys)


def bilayer_strip(L=20e-3, t1=0.5e-3, t2=0.5e-3, m1=None, m2=None, h=0.1e-3):
    """Two-layer strip (half length) for Timoshenko validation."""
    m1 = m1 or MaterialProps.lib("Si")
    m2 = m2 or MaterialProps.lib("Cu")
    blocks = [Block("layer1", m1, 0, L / 2, 0, t1), Block("layer2", m2, 0, L / 2, t1, t1 + t2)]
    return Package(blocks, _axis([0, L / 2], h), _axis([0, t1, t1 + t2], min(h, t1 / 4, t2 / 4)))


def thermal_strain(T, Tref, a1, a2, Tg):
    """integral alpha dT with alpha = a1 (T<Tg), a2 (T>Tg). Vectorised."""
    a2 = np.where(np.isnan(a2), a1, a2)
    Tg = np.where(np.isnan(Tg), 1e9, Tg)

    def F(t):
        return a1 * np.minimum(t, Tg) + a2 * np.maximum(t - Tg, 0)
    return F(T) - F(Tref)


@dataclass
class TMResult:
    pkg: Package
    mesh: object
    T: np.ndarray
    u: np.ndarray
    cells: dict = field(default_factory=dict)       # element-averaged fields on (nx-1, ny-1)
    warpage: tuple = ()                              # (x, uy) bottom surface


def solve(pkg: Package, T_ref=150.0, T_amb=25.0, h_top=0.0, h_bot=0.0,
          T_uniform: float | None = 25.0):
    """Solve heat (if any heat source / convection) then thermoelasticity.

    T_uniform: if given and no heat, temperature is uniform (cool-down warpage).
    Temperatures in degC; strain uses differences only.
    """
    import skfem as fem
    from skfem.helpers import dot, grad, sym_grad, trace, ddot

    mesh = fem.MeshQuad.init_tensor(pkg.xs, pkg.ys)
    W, H = pkg.xs[-1], pkg.ys[-1]
    mesh = mesh.with_boundaries({
        "bottom": lambda x: np.isclose(x[1], 0.0),
        "top": lambda x: np.isclose(x[1], H),
        "left": lambda x: np.isclose(x[0], 0.0),
    })
    es = fem.ElementQuad1()
    bs = fem.Basis(mesh, es, intorder=2)
    get = lambda attr: (lambda b: getattr(b.mat, attr) if getattr(b.mat, attr) is not None else np.nan)

    # ---------- heat ----------
    has_heat = any(b.heat for b in pkg.blocks)
    if has_heat or (T_uniform is None):
        @fem.BilinearForm
        def kform(u, v, w):
            k = pkg.field(w.x[0], w.x[1], get("k"))
            return k * dot(grad(u), grad(v))

        @fem.LinearForm
        def qform(v, w):
            return pkg.field(w.x[0], w.x[1], lambda b: b.heat) * v

        A = kform.assemble(bs)
        b = qform.assemble(bs)
        for name, hc in (("top", h_top), ("bottom", h_bot)):
            if hc > 0:
                fb = fem.FacetBasis(mesh, es, facets=mesh.boundaries[name])
                A = A + fem.BilinearForm(lambda u, v, w: hc * u * v).assemble(fb)
                b = b + fem.LinearForm(lambda v, w: hc * T_amb * v).assemble(fb)
        if h_top <= 0 and h_bot <= 0:
            raise ValueError("heat source needs h_top or h_bot > 0")
        T = fem.solve(A, b)
    else:
        T = np.full(bs.N, float(T_uniform))

    # ---------- elasticity ----------
    ev = fem.ElementVector(es)
    bv = fem.Basis(mesh, ev, intorder=2)
    Tq = bs.interpolate(T)

    def lame(x, y, Tvals):
        E1 = pkg.field(x, y, get("E"))
        E2 = pkg.field(x, y, get("E2"))
        Tg = pkg.field(x, y, get("Tg"))
        E = np.where(np.isfinite(E2) & np.isfinite(Tg) & (Tvals > Tg), E2, E1)
        nu = pkg.field(x, y, get("nu"))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        return lam, mu

    def eth(x, y, Tvals):
        return thermal_strain(Tvals, T_ref, pkg.field(x, y, get("cte")),
                              pkg.field(x, y, get("cte2")), pkg.field(x, y, get("Tg")))

    @fem.BilinearForm
    def aform(u, v, w):
        lam, mu = lame(w.x[0], w.x[1], w["Tq"])
        e_u, e_v = sym_grad(u), sym_grad(v)
        return 2 * mu * ddot(e_u, e_v) + lam * trace(e_u) * trace(e_v)

    @fem.LinearForm
    def lform(v, w):
        lam, mu = lame(w.x[0], w.x[1], w["Tq"])
        return (3 * lam + 2 * mu) * eth(w.x[0], w.x[1], w["Tq"]) * trace(sym_grad(v))

    K = aform.assemble(bv, Tq=Tq)
    f = lform.assemble(bv, Tq=Tq)

    # BCs: symmetry ux=0 on x=0 ; uy=0 at (0,0)
    left = bv.get_dofs("left").nodal["u^1"]
    n0 = np.argmin(np.hypot(mesh.p[0], mesh.p[1]))
    D = np.concatenate([left, [bv.nodal_dofs[1, n0]]])
    u = fem.solve(*fem.condense(K, f, D=D))

    # ---------- post-processing at quadrature points ----------
    uq = bv.interpolate(u)
    G = uq.grad                         # (2,2,nel,nqp)
    exx, eyy = G[0, 0], G[1, 1]
    exy = 0.5 * (G[0, 1] + G[1, 0])
    xq = bv.global_coordinates().value
    Tv = Tq.value
    lam, mu = lame(xq[0], xq[1], Tv)
    et = eth(xq[0], xq[1], Tv)
    tr = exx + eyy
    c = (3 * lam + 2 * mu) * et
    sxx = lam * tr + 2 * mu * exx - c
    syy = lam * tr + 2 * mu * eyy - c
    szz = lam * tr - c
    sxy = 2 * mu * exy
    vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)

    # element averages mapped to tensor cells
    cx = xq[0].mean(axis=1)
    cy = xq[1].mean(axis=1)
    ix = np.searchsorted(pkg.xs, cx) - 1
    iy = np.searchsorted(pkg.ys, cy) - 1
    cells = {}
    for name, arr in (("sxx", sxx), ("syy", syy), ("szz", szz), ("sxy", sxy), ("von_mises", vm),
                      ("T", Tv)):
        g = np.full((len(pkg.xs) - 1, len(pkg.ys) - 1), np.nan)
        g[ix, iy] = arr.mean(axis=1)
        cells[name] = g

    # warpage of bottom surface: uy(x) at y=0
    bot = np.where(np.isclose(mesh.p[1], 0.0))[0]
    order = np.argsort(mesh.p[0, bot])
    xb = mesh.p[0, bot][order]
    uy = u[bv.nodal_dofs[1, bot[order]]]
    return TMResult(pkg, mesh, T, u, cells, (xb, uy))


def warpage_um(res: TMResult) -> float:
    """Signed warpage = uy(edge) - uy(centre), in um.
    Negative => edges below centre => 'crying' (convex up, centre high);
    positive => edges up => 'smile' (concave up)."""
    xb, uy = res.warpage
    return float((uy[-1] - uy[0]) * 1e6)


def timoshenko_curvature(E1, nu1, a1, t1, E2, nu2, a2, t2, dT, plane_strain=True):
    """Bilayer curvature (Timoshenko 1925), layer 1 at the bottom, y up.
    Sign: positive = centre low / edges up (same convention as uy = kappa x^2 / 2).
    Plane strain: E' = E/(1-nu^2), a' = (1+nu) a."""
    if plane_strain:
        E1, a1 = E1 / (1 - nu1 ** 2), (1 + nu1) * a1
        E2, a2 = E2 / (1 - nu2 ** 2), (1 + nu2) * a2
    m, n, h = t1 / t2, E1 / E2, t1 + t2
    return -6 * (a2 - a1) * dT * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m ** 2 + 1 / (m * n))))


def block_stat(res: TMResult, block_name: str, key: str = "von_mises", fn=np.nanmax):
    """Statistic of an element-averaged field inside all blocks with a given name."""
    xs, ys = res.pkg.xs, res.pkg.ys
    cx = 0.5 * (xs[1:] + xs[:-1])[:, None]
    cy = 0.5 * (ys[1:] + ys[:-1])[None, :]
    sel = np.zeros((len(xs) - 1, len(ys) - 1), bool)
    for b in res.pkg.blocks:
        if b.name == block_name:
            sel |= (cx > b.x0) & (cx < b.x1) & (cy > b.y0) & (cy < b.y1)
    return float(fn(res.cells[key][sel]))
