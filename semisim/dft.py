"""Small-molecule DFT descriptors for EUV resist chemistry (PySCF + RDKit).

What is computed, and why it matters for an EUV resist
------------------------------------------------------
EUV photons (92 eV) ionize *every* component of the film. The chemistry that
follows is driven by low-energy secondary electrons and by the holes they
leave behind. The descriptors below are the molecular quantities that set
the efficiency of each step:

  IP  (matrix)      ionization potential of the polymer / cluster model:
                    how easily holes form; PHS-type matrices also act as
                    proton sources after ionization.
  EA  (PAG cation)  electron affinity of the onium cation: how readily it
                    captures a thermalized secondary electron and decomposes
                    into acid. Larger EA -> more acid per absorbed photon.
  dE_deprot         gas-phase deprotonation energy of the photo-acid HA:
                    proxy for acid strength (lower = stronger acid). Used to
                    compare PFAS and PFAS-free anions.
  dE_cleave         heterolysis energy of a protonated protecting group
                    (R-O-X + H+ -> R-OH + X+): proxy for the activation
                    energy of acid-catalysed deprotection (high-Ea t-butyl
                    ester vs low-Ea acetal).
  BDE(Sn-C)         Sn-alkyl bond dissociation energy in an organotin model:
                    sets how easily a metal-oxide resist (MOR) is switched.

Method (deliberately small and transparent)
-------------------------------------------
* geometry : RDKit ETKDG + force field, then PBE/def2-SVP optimisation with
             geomeTRIC for small species (vertical values for large ions)
* energy   : B3LYP/def2-SVPD single points (diffuse functions for anions;
             def2 effective core potentials for Sn and I)
* film     : optional polarisable continuum (PCM, eps ~ 3 for a polymer
             film), because gas-phase IP/EA are shifted by ~1-2 eV in a solid
All energies are electronic (no ZPE, no thermal terms, no dispersion):
use them for *trends within a series*, not absolute numbers.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HARTREE_EV = 27.211386245988
HARTREE_KCAL = 627.509474
EV_KCAL = 23.0605

DEFAULT_SP = dict(xc="B3LYP", basis="def2-svp")
DEFAULT_OPT = dict(xc="PBE", basis="def2-svp")


# --------------------------------------------------------------------- geometry
def rdkit_geometry(smiles: str, seed: int = 7):
    """3D geometry from SMILES. MMFF where parameters exist, UFF otherwise
    (organotin, iodonium). Returns (symbols, coords[Å], n_radical_electrons)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=seed)
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:
        pass
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    return symbols, coords, Descriptors.NumRadicalElectrons(mol)


def bend_iodonium(symbols, coords, angle_deg=95.0):
    """Force fields treat I+ as linear; diaryliodonium cations are bent (~93-95 deg).
    Rotate the second aryl ring about the iodine so the C-I-C angle starts bent
    (a linear start is a symmetric saddle that an optimiser may not leave)."""
    X = np.array(coords, float)
    i = symbols.index("I")
    cs = sorted([j for j, sy in enumerate(symbols) if sy == "C"], key=lambda j: np.linalg.norm(X[j] - X[i]))[:2]
    a, b = X[cs[0]] - X[i], X[cs[1]] - X[i]
    side_b = [j for j in range(len(X)) if j != i and np.linalg.norm(X[j] - X[cs[1]]) < np.linalg.norm(X[j] - X[cs[0]])]
    n = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 * np.linalg.norm(a) else [1.0, 0.0, 0.0])
    n /= np.linalg.norm(n)
    cur = np.degrees(np.arccos(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)))
    th = np.radians(cur - angle_deg)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    for j in side_b:
        X[j] = X[i] + Rm @ (X[j] - X[i])
    a2, b2 = X[cs[0]] - X[i], X[cs[1]] - X[i]
    if abs(np.degrees(np.arccos(np.dot(a2, b2) / np.linalg.norm(a2) / np.linalg.norm(b2))) - angle_deg) > 1:
        for j in side_b:  # wrong rotation sense: undo twice
            X[j] = X[i] + Rm.T @ Rm.T @ (X[j] - X[i])
    return X


def _atom_block(symbols, coords):
    return [[s, tuple(c)] for s, c in zip(symbols, coords)]


def build_mol(symbols, coords, charge=0, spin=0, basis="def2-svp"):
    from pyscf import gto

    heavy = {s for s in symbols if s in ("Sn", "I", "Te", "Sb", "Hf", "Zr", "In", "Bi")}
    ecp = {s: basis for s in heavy} if heavy else None
    return gto.M(atom=_atom_block(symbols, coords), basis=basis, ecp=ecp, charge=charge,
                 spin=spin, unit="Angstrom", verbose=0, max_memory=3000)


def make_mf(mol, xc, pcm_eps=None):
    from pyscf import dft

    mf = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)).density_fit()
    mf.xc = xc
    mf.conv_tol = 1e-7
    mf.max_cycle = 200
    mf.grids.level = 2
    if pcm_eps is not None:
        mf = mf.PCM()
        mf.with_solvent.eps = pcm_eps
    return mf


def optimize_geometry(symbols, coords, charge, spin, xc="PBE", basis="def2-svp", maxsteps=80):
    from pyscf.geomopt.geometric_solver import optimize

    import contextlib
    import io
    import logging

    mol = build_mol(symbols, coords, charge, spin, basis)
    mf = make_mf(mol, xc)
    logging.getLogger("geometric").setLevel(logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mol_eq = optimize(mf, maxsteps=maxsteps)
    return mol_eq.atom_coords(unit="Angstrom")


# --------------------------------------------------------------------- species
@dataclass
class Species:
    """One electronic state of one molecule.

    geom_from : name of another species whose geometry is reused (vertical
                IP / EA). If None, the geometry is built from `smiles`.
    """
    name: str
    smiles: str = ""
    charge: int = 0
    spin: int | None = None          # 2S; None = from RDKit radical count
    optimize: bool = True
    geom_from: str | None = None
    basis: str | None = None         # override, e.g. 'def2-svpd' for anions
    geom_fn: str | None = None       # name of a function fixing the starting geometry
    pcm: bool = False                # also compute the film (PCM) energy
    note: str = ""


@dataclass
class Result:
    name: str
    charge: int
    spin: int
    natoms: int
    energy_gas: float                # Hartree
    energy_pcm: float | None
    homo_ev: float
    lumo_ev: float
    seconds: float
    level: str
    symbols: list = field(default_factory=list)
    coords: list = field(default_factory=list)


def _homo_lumo(mf):
    e, occ = mf.mo_energy, mf.mo_occ
    if isinstance(e, tuple) or (hasattr(e, "ndim") and e.ndim == 2):
        e_all = np.concatenate([e[0], e[1]])
        o_all = np.concatenate([occ[0], occ[1]])
    else:
        e_all, o_all = e, occ
    homo = e_all[o_all > 0].max()
    lumo = e_all[o_all == 0].min() if np.any(o_all == 0) else np.nan
    return homo * HARTREE_EV, lumo * HARTREE_EV


class DFTRunner:
    """Runs a list of Species with caching to a JSON file, so that the
    notebook can be re-executed (or read on GitHub) without recomputing."""

    def __init__(self, cache_path, sp=DEFAULT_SP, opt=DEFAULT_OPT, pcm_eps=3.0, verbose=True):
        self.cache_path = Path(cache_path)
        self.sp, self.opt, self.pcm_eps, self.verbose = sp, opt, pcm_eps, verbose
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.results: dict[str, Result] = {}
        self.keys: dict[str, str] = {}

    def _key(self, s: Species):
        d = asdict(s)
        if d.get("geom_fn") is None:
            d.pop("geom_fn", None)
        parts = [d, self.sp, self.opt, self.pcm_eps]
        if s.geom_from:                      # vertical states depend on the parent's geometry
            parts.append(self.keys.get(s.geom_from, ""))
        tag = json.dumps(parts, sort_keys=True)
        return hashlib.sha1(tag.encode()).hexdigest()[:16]

    def run(self, species: list[Species]):
        for s in species:
            key = self._key(s)
            self.keys[s.name] = key
            if key in self.cache:
                self.results[s.name] = Result(**self.cache[key])
                continue
            t0 = time.time()
            if s.geom_from:
                ref = self.results[s.geom_from]
                symbols, coords = ref.symbols, np.array(ref.coords)
                nrad = 0
            else:
                symbols, coords, nrad = rdkit_geometry(s.smiles)
                if s.geom_fn:
                    coords = globals()[s.geom_fn](symbols, coords)
            spin = s.spin if s.spin is not None else nrad
            if s.optimize and not s.geom_from:
                coords = optimize_geometry(symbols, coords, s.charge, spin, **self.opt)
            basis = s.basis or self.sp["basis"]
            mol = build_mol(symbols, coords, s.charge, spin, basis)
            mf = make_mf(mol, self.sp["xc"])
            e_gas = mf.kernel()
            if not mf.converged:
                mf = mf.newton()
                e_gas = mf.kernel()
            homo, lumo = _homo_lumo(mf)
            e_pcm = None
            if self.pcm_eps and s.pcm:
                mfp = make_mf(mol, self.sp["xc"], self.pcm_eps)
                e_pcm = mfp.kernel(dm0=mf.make_rdm1())
            r = Result(s.name, s.charge, spin, len(symbols), float(e_gas),
                       None if e_pcm is None else float(e_pcm), float(homo), float(lumo),
                       time.time() - t0,
                       f"{self.sp['xc']}/{basis}//"
                       f"{(self.opt['xc'] + '/' + self.opt['basis']) if s.optimize else 'FF'}",
                       list(symbols), np.asarray(coords).tolist())
            self.results[s.name] = r
            self.cache[key] = asdict(r)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
            if self.verbose:
                print(f"  {s.name:28s} N={len(symbols):3d}  E={e_gas: .6f} Ha  ({r.seconds:5.0f} s)",
                      flush=True)
        return self.results

    # ---------------------------------------------------------- derived quantities
    def E(self, name, pcm=False):
        r = self.results[name]
        return r.energy_pcm if pcm else r.energy_gas

    def diff_ev(self, plus, minus, pcm=False):
        """sum(E[plus]) - sum(E[minus]) in eV."""
        return (sum(self.E(n, pcm) for n in plus) - sum(self.E(n, pcm) for n in minus)) * HARTREE_EV


# --------------------------------------------------------------------- reference data
# Experimental gas-phase values used to sanity-check the level of theory (NIST WebBook).
REFERENCE = {
    "IP(benzene)_eV": 9.24,
    "IP(phenol)_eV": 8.49,
    "BDE(H3C-H)_kcal": 105.0,     # ~104.99 kcal/mol at 298 K
}


# --------------------------------------------------------------------- EUV species set
def euv_species():
    """The species used in notebook 05, grouped by the question they answer."""
    S = Species
    svpd = "def2-svpd"
    groups = {
        # 0. sanity check against experiment
        "check": [
            S("benzene", "c1ccccc1", pcm=False),
            S("benzene+", charge=1, spin=1, geom_from="benzene", optimize=False),
            S("CH4", "C"),
            S("H", "[H]", spin=1, optimize=False),
        ],
        # 1. matrix ionization (vertical IP, gas and film)
        "matrix": [
            S("PHS unit (4-methylphenol)", "Cc1ccc(O)cc1", pcm=True),
            S("PHS unit +", charge=1, spin=1, geom_from="PHS unit (4-methylphenol)", optimize=False, pcm=True),
            S("methacrylate unit (methyl isobutyrate)", "CC(C)C(=O)OC", pcm=True),
            S("methacrylate unit +", charge=1, spin=1, geom_from="methacrylate unit (methyl isobutyrate)",
              optimize=False, pcm=True),
            S("Me3SnOH", "C[Sn](C)(C)O", pcm=True),
            S("Me3SnOH +", charge=1, spin=1, geom_from="Me3SnOH", optimize=False, pcm=True),
        ],
        # 2. PAG cation electron capture (vertical EA at the DFT-optimised cation geometry)
        "pag": [
            S("TPS+ (triphenylsulfonium)", "c1ccc(cc1)[S+](c1ccccc1)c1ccccc1", charge=1, pcm=True),
            S("TPS radical", charge=0, spin=1, geom_from="TPS+ (triphenylsulfonium)", optimize=False, pcm=True),
            S("DPI+ (diphenyliodonium)", "c1ccc(cc1)[I+]c1ccccc1", charge=1, pcm=True,
              geom_fn="bend_iodonium"),
            S("DPI radical", charge=0, spin=1, geom_from="DPI+ (diphenyliodonium)", optimize=False, pcm=True),
        ],
        # 3. photo-acid strength (gas-phase deprotonation), PFAS vs PFAS-free
        "acid": [
            S("CF3SO3H", "OS(=O)(=O)C(F)(F)F", basis=svpd),
            S("CF3SO3-", "[O-]S(=O)(=O)C(F)(F)F", charge=-1, basis=svpd),
            S("C4F9SO3H", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", basis=svpd),
            S("C4F9SO3-", "[O-]S(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", charge=-1, basis=svpd),
            S("PhSO3H", "OS(=O)(=O)c1ccccc1", basis=svpd),
            S("PhSO3-", "[O-]S(=O)(=O)c1ccccc1", charge=-1, basis=svpd),
            S("CH3SO3H", "CS(=O)(=O)O", basis=svpd),
            S("CH3SO3-", "CS(=O)(=O)[O-]", charge=-1, basis=svpd),
        ],
        # 4. protecting-group heterolysis (in a polymer-like dielectric)
        "protect": [
            S("t-butyl acetate", "CC(=O)OC(C)(C)C", pcm=True),
            S("acetic acid", "CC(=O)O", pcm=True),
            S("t-butyl cation", "C[C+](C)C", charge=1, pcm=True),
            S("1-ethoxyethyl phenyl ether", "CCOC(C)Oc1ccccc1", pcm=True),
            S("phenol", "Oc1ccccc1", pcm=True),
            S("1-ethoxyethyl cation", "CC=[O+]CC", charge=1, pcm=True),
        ],
        # 5. MOR: Sn-alkyl bond strength vs ligand
        "mor": [
            S("EtSnMe2OH", "CC[Sn](C)(C)O"),
            S("iPrSnMe2OH", "CC(C)[Sn](C)(C)O"),
            S("tBuSnMe2OH", "CC(C)(C)[Sn](C)(C)O"),
            S("Me2SnOH radical", "C[Sn](C)O", spin=1),
            S("methyl radical", "[CH3]", spin=1),
            S("ethyl radical", "C[CH2]", spin=1),
            S("isopropyl radical", "C[CH]C", spin=1),
            S("t-butyl radical", "C[C](C)C", spin=1),
        ],
    }
    return groups
