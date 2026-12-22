# semisim — Simulation toolkit for patterning on high topography and package thermo-mechanics (v0.1)

A Python toolkit that links **formulation variables of lithography and packaging materials to process outcomes** through physics-based models.
It is designed for understanding trends and mechanisms, not for predicting absolute values. Quantitative use requires calibration against measured data first.

## About this project
This is a short self-directed project. I used it to explore how far a background in computational physics and statistical data analysis carries into lithography and packaging materials.
The code was written with AI coding tools. My own role was interpreting the results in light of the underlying physics and the literature.

## Installation
```bash
pip install numpy scipy matplotlib scikit-image scikit-fem scikit-fmm xraydb pytest
pip install pyscf geometric rdkit pandas      # only for notebook 05 (DFT)
python -m pytest -q tests/          # 5 physics validation tests
jupyter lab notebooks/
```
Result figures are also saved to the `out/` folder.

## Notebooks (physics explanations and executed results)
| Notebook | Contents | Run time (2 cores) |
|---|---|---|
| `01_optics_and_EUV_topography.ipynb` | Diffraction and Rayleigh resolution, Abbe imaging and illumination (conventional vs dipole), absorption and standing waves in the film, planarization (DOP), EUV CAR/MOR over a 15 nm step | ~1 min |
| `02_packaging_RDL_iline.ipynb` | Dill ABC bleaching, swing curve on highly reflective Cu, dose process window for 2/2 µm RDL over a 3 µm Cu step | ~30 s |
| `03_resist_formulation_stochastics.ipynb` | Composition → EUV absorption (xraydb), photon counting, CAR/MOR chemistry equations, the stochastic cliff, PAG/quencher formulation → RLS plane | ~5 min |
| `04_package_thermomechanics.ipynb` | Governing equations of thermo-elastic FEM, Timoshenko validation, Mori–Tanaka/Kerner/Lewis–Nielsen composites, EMC/underfill formulation → warpage and stress, die heating | ~15 s |
| `05_dft_euv_resist_chemistry.ipynb` | DFT descriptors of EUV resist chemistry (PySCF): matrix ionization, PAG electron affinity (sulfonium vs iodonium), PFAS vs PFAS-free acid strength, protecting-group cleavage, Sn–C bond strength in metal-oxide resists; mapped onto the stochastic patterning model to see which changes move the RLS curve | ~3 min with the cached DFT results (~1.5 h to recompute all DFT on 2 cores) |

The library itself (`semisim/*.py`) is kept as Python modules that the notebooks import.

## Structure
| Module | Role | Main libraries |
|---|---|---|
| `topography.py` | Step and trench substrates, spin-coat planarization model (DOP) | scipy.ndimage |
| `materials.py` | Optical constants n+ik (EUV values computed from composition), package material database | **xraydb** |
| `optics.py` | Partially coherent Abbe imaging with defocus, thin-film standing waves and swing curve | numpy.fft |
| `resist.py` | Photon shot noise, PAG/quencher/cluster disorder, secondary-electron blur, PEB reaction–diffusion, Dill bleaching, Mack development | scipy, **scikit-fmm** |
| `metrics.py` | CD, LER/LWR (3σ), PSD, bridge/break probabilities | numpy |
| `pipeline.py` | `PatterningConfig` → `run()`, chaining the steps above | |
| `formulation.py` | Resist recipe → model parameters; filled polymers (Mori–Tanaka, Kerner/Turner, Lewis–Nielsen) | xraydb |
| `thermomech.py` | 2D plane-strain FEM: heat conduction + thermo-elasticity (α1/α2 around Tg), warpage and stress | **scikit-fem** |
| `dft.py` | Small-molecule DFT workflow (RDKit geometry → PBE optimization → B3LYP single points, optional PCM film), cached in `data/dft_cache.json`; `scripts_run_dft.py` recomputes it | **PySCF**, geomeTRIC, RDKit |
| `viz.py` | Cross-section, top-view and stress-map plots | matplotlib |

## Minimal examples
```python
from semisim import pipeline as P, resist as R, formulation as fm

model = fm.example_car(pag_wt=0.10, quencher_mol_ratio=0.25).to_model(R.preset("EUV-CAR"))
cfg = P.PatterningConfig(resist=model, dose=55, topo="step", topo_height=15,
                         planarization_length=80, length_y=256)
r = P.run(cfg)
print(r["cd"], r["ler3s"], r["p_break"], r["p_bridge"])
```
```python
from semisim import thermomech as tm, formulation as fm
uf = tm.MaterialProps(**fm.filled_polymer_props(wt=0.6))      # 60 wt% silica underfill
res = tm.solve(tm.flip_chip_package(mats={"bump_layer": uf}), T_ref=150, T_uniform=25)
print(tm.warpage_um(res))
```

## Validation (tests/)
- Open-frame (clear mask) intensity = 1
- Coherent three-beam image = analytical |½ − (2/π)cos|²
- Swing-curve period = λ/2n
- Si/Cu bilayer curvature: FEM vs Timoshenko analytical solution, 0.6% error
- Limits of the composite models (0 wt% filler gives the matrix properties; otherwise values lie between the two phases)

## Known limitations
Scalar optics, thin-mask approximation (no EUV mask-3D effects), scattering from topography sidewalls neglected, linear elasticity (no viscoelasticity, cure shrinkage or creep), 2D plane strain, and mesh dependence of stresses near singular points.
Default parameters are representative values and must be calibrated against measurements. Details are in the interpretation guide (`docs/`, in Korean).
