"""semisim: physics-based toy simulators for patterning on 3D topography
and thermo-mechanical reliability of advanced packages.

Modules
-------
topography  : substrate height maps and spin-coat planarization model
materials   : optical constants (xraydb for EUV) and package material library
optics      : scalar Abbe imaging with defocus + thin-film standing waves
resist      : stochastic exposure, PEB (reaction-diffusion), FMM development
metrics     : CD / LER / LWR / PSD / bridge-break defect detection
thermomech  : 2D plane-strain FEM (scikit-fem) for heat + thermoelastic warpage
viz         : plotting helpers
"""
from . import topography, materials, optics, resist, metrics, pipeline, formulation, thermomech  # noqa: F401

__version__ = "0.1.0"
