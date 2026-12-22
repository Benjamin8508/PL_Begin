"""Runs all DFT species for notebook 05 and fills data/dft_cache.json (~1 h on 2 cores)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pyscf import lib
lib.num_threads(2)
from semisim import dft
R = dft.DFTRunner(ROOT / "data" / "dft_cache.json")
t0 = time.time()
for g, sp in dft.euv_species().items():
    print(f"[{g}]", flush=True)
    R.run(sp)
print(f"done in {time.time()-t0:.0f} s", flush=True)
