# Data Repository for "GraphSpec: Whole-Chip Hamiltonian Spectroscopy by Graph Coloring"

Data and analysis for *GraphSpec: Whole-Chip Hamiltonian Spectroscopy by Graph Coloring*, by Amy F. Brown and Daniel A. Lidar.

## Reproduce the plots

Use Python 3.12 and the package versions in `requirements-analysis.txt`:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
```

Open the numbered notebooks with this environment and run all cells, or execute all three from the repository root:

```sh
python scripts/run_notebooks.py
```

Each notebook runs independently:

| Notebook | Contents | Paper draft figures |
|---|---|---|
| `notebooks/01_mfa_graphspec.ipynb` | MFA signals, fits, weighted detuning/coupling extraction | 5–6 |
| `notebooks/02_chadd_graphspec.ipynb` | CHaDD schedules, fits, isolated detunings/couplings | 2–3 |
| `notebooks/03_detuning_correction.ipynb` | Diagnostic/post-correction histograms and recorded-update comparison | 4 and 7 |

Plots and derived tables are generated under `results/`, which is excluded from version control. Notebook outputs are cleared in the distributed files to keep the repository small. Shared runtime functions are in `graphspec/analysis/`.

## Minimal data

Each of the six `data/<run_id>/` directories contains only `analysis_dataframe.pkl.gz`. Load one with:

```python
from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path('data/20250709-182627/analysis_dataframe.pkl.gz'))
experiment = df.iloc[0]
# experiment.times_us: evolution times in microseconds
# experiment.qubits: recorded hardware-qubit column order
# experiment.mus: ground-state populations, shape (time, qubit)
# experiment.sigmas: sample standard errors, same shape
```

Each row contains one recorded experiment and its preparation, recovery, pulse schedules, and measurement arrays. Qubit IDs are hardware labels; use `qubits` to locate columns. The means are `1 - mean(bit outcomes)`; the standard errors use the sample standard deviation (`ddof=1`) divided by the square root of the shot count. Original settings and historical applied corrections needed for the analysis are embedded in the table. Only run parameters used by the public analysis are retained in its attributes.

Three small files in `data/metadata/` provide the interaction graph, run descriptions, and checksums of the distributed dataframes. No acquisition software, raw HDF5 records, legacy Experiment objects, or private source-repository metadata are required.

Fit frequencies use MHz with evolution times in microseconds. Exported detunings and couplings represent `Delta_det/(2*pi)` and `J/(2*pi)` in Hz. The notebooks document fit acceptance, signed readout, uncertainty propagation, and figure populations. Recorded corrections remain separate from revised estimates.

## Funding acknowledgement

This material is based upon work supported by, or in part by, the U.S. Army Research Laboratory and the U.S. Army Research Office under contract/grant number W911NF2310255.
This research was supported by the Office of the Director of National Intelligence (ODNI), Intelligence Advanced Research Projects Activity (IARPA) and the Army Research Office, under the Entangled Logical Qubits program through Cooperative Agreement Number W911NF-23-2-0216.
