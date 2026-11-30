"""Read the compact measured-signal dataframes used by the paper notebooks."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd

from . import ANALYSIS_VERSION

@dataclass
class Run:
    metadata: dict
    signals: pd.DataFrame

    @property
    def run_id(self):
        return self.metadata['run_id']

    @property
    def experiments(self):
        return self.metadata['experiments']

    @property
    def qubits(self):
        return self.metadata['qubits']

    def artificial_detuning_hz(self, qubit):
        params = self.metadata['params']
        overrides = params.get('artificial_qubit_detunings_hz') or {}
        return float(overrides.get(str(qubit), params['artificial_detuning_hz']))


def read_json(path):
    return json.loads(Path(path).read_text())


def manifest(root):
    return pd.DataFrame(read_json(Path(root)/'data/metadata/runs.json'))



def load_run(root, run_id, verify_hashes=True):
    """Read settings and signals from analysis_dataframe.pkl.gz, without HDF5.

    JSON graph/run manifests remain separate inputs. Per-run metadata, settings,
    and signals are restored from the dataframe itself. There is no raw fallback:
    a missing or invalid summary must be regenerated explicitly.
    """
    from .summaries import SUMMARY_FILENAME, validate_summary

    root = Path(root)
    path = root / 'data' / run_id / SUMMARY_FILENAME
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if verify_hashes:
        expected = read_json(root / 'data/metadata/dataframe_checksums.json')[run_id]
        if digest != expected:
            raise ValueError(f'Dataframe checksum mismatch: {path}')
    dataframe = pd.read_pickle(path)
    validate_summary(dataframe)
    if dataframe.empty or set(dataframe.run_id) != {run_id}:
        raise ValueError('Summary run ID does not match the requested run')
    first = dataframe.iloc[0]
    qubits = first.qubits.tolist()
    experiments = []
    signals = []
    for row in dataframe.itertuples():
        if row.qubits.tolist() != qubits:
            raise ValueError('Experiment and run qubit orders differ')
        if (row.method, row.task, row.scan_role) != (first.method, first.task, first.scan_role):
            raise ValueError('Inconsistent run context across summary rows')
        dt = np.diff(row.times_us)
        if len(dt) == 0 or not np.allclose(dt, dt[0]):
            raise ValueError('Expected a uniform time grid')
        experiments.append(dict(
            experiment_id=row.experiment_id, name=row.experiment_id,
            experiment_type=row.experiment_type, qubits=qubits,
            times_us=row.times_us.tolist(),
            prep_states={str(q): state for q, state in row.prep_states.items()},
            recovery_states={str(q): state for q, state in row.recovery_states.items()},
            schedules={str(q): pattern for q, pattern in row.schedules.items()},
            main_colors=deepcopy(row.main_colors), settings=deepcopy(row.original_settings),
            source_rows=deepcopy(row.source_rows),
        ))
        nt, nq = row.mus.shape
        signals.append(pd.DataFrame(dict(
            run_id=run_id, experiment_id=row.experiment_id,
            qubit=np.tile(row.qubits, nt), time_us=np.repeat(row.times_us, nq),
            population=row.mus.ravel(), sem=row.sigmas.ravel(),
        )))
    attrs = dataframe.attrs
    metadata = dict(
        schema_version=1, run_id=run_id, method=first.method, task=first.task,
        role=first.scan_role, diagnostic_run=attrs['diagnostic_run'],
        draft_figures=deepcopy(attrs['draft_figures']), params=deepcopy(attrs['run_parameters']),
        qubits=qubits, colors={str(q): c for q, c in attrs['qubit_colors'].items()},
        experiments=experiments,
        analysis_input=dict(path=str(path.relative_to(root)), sha256=digest,
                            format='pandas gzip pickle', checksum_verified=verify_hashes),
    )
    return Run(metadata, pd.concat(signals, ignore_index=True))


def settings_table(run):
    return pd.DataFrame([dict(experiment_id=ex['experiment_id'],type=ex['experiment_type'],
                             main_colors=ex['main_colors'],
                             prep=ex['settings'].get('color_prep_states',ex['prep_states']),
                             schedules=ex['settings'].get('color_schedules',{}),
                             recovery=ex['settings'].get('color_recovery_states',{}),
                             source_rows=ex['source_rows']) for ex in run.experiments])


def run_summary(run):
    m=run.metadata; ex=run.experiments[0]; dt=np.diff(ex['times_us'])[0]
    return pd.Series(dict(run_id=run.run_id,method=m['method'],task=m['task'],role=m['role'],
                          device=m['params']['device_name'],qubits=len(run.qubits),
                          settings=len(run.experiments),shots=m['params']['num_shots'],
                          time_points=len(ex['times_us']),sampling_interval_us=dt,
                          nyquist_mhz=1/(2*dt),artificial_detuning_hz=m['params']['artificial_detuning_hz']))


def load_graph(root):
    graph=read_json(Path(root)/'data/metadata/ankaa3_graph.json')
    graph['interaction_edges']=[tuple(e) for e in graph['interaction_edges']]
    return graph


def validate_coloring(run,graph):
    colors={int(q):c for q,c in run.metadata['colors'].items()}
    neighbors={q:set() for q in graph['nodes']}
    for u,v in graph['interaction_edges']:
        neighbors[u].add(v);neighbors[v].add(u)
        if colors[u]==colors[v]: raise ValueError(f'Invalid distance-1 coloring on {(u,v)}')
    if run.metadata['task']=='joint':
        for q, adjacent in neighbors.items():
            cs=[colors[v] for v in adjacent]
            if len(cs)!=len(set(cs)): raise ValueError(f'Invalid distance-2 coloring at {q}')
    return dict(nodes=len(graph['nodes']),interaction_edges=len(graph['interaction_edges']),
                coloring_valid=True)


def export_results(root,name,run,tables,settings=None):
    directory=Path(root)/'results'/name
    directory.mkdir(parents=True,exist_ok=True)
    for label,table in tables.items():
        table.to_csv(directory/f'{label}.csv',index=False)
    versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','lmfit','pandas','matplotlib']}
    source_paths=list(Path(__file__).parent.glob('*.py'))
    source_paths += [Path(root)/'data/metadata/ankaa3_graph.json',
                     Path(root)/'data/metadata/runs.json',
                     Path(root)/'data/metadata/dataframe_checksums.json']
    analysis_hashes={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(source_paths)}
    provenance=dict(analysis_version=ANALYSIS_VERSION,python=platform.python_version(),
                    packages=versions,run_id=run.run_id,
                    analysis_and_metadata_sha256=analysis_hashes,
                    analysis_input=run.metadata.get('analysis_input'),
                    settings=settings or {})
    (directory/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return directory
