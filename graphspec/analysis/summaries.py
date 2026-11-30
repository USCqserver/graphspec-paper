"""Validate the arrays in the compact paper datasets."""
import numpy as np

SUMMARY_FILENAME = 'analysis_dataframe.pkl.gz'
SCHEMA_VERSION = 1


def validate_summary(dataframe):
    """Check schema, unique row identities, array axes, and physical bounds."""
    if dataframe.attrs.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported summary schema version')
    if dataframe.experiment_id.duplicated().any():
        raise ValueError('Duplicate recorded experiment IDs')
    for row in dataframe.itertuples():
        expected = (len(row.times_us), len(row.qubits))
        if row.mus.shape != expected or row.sigmas.shape != expected:
            raise ValueError(f'{row.experiment_id}: expected array shape {expected}')
        if len(np.unique(row.qubits)) != len(row.qubits):
            raise ValueError('Repeated qubit columns')
        if not np.all(np.diff(row.times_us) > 0):
            raise ValueError('Times must increase strictly')
        if not (np.isfinite(row.mus).all() and np.isfinite(row.sigmas).all()):
            raise ValueError('Nonfinite populations or standard errors')
        if not ((row.mus >= 0).all() and (row.mus <= 1).all()
                and (row.sigmas >= 0).all()):
            raise ValueError('Invalid populations or standard errors')
