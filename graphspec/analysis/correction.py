"""Compare revised estimates with the correction commands recorded at acquisition."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .io import load_run,load_graph,export_results
from .fitting import fit_signals,FIT_SETTINGS
from .mfa import extract_mfa
from .chadd import extract_chadd

CORRECTION_SCANS = {
    'mfa': ('20250709-181459','20250709-183133'),
    'chadd': ('20250709-182627','20250709-183822'),
}
DRAFT_TARGETS = {
    ('mfa','diagnostic'): (80,31.2),
    ('mfa','post_correction'): (79,11.5),
    ('chadd','diagnostic'): (78,127.4),
    ('chadd','post_correction'): (78,33.7),
}


def analyze_run(root,run_id,progress=False):
    """Refit the compact measured-signal dataframes; never read prior fitted outputs."""
    run=load_run(root,run_id);graph=load_graph(root)
    fits,_=fit_signals(run,progress=progress)
    if run.metadata['method']=='mfa':
        result=extract_mfa(run,fits,graph)
        parameters,ledger=result.parameters,result.equations
        settings=dict(fit=FIT_SETTINGS,extraction=result.diagnostics)
    else:
        parameters,ledger=extract_chadd(run,fits,graph)
        settings=dict(fit=FIT_SETTINGS,aggregation='unweighted mean of accepted observations',
                      phase_outside_windows='positive-frequency fallback, flagged')
    export_results(root,run_id,run,dict(fits=fits,parameters=parameters,extraction_ledger=ledger),settings)
    return run,parameters


def correction_comparison(root,progress=False):
    all_rows=[]
    for method,(diagnostic_id,post_id) in CORRECTION_SCANS.items():
        diagnostic,pre=analyze_run(root,diagnostic_id,progress)
        post,after=analyze_run(root,post_id,progress)
        commands=post.metadata['params'].get('corrective_qubit_detunings_hz') or {}
        for role,parameters in [('diagnostic',pre),('post_correction',after)]:
            det=parameters[parameters.kind=='detuning'].set_index('qubit')
            for q in diagnostic.qubits:
                estimate=det.loc[q,'estimate_hz'] if q in det.index else np.nan
                stderr=det.loc[q,'stderr_hz'] if q in det.index else np.nan
                updated=str(q) in commands
                # Fig. 4 compares exactly the historically updated cohort.
                # Fig. 7 additionally lacks a post-correction estimate for q46.
                if method=='chadd' and q in [10,26,54,68]: reason='not_updated_at_acquisition'
                elif method=='mfa' and q in [41,79]: reason='no_diagnostic_estimate_or_update'
                elif method=='mfa' and role=='post_correction' and q==46: reason='no_accepted_post_correction_fit'
                elif not updated: reason='not_updated_at_acquisition'
                elif not np.isfinite(estimate): reason='no_identifiable_estimate'
                else: reason='included'
                all_rows.append(dict(method=method,scan_role=role,qubit=q,
                    run_id=diagnostic_id if role=='diagnostic' else post_id,
                    estimate_hz=estimate,stderr_hz=stderr,received_update=updated,
                    recorded_corrective_detuning_hz=commands.get(str(q),np.nan),
                    figure_included=reason=='included',figure_reason=reason))
    comparison=pd.DataFrame(all_rows)
    statistics=[]
    for (method,role),group in comparison.groupby(['method','scan_role'],sort=False):
        selected=group[group.figure_included]
        n,std=DRAFT_TARGETS[(method,role)]
        statistics.append(dict(method=method,scan_role=role,n=len(selected),
                               mean_khz=selected.estimate_hz.mean()/1000,
                               std_khz=selected.estimate_hz.std(ddof=1)/1000,
                               draft_n=n,draft_std_khz=std,
                               count_matches_draft=len(selected)==n))
    directory=Path(root)/'results/detuning_correction';directory.mkdir(parents=True,exist_ok=True)
    comparison.to_csv(directory/'comparison.csv',index=False)
    statistics=pd.DataFrame(statistics)
    statistics['std_difference_khz']=statistics.std_khz-statistics.draft_std_khz
    statistics.to_csv(directory/'statistics.csv',index=False)
    (directory/'conventions.json').write_text(json.dumps(dict(
        estimate_units='Delta_det/(2*pi) in Hz',
        recorded_correction='Exact corrective_qubit_detunings_hz field in post-scan params; not relabeled as a signed physical drive change.',
        population='Figure-specific masks retained for every qubit; no magnitude clipping.',
        sample_standard_deviation_ddof=1,scans=CORRECTION_SCANS),indent=2)+'\n')
    return comparison,statistics


def update_audit(comparison):
    before=comparison[comparison.scan_role=='diagnostic'][['method','qubit','estimate_hz','recorded_corrective_detuning_hz','received_update']].copy()
    after=comparison[comparison.scan_role=='post_correction'][['method','qubit','estimate_hz']].rename(columns={'estimate_hz':'post_estimate_hz'})
    before=before.rename(columns={'estimate_hz':'diagnostic_estimate_hz'})
    table=before.merge(after,on=['method','qubit'],validate='one_to_one')
    table['recorded_minus_revised_hz']=table.recorded_corrective_detuning_hz-table.diagnostic_estimate_hz
    return table
