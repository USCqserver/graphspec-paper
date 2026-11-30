"""Publication fitter, with explicit initialization and trace-level diagnostics."""
import numpy as np
import pandas as pd
from lmfit import Model

FIT_SETTINGS = dict(amplitude=0.5,baseline=0.5,decay_time_us=2.0,frequency_mhz=0.3,
                    phase_plus=0.0,phase_plus_y=-np.pi/2,amplitude_min=0.0,frequency_min=0.0,
                    residual_weight='1/sem',scale_covar=True,method='leastsq')


def decay_cosine(times,amplitude,decay_time,frequency,phase_offset,baseline):
    return amplitude*np.exp(-times/decay_time)*np.cos(2*np.pi*frequency*times+phase_offset)+baseline


def fit_signals(run,progress=False):
    """Fit equatorial probe records; retain spectator rows with an explicit status.

    No multi-start optimization or extra scientific bounds are introduced. Invalid
    SEMs fail the trace explicitly instead of silently replacing their weights.
    """
    grouped=run.signals.groupby(['experiment_id','qubit'],sort=False)
    rows=[]; models={}
    for ex in run.experiments:
        for q in run.qubits:
            qkey=str(q); prep=ex['prep_states'][qkey]; recovery=ex['recovery_states'][qkey]
            row=dict(run_id=run.run_id,experiment_id=ex['experiment_id'],qubit=q,
                     prep_state=prep,recovery_state=recovery,status='spectator',
                     message='',frequency_mhz=np.nan,frequency_stderr_mhz=np.nan,
                     amplitude=np.nan,baseline=np.nan,decay_time_us=np.nan,
                     decay_time_stderr_us=np.nan,phase_rad=np.nan,redchi=np.nan,
                     nyquist_mhz=1/(2*np.diff(ex['times_us'])[0]),success=False)
            if prep!='+' or recovery not in ['+','+y']:
                rows.append(row);continue
            trace=grouped.get_group((ex['experiment_id'],q)).sort_values('time_us')
            x,y,sem=(trace[c].to_numpy() for c in ['time_us','population','sem'])
            if not np.all(np.isfinite(sem)&(sem>0)):
                row.update(status='invalid_sem',message='At least one SEM is zero or nonfinite')
                rows.append(row);continue
            model=Model(decay_cosine)
            params=model.make_params(amplitude=.5,baseline=.5,decay_time=2,frequency=.3,
                                     phase_offset=-np.pi/2 if recovery=='+y' else 0.)
            params['amplitude'].set(min=0.)
            params['frequency'].set(min=0.)
            try:
                fit=model.fit(y,params,times=x,weights=1/sem,scale_covar=True,method='leastsq')
                row.update(frequency_mhz=fit.params['frequency'].value,
                           frequency_stderr_mhz=fit.params['frequency'].stderr,
                           amplitude=fit.params['amplitude'].value,baseline=fit.params['baseline'].value,
                           decay_time_us=fit.params['decay_time'].value,
                           decay_time_stderr_us=fit.params['decay_time'].stderr,
                           phase_rad=(fit.params['phase_offset'].value+np.pi)%(2*np.pi)-np.pi,
                           redchi=fit.redchi,success=bool(fit.success),message=fit.message)
                row['status']='ok' if fit.success else 'optimizer_failed'
                models[(ex['experiment_id'],q)]=fit
            except (ValueError,RuntimeError,FloatingPointError) as error:
                row.update(status='fit_failed',message=str(error))
            rows.append(row)
        if progress: print(f'{run.run_id}: fitted {ex["experiment_id"]}')
    table=pd.DataFrame(rows)
    table['has_frequency_error']=np.isfinite(table.frequency_stderr_mhz)&(table.frequency_stderr_mhz>0)
    table['within_nyquist']=table.frequency_mhz.abs()<=table.nyquist_mhz
    table['high_redchi']=table.redchi>100
    return table,models


def quality_summary(fits):
    return fits.groupby('status',dropna=False).size().rename('records').to_frame()


def signed_frequency(row,phase_tolerance=np.pi/10):
    """Draft convention; out-of-window +y phases retain the positive fallback.

    Return the frequency and a flag so this fallback remains visible and can be
    investigated without silently changing the publication analysis.
    """
    f=float(row.frequency_mhz)
    if row.recovery_state!='+y': return f,'cosine_positive_branch'
    phase=float(row.phase_rad)
    if abs(phase+np.pi/2)<=phase_tolerance: return f,'positive_branch'
    if abs(phase-np.pi/2)<=phase_tolerance: return -f,'negative_branch'
    return f,'phase_outside_windows_positive_fallback'
