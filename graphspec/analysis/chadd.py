"""Interpret retained terms from the recorded CHaDD schedules."""
import numpy as np
import pandas as pd
from .fitting import signed_frequency


def retained_terms(run,graph):
    """One row per main probe: row-zero detuning, paired coupling, or reference.

    Equal pulse patterns retain a ZZ edge. Different patterns must have
    orthogonal toggling vectors. The bundled patterns are validated below.
    """
    colors={int(q):c for q,c in run.metadata['colors'].items()}
    neighbors={q:[] for q in run.qubits}
    for u,v in graph['interaction_edges']: neighbors[u].append(v);neighbors[v].append(u)
    rows=[]
    for ex in run.experiments:
        patterns=ex['schedules']
        # Patterns encode boundary pulses: cumulative X parity is the sign in
        # each free-evolution interval, including the first boundary pulse.
        toggles={}
        for pattern in set(patterns.values()):
            parity=0;signs=[]
            for pulse in pattern:
                if pulse not in 'IX': raise ValueError(f'Unsupported pulse {pulse}')
                parity ^= pulse=='X';signs.append((-1.)**parity)
            toggles[pattern]=np.array(signs)
        for q in run.qubits:
            if colors[q] not in ex['main_colors'] or ex['prep_states'][str(q)]!='+': continue
            pattern=patterns[str(q)]; vector=toggles[pattern]
            detuning_coeff=float(vector.mean())
            surviving=[]
            for neighbor in neighbors[q]:
                other=toggles[patterns[str(neighbor)]]
                correlation=float(np.mean(vector*other))
                if abs(correlation)>1e-12: surviving.append((neighbor,correlation))
            if detuning_coeff==1 and not surviving:
                kind='detuning';coefficient=1.;neighbor=None
            elif detuning_coeff==0 and len(surviving)==1:
                neighbor,correlation=surviving[0]
                z={'0':1.,'1':-1.}.get(ex['prep_states'][str(neighbor)])
                if z is None: raise ValueError('Retained coupling has a superposition spectator')
                kind='coupling';coefficient=.5*correlation*z
            elif detuning_coeff==0 and not surviving:
                kind='reference';coefficient=0.;neighbor=None
            else:
                raise ValueError(f'Nonisolated retained terms in {ex["experiment_id"]}, qubit {q}')
            rows.append(dict(experiment_id=ex['experiment_id'],qubit=q,kind=kind,
                             neighbor=neighbor,coefficient=coefficient,schedule=pattern,
                             recovery_state=ex['recovery_states'][str(q)]))
    return pd.DataFrame(rows)


def extract_chadd(run,fits,graph):
    terms=retained_terms(run,graph)
    observations=terms.merge(fits,on=['experiment_id','qubit','recovery_state'],validate='one_to_one')
    observations['included']=False;observations['reason']='';observations['phase_branch']=''
    observations['estimate_hz']=np.nan;observations['stderr_hz']=np.nan
    # The original detunings-only extraction prefers +y if available within
    # each measured color, while characterization plotting also shows +.
    colors=run.metadata['colors']
    y_colors={colors[str(int(r.qubit))] for r in terms.itertuples() if r.kind=='detuning' and r.recovery_state=='+y'}
    for idx,row in observations.iterrows():
        if row.kind=='reference': reason='reference_only'
        elif row.status!='ok': reason=row.status
        elif not row.has_frequency_error: reason='missing_frequency_uncertainty'
        elif not row.within_nyquist: reason='outside_nyquist'
        elif run.metadata['task']=='detunings' and colors[str(int(row.qubit))] in y_colors and row.recovery_state!='+y': reason='prefer_plus_y_readout'
        else: reason='accepted'
        observations.at[idx,'reason']=reason
        if reason!='accepted': continue
        frequency,branch=signed_frequency(row)
        observations.at[idx,'included']=True
        observations.at[idx,'phase_branch']=branch
        observations.at[idx,'estimate_hz']=(frequency*1e6-run.artificial_detuning_hz(int(row.qubit)))/row.coefficient
        observations.at[idx,'stderr_hz']=row.frequency_stderr_mhz*1e6/abs(row.coefficient)
    observations['u']=observations.apply(lambda r:min(r.qubit,r.neighbor) if r.kind=='coupling' else np.nan,axis=1)
    observations['v']=observations.apply(lambda r:max(r.qubit,r.neighbor) if r.kind=='coupling' else np.nan,axis=1)
    output=[]
    candidates=observations[observations.kind!='reference'].copy()
    candidates['key']=candidates.apply(lambda r:f'q{int(r.qubit)}' if r.kind=='detuning' else f'e{int(r.u)}_{int(r.v)}',axis=1)
    for _,group in candidates.groupby('key',sort=False):
        first=group.iloc[0];accepted=group[group.included];n=len(accepted)
        output.append(dict(kind=first.kind,qubit=first.qubit if first.kind=='detuning' else np.nan,
                           u=first.u,v=first.v,estimate_hz=accepted.estimate_hz.mean() if n else np.nan,
                           # Independent fitted-frequency errors; repeat correlations
                           # and model systematics are not included in this propagation.
                           stderr_hz=np.sqrt(np.sum(accepted.stderr_hz**2))/n if n else np.nan,
                           observations=n,identifiable=bool(n),
                           reason='identified' if n else 'no_accepted_fit'))
    return pd.DataFrame(output),observations
