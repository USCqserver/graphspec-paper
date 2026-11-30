"""Build and solve the MFA frequency equations with an auditable row ledger."""
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from scipy.linalg import svd

@dataclass
class MFAResult:
    parameters: pd.DataFrame
    equations: pd.DataFrame
    diagnostics: dict
    matrix: np.ndarray
    rhs_mhz: np.ndarray
    sigma_mhz: np.ndarray


def extract_mfa(run,fits,graph,relative_window=.33):
    qubits=run.qubits; edges=graph['interaction_edges']
    descriptors=[dict(kind='detuning',qubit=q,u=None,v=None) for q in qubits]
    descriptors += [dict(kind='coupling',qubit=None,u=u,v=v) for u,v in edges]
    qi={q:i for i,q in enumerate(qubits)}
    ei={tuple(sorted(e)):len(qubits)+i for i,e in enumerate(edges)}
    lookup=fits.set_index(['experiment_id','qubit'])
    neighbors={q:[] for q in qubits}
    for u,v in edges: neighbors[u].append(v);neighbors[v].append(u)
    rows=[];a=[];b=[];sigma=[]
    for ex in run.experiments:
        baseline=all(state=='+' for state in ex['prep_states'].values())
        for q in qubits:
            fit=lookup.loc[(ex['experiment_id'],q)]
            weights=np.zeros(len(descriptors));weights[qi[q]]=1.
            for neighbor in neighbors[q]:
                z={'0':1.,'1':-1.,'+':0.}[ex['prep_states'][str(neighbor)]]
                weights[ei[tuple(sorted((q,neighbor)))]]=.5*z
            fa=run.artificial_detuning_hz(q)/1e6
            if ex['prep_states'][str(q)]!='+': reason='spectator_population'
            elif fit.status!='ok': reason=fit.status
            elif not fit.has_frequency_error: reason='missing_frequency_uncertainty'
            elif not np.isclose(abs(fit.frequency_mhz),fa,rtol=relative_window,atol=1e-8): reason='outside_frequency_window'
            elif not baseline and not np.any(weights[len(qubits):]): reason='duplicates_baseline_equation'
            else: reason='accepted'
            coefficients={str(i):float(w) for i,w in enumerate(weights) if w}
            rows.append(dict(run_id=run.run_id,experiment_id=ex['experiment_id'],qubit=q,
                             included=reason=='accepted',reason=reason,
                             coefficients=json.dumps(coefficients,sort_keys=True),
                             rhs_mhz=abs(fit.frequency_mhz)-fa,sigma_mhz=fit.frequency_stderr_mhz))
            if reason=='accepted':
                a.append(weights);b.append(abs(fit.frequency_mhz)-fa);sigma.append(fit.frequency_stderr_mhz)
    if not a: raise ValueError('No accepted MFA frequency equations')
    a,b,sigma=np.asarray(a),np.asarray(b),np.asarray(sigma)
    aw,bw=a/sigma[:,None],b/sigma
    # Full column-space SVD; the returned null space detects combinations as
    # well as entirely absent columns. Unidentifiable coordinates stay missing.
    u,s,vt=svd(aw,full_matrices=True)
    tol=max(aw.shape)*np.finfo(float).eps*s[0]
    rank=int(np.sum(s>tol))
    vr=vt[:rank].T
    solution=vr@((u[:,:rank].T@bw)/s[:rank])
    covariance=(vr/(s[:rank]**2))@vr.T
    null=vt[rank:]
    identifiable=np.ones(a.shape[1],dtype=bool) if not len(null) else np.linalg.norm(null,axis=0)<1e-8
    values=solution*1e6; errors=np.sqrt(np.maximum(np.diag(covariance),0))*1e6
    parameters=pd.DataFrame(descriptors)
    parameters['estimate_hz']=np.where(identifiable,values,np.nan)
    parameters['stderr_hz']=np.where(identifiable,errors,np.nan)
    parameters['identifiable']=identifiable
    parameters['reason']=np.where(identifiable,'identified','unconstrained_by_retained_equations')
    equations=pd.DataFrame(rows)
    equations.loc[equations.included,'residual_mhz']=a@solution-b
    diagnostics=dict(candidate_parameters=a.shape[1],equations=a.shape[0],rank=rank,
                     identifiable_parameters=int(identifiable.sum()),
                     nullity=int(a.shape[1]-rank),svd_tolerance=float(tol),
                     weighted_residual_sum_squares=float(np.sum(((a@solution-b)/sigma)**2)),
                     relative_frequency_window=relative_window,
                     covariance='inverse weighted information on identifiable subspace; no second redchi rescaling')
    return MFAResult(parameters,equations,diagnostics,a,b,sigma)
