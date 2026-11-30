"""Portable Matplotlib figures; no external TeX or system-specific fonts."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .fitting import decay_cosine
from .chadd import retained_terms

COLORS={0:'tab:red',1:'tab:green',2:'tab:blue',3:'tab:orange',4:'tab:purple'}


def plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.dpi':120,
                         'savefig.dpi':180,'text.usetex':False,'axes.spines.top':False,
                         'axes.spines.right':False})


def save_figure(fig,root,name):
    directory=Path(root)/'results/figures';directory.mkdir(parents=True,exist_ok=True)
    for extension in ['pdf','png']:
        fig.savefig(directory/f'{name}.{extension}',bbox_inches='tight')
    return directory/f'{name}.pdf'


def _metadata(run,ex,qubit,terms):
    colors={int(q):c for q,c in run.metadata['colors'].items()}
    if run.metadata['method']=='mfa':
        spectators=[q for q in run.qubits if ex['prep_states'][str(q)] in ['0','1']]
        if not spectators: return '0.45','o','solid','All qubits |+⟩; detuning baseline'
        color=colors[spectators[0]];state=ex['prep_states'][str(spectators[0])]
        return COLORS[color],'s','solid' if state=='0' else 'dashed',f'Color {color} in |{state}⟩'
    # Gray is the all-plus plain CHaDD comparison shared across colors.
    if ex['experiment_type']=='CHaDD' and all(s=='+' for s in ex['prep_states'].values()):
        return '0.45','o','solid','Plain CHaDD; all |+⟩'
    main=ex['main_colors']; measured=colors[qubit]
    entry=terms[(terms.experiment_id==ex['experiment_id'])&(terms.qubit==qubit)]
    color=measured if measured in main else main[0]
    kind=entry.iloc[0]['kind'] if len(entry) else 'spectator'
    if kind=='coupling': color=colors[int(entry.iloc[0].neighbor)]
    return COLORS[color],'o','dashed' if ex['experiment_type']=='CHaDD' else 'solid',f'{ex["experiment_type"]}; main colors {main}'


def characterization_selection(run):
    """The five + readout/zero-spectator settings used for Fig. 2/3ab."""
    if run.metadata['method']!='chadd' or run.metadata['task']!='detunings': return run.experiments
    selected=[]
    for ex in run.experiments:
        setting=ex['settings']
        if setting.get('recovery_state')!='+': continue
        if setting.get('spectator_prep_state')=='0': selected.append(ex)
        elif setting.get('spectator_prep_state')=='+' and ex['experiment_type']=='CHaDD': selected.append(ex)
    return selected


def plot_qubit(run,fits,graph,qubit=80,experiments=None,show_spectators=True):
    plot_style();fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained')
    selected=run.experiments if experiments is None else experiments
    terms=retained_terms(run,graph) if run.metadata['method']=='chadd' else None
    index=fits.set_index(['experiment_id','qubit'])
    for ex in selected:
        probe=ex['prep_states'][str(qubit)]=='+'
        if not probe and not show_spectators: continue
        if run.metadata['method']=='chadd' and not show_spectators and int(run.metadata['colors'][str(qubit)]) not in ex['main_colors']: continue
        trace=run.signals[(run.signals.experiment_id==ex['experiment_id'])&(run.signals.qubit==qubit)]
        color,marker,style,label=_metadata(run,ex,qubit,terms)
        fit=index.loc[(ex['experiment_id'],qubit)]
        if fit.status=='ok':
            if run.metadata['method']=='mfa':
                expression=rf'$f_a+d_{{{qubit}}}$'
                for u,v in graph['interaction_edges']:
                    neighbor=v if u==qubit else u if v==qubit else None
                    if neighbor is None: continue
                    state=ex['prep_states'][str(neighbor)]
                    if state in ['0','1']:
                        sign='+' if state=='0' else '-'
                        expression+=rf'${sign}j_{{{min(qubit,neighbor)},{max(qubit,neighbor)}}}/2$'
            else:
                entry=terms[(terms.experiment_id==ex['experiment_id'])&(terms.qubit==qubit)]
                if len(entry):
                    term=entry.iloc[0]
                    if term.kind=='detuning': expression=rf'$f_a+d_{{{qubit}}}$'
                    elif term.kind=='reference': expression=r'$f_a$ (reference)'
                    else:
                        other=int(term.neighbor);sign='+' if term.coefficient>0 else '-'
                        expression=rf'$f_a{sign}j_{{{min(qubit,other)},{max(qubit,other)}}}/2$'
                else: expression=label
            uncertainty=f' ± {fit.frequency_stderr_mhz:.3f}' if np.isfinite(fit.frequency_stderr_mhz) else ''
            label=f'{expression} = {fit.frequency_mhz:.3f}{uncertainty} MHz'
        elif not probe: label+=' (spectator population)'
        ax.errorbar(trace.time_us,trace.population,yerr=trace['sem'],color=color,
                    marker=marker,ms=3,linestyle='none',capsize=2,label=label)
        if fit.status=='ok':
            times=np.linspace(trace.time_us.min(),trace.time_us.max(),400)
            prediction=decay_cosine(times,fit.amplitude,fit.decay_time_us,fit.frequency_mhz,fit.phase_rad,fit.baseline)
            ax.plot(times,prediction,color=color,linestyle=style,lw=1.2)
        else: ax.plot(trace.time_us,trace.population,color=color,linestyle=style,lw=.8)
    ax.set(xlabel='Evolution time (µs)',ylabel='Measured ground-state population',
           title=f'{run.metadata["method"].upper() if run.metadata["method"]=="mfa" else "CHaDD"} GraphSpec: qubit {qubit}')
    ax.legend(loc='upper left',bbox_to_anchor=(1.02,1),fontsize=8)
    return fig,ax


def plot_chip(run,graph,experiments=None):
    plot_style();fig,axes=plt.subplots(7,12,figsize=(19,13),sharex=True,sharey=True)
    fig.subplots_adjust(left=.05,right=.995,bottom=.13,top=.95,hspace=.32,wspace=.15)
    terms=retained_terms(run,graph) if run.metadata['method']=='chadd' else None
    selected=run.experiments if experiments is None else experiments
    grouped=run.signals.groupby(['experiment_id','qubit'])
    for q in range(84):
        ax=axes[q%7,11-q//7]
        if q not in run.qubits: ax.set_visible(False);continue
        for ex in selected:
            trace=grouped.get_group((ex['experiment_id'],q))
            color,_,style,_=_metadata(run,ex,q,terms)
            ax.errorbar(trace.time_us,trace.population,trace['sem'],color=color,linestyle=style,lw=.65,elinewidth=.4)
        ax.set_title(f'Qubit {q}',fontsize=8)
        ax.tick_params(labelsize=6);ax.set_ylim(-.05,1.05)
    fig.supxlabel('Evolution time (µs)',y=.085);fig.supylabel('Measured ground-state population',x=.008)
    method='MFA' if run.metadata['method']=='mfa' else 'CHaDD'
    fig.suptitle(f'{method} GraphSpec — {run.run_id}',fontsize=15)
    # A compact, shared legend explains the trace styling without covering panels.
    handles=[];labels=[]
    for ex in selected:
        color,_,style,label=_metadata(run,ex,80,terms)
        handle,=axes[0,0].plot([],[],color=color,linestyle=style)
        handles.append(handle);labels.append(label)
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncols=min(len(labels),4),fontsize=7)
    return fig,axes


def plot_fit_quality(fits):
    plot_style();fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    values=fits.loc[(fits.status=='ok')&np.isfinite(fits.redchi),'redchi']
    ax.hist(values,bins=40,color='tab:blue')
    ax.set(xlabel='Reduced χ²',ylabel='Number of fitted probe traces',title='Fit quality (all converged probe fits)')
    return fig,ax


def plot_correction(comparison,method):
    plot_style();selected=comparison[(comparison.method==method)&comparison.figure_included]
    if selected.empty: raise ValueError(f'No included estimates for {method}')
    # Both panels of each method use exactly the same bin edges.
    bins=np.histogram_bin_edges(selected.estimate_hz/1000,bins=50)
    fig,axes=plt.subplots(2,1,figsize=(7,7),sharex=True,layout='constrained')
    for ax,role,label in zip(axes,['diagnostic','post_correction'],['Diagnostic','Post-correction'],strict=True):
        group=selected[selected.scan_role==role];values=group.estimate_hz/1000
        excluded=comparison[(comparison.method==method)&(comparison.scan_role==role)&~comparison.figure_included].qubit.to_list()
        ax.hist(values,bins=bins,color='tab:blue',edgecolor='white',linewidth=.3)
        ax.set(title=label,ylabel='Number of qubits')
        ax.text(.98,.96,f'n = {len(values)}; excluded {excluded}\nmean = {values.mean():.1f} kHz\nsample SD = {values.std(ddof=1):.1f} kHz',
                ha='right',va='top',transform=ax.transAxes,fontsize=9,
                bbox=dict(facecolor='white',edgecolor='0.8',alpha=.9))
    axes[-1].set_xlabel('Estimated detuning Δ/(2π) (kHz)')
    fig.suptitle(f'{"MFA" if method=="mfa" else "CHaDD"} GraphSpec detuning correction')
    return fig,axes
