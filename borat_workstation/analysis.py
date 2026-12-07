import html, json, math, shutil, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy.integrate import trapezoid
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .acquisition import utc


def import_trace(source, folder):
    source=Path(source); folder.mkdir(parents=True,exist_ok=False)
    dest=folder/'raw.csv'; shutil.copyfile(source,dest)
    sidecar=source.with_suffix('.meta.json')
    if not sidecar.exists(): sidecar=source.parent/'metadata.json'
    meta={'source':'imported_unverified','complete':None,'created_utc':utc(),'original_path':str(source),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'settings':{}}
    if sidecar.exists():
        original=json.loads(sidecar.read_text(encoding='utf-8')); shutil.copyfile(sidecar,folder/'original_metadata.json'); meta['original_metadata']=original
        if original.get('simulated') is True or original.get('source')=='repository_synthetic': meta['source']='imported_synthetic'
        meta['complete']=original.get('complete',original.get('acquisition',{}).get('complete'))
        meta['settings']=original.get('settings',original.get('program_config',{}))
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8'); return dest,meta


def load_trace(path):
    df=pd.read_csv(path)
    # Explicit units only; never guess whether current is in A or µA.
    aliases={'Potential/V':'v_meas_v','Current/A':'current_a','Potential (V)':'v_meas_v','Current (A)':'current_a','Current (uA)':'current_ua'}
    df=df.rename(columns={k:v for k,v in aliases.items() if k in df and v not in df})
    if 'current_ua' not in df and 'current_a' in df: df['current_ua']=pd.to_numeric(df.current_a,errors='raise')*1e6
    if 'current_a' not in df and 'current_ua' in df: df['current_a']=pd.to_numeric(df.current_ua,errors='raise')*1e-6
    for k in ('v_meas_v','current_ua'):
        if k not in df: raise ValueError('CSV requires v_meas_v and current_a or current_ua (explicit units)')
        df[k]=pd.to_numeric(df[k],errors='raise')
        if not np.isfinite(df[k]).all(): raise ValueError('Nonfinite '+k)
    if len(df)<3: raise ValueError('At least three readings required')
    if 't_rel_s' in df:
        df['t_rel_s']=pd.to_numeric(df.t_rel_s,errors='raise')
        if not np.isfinite(df.t_rel_s).all() or (df.t_rel_s.diff().dropna()<=0).any(): raise ValueError('Timestamps must be finite and strictly increasing')
    if 'branch' not in df or 'cycle' not in df:
        v=df['v_cmd_v'] if 'v_cmd_v' in df else df.v_meas_v
        direction=np.sign(np.diff(v.to_numpy())); nz=direction[direction!=0]; first=nz[0] if len(nz) else 1
        # Inferred branches may be unreliable for noisy imported measured potentials.
        last=first; cycle=1; branches=['forward']; cycles=[1]
        for x in direction:
            if x!=0 and x!=last:
                if x==first: cycle+=1
                last=x
            branches.append('forward' if last==first else 'reverse'); cycles.append(cycle)
        df['branch']=branches; df['cycle']=cycles; df.attrs['inferred_branches']=True
    return df


def peak(v,i,kind,prom):
    sign=1 if kind=='anodic' else -1
    idx,props=find_peaks(sign*i,prominence=prom)
    if not len(idx): return None
    j=int(np.argmax(props['prominences'])); k=int(idx[j]); return {'potential_v':float(v[k]),'current_ua':float(i[k]),'prominence_ua':float(props['prominences'][j])}


def analyze(path,meta,s):
    df=load_trace(path); out=path.parent; filtered=np.array(df.current_ua,dtype=float); peaks=[]
    for (cycle,branch),g in df.groupby(['cycle','branch'],sort=False):
        ids=g.index.to_numpy(); v=g.v_meas_v.to_numpy(); i=g.current_ua.to_numpy(); n=min(s.filter_window,len(i) if len(i)%2 else len(i)-1)
        f=savgol_filter(i,n,2) if n>=5 else i.copy(); filtered[ids]=f
        for kind in ('anodic','cathodic'):
            raw=peak(v,i,kind,s.peak_prominence_ua); smooth=peak(v,f,kind,s.peak_prominence_ua); shift=change=None; passed=None
            if raw and smooth and raw['current_ua']!=0:
                shift=abs(raw['potential_v']-smooth['potential_v']); change=abs(raw['current_ua']-smooth['current_ua'])/abs(raw['current_ua'])*100; passed=bool(shift<=.01 and change<=5)
            peaks.append(dict(cycle=int(cycle),branch=str(branch),kind=kind,raw=raw,filtered=smooth,shift_v=shift,current_change_pct=change,filter_pass=passed))
    df['filtered_current_ua']=filtered
    if meta['source']=='live' and meta.get('settings',{}).get('electrode_area_cm2',0)>0: df['current_density_ua_cm2']=df.current_ua/meta['settings']['electrode_area_cm2']
    df.to_csv(out/'processed.csv',index=False)
    res=df.current_ua.to_numpy()-filtered; metrics={'points':len(df),'residual_rms_ua':float(np.sqrt(np.mean(res**2))),'raw_peak_to_peak_ua':float(df.current_ua.max()-df.current_ua.min()),'peaks':peaks,'inferred_branches':bool(df.attrs.get('inferred_branches',False))}
    if 't_rel_s' in df:
        t=df.t_rel_s.to_numpy(); metrics['duration_s']=float(t[-1]-t[0]); metrics['net_charge_uc']=float(trapezoid(df.current_ua,t));
        if 'v_cmd_v' in df:
            cmdt=df.command_time_s if 'command_time_s' in df else df.t_rel_s
            metrics['achieved_command_rate_v_s']=float(np.abs(np.diff(df.v_cmd_v)).sum()/(cmdt.iloc[-1]-cmdt.iloc[0]))
    if 'temp_c' in df:
        temp=pd.to_numeric(df.temp_c,errors='coerce').dropna(); temp=temp[np.isfinite(temp)]
        if len(temp): metrics['temperature']={'count':len(temp),'min_c':float(temp.min()),'max_c':float(temp.max()),'mean_c':float(temp.mean())}
    if 'tracking_error_v' in df: metrics['max_tracking_error_v']=float(df.tracking_error_v.max())
    fig=Figure(figsize=(9,7),layout='constrained'); FigureCanvasAgg(fig); ax=fig.subplots(2,2); v=df.v_meas_v; x=df.t_rel_s if 't_rel_s' in df else np.arange(len(df)); xl='Time (s)' if 't_rel_s' in df else 'Sample index'
    ax[0,0].plot(v,df.current_ua,label='Raw',alpha=.6); ax[0,0].plot(v,filtered,label='Filtered'); ax[0,0].set(xlabel='Measured potential (V)',ylabel='Current (µA)',title='Cyclic voltammogram'); ax[0,0].legend()
    ax[0,1].plot(x,v,label='Measured');
    if 'v_cmd_v' in df: ax[0,1].plot(x,df.v_cmd_v,'--',label='Command'); ax[0,1].legend()
    ax[0,1].set(xlabel=xl,ylabel='Potential (V)',title='Potential tracking')
    ax[1,0].plot(x,df.current_ua); ax[1,0].set(xlabel=xl,ylabel='Current (µA)',title='Current vs time/index')
    if 'temp_c' in df and df.temp_c.notna().any():
        tx=df.temp_timestamp_s if 'temp_timestamp_s' in df else x; good=df.temp_c.notna(); ax[1,1].plot(np.asarray(tx)[good],df.temp_c[good],'.-'); ax[1,1].set(xlabel=xl,ylabel='Temperature (°C)',title='Temperature (source-dependent)')
    else: ax[1,1].text(.5,.5,'Temperature not available',ha='center',va='center',transform=ax[1,1].transAxes)
    for a in ax.flat: a.grid(alpha=.2)
    fig.suptitle(meta['source'].replace('_',' ').upper()+(' — incomplete/unverified' if meta.get('complete') is not True else '')); fig.savefig(out/'graphs.png',dpi=150)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding='utf-8'); return metrics


def esc(v): return html.escape(str(v))
def fmt(v): return 'Not available' if v is None else f'{v:.5g}' if isinstance(v,(float,int)) and not isinstance(v,bool) else str(v)
def table(rows): return '<table>'+''.join('<tr>'+''.join('<td>'+esc(fmt(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def report(root,results,s):
    root=Path(root); sections=[]; usable=[]
    for path,meta,m in results:
        name=path.parent.name; source=meta['source']; evidence=source=='live' and meta.get('complete') is True
        if not m:
            sections.append(f'<section><h2>{esc(name)}</h2><p>Acquisition or analysis failed. {esc(meta.get("error"))}</p></section>'); continue
        forward=[p for p in m['peaks'] if p['kind']=='anodic' and p['branch']=='forward' and p['cycle']==1 and p['raw']]
        anod=forward[0] if forward else None
        if evidence and anod: usable.append(anod['raw']['current_ua'])
        findings=[]
        if anod: findings.append(f"Forward oxidation candidate at {anod['raw']['potential_v']:.4f} V, {anod['raw']['current_ua']:.3f} µA. Chemical identity is not established by peak detection alone.")
        else: findings.append('No forward anodic peak met the configured prominence criterion. This does not prove absence of analyte.')
        cath=any(p['raw'] for p in m['peaks'] if p['kind']=='cathodic' and p['branch']=='reverse')
        findings.append('A reverse cathodic candidate was detected; reversibility requires further kinetic testing.' if cath else 'No reverse cathodic candidate met the threshold; consistent with an irreversible response but not proof.')
        if m.get('temperature'): findings.append('Temperature range is reported below. A single run cannot establish temperature dependence.')
        if source!='live': findings.append('Offline data: no new physical measurements. Synthetic peaks cannot establish ascorbic acid behavior; imported provenance is not independently verified.')
        if meta.get('complete') is not True: findings.append('Incomplete or unverified run: exclude from quantitative conclusions.')
        rows=[['Cycle','Branch','Candidate','Raw E (V)','Raw I (µA)','Filtered E (V)','Filtered I (µA)','Shift (V)','Change (%)','Filter target met']]
        for p in m['peaks']:
            a=p['raw'] or {}; b=p['filtered'] or {}; rows.append([p['cycle'],p['branch'],p['kind'],a.get('potential_v'),a.get('current_ua'),b.get('potential_v'),b.get('current_ua'),p['shift_v'],p['current_change_pct'],p['filter_pass']])
        summary=[[k,v] for k,v in m.items() if k not in ('peaks','temperature')]; summary+=list((m.get('temperature') or {}).items())
        sections.append(f'<section><h2>{esc(name)} — {esc(source)}</h2><p>Complete: {esc(meta.get("complete"))}. Error: {esc(meta.get("error"))}</p><img src="{esc(name)}/graphs.png"><h3>Measured or model-derived results</h3>{table(summary)}<h3>Peak candidates and filter check</h3>{table(rows)}<h3>Interpretation</h3><p>{esc(" ".join(findings))}</p><h3>Run metadata and settings</h3><pre>{esc(json.dumps(meta,indent=2))}</pre><p><a href="{esc(name)}/raw.csv">Raw data</a> · <a href="{esc(name)}/processed.csv">Processed data</a></p></section>')
    repeat='Not established; need at least three complete, comparable live runs with detected forward peaks.'
    if len(usable)>=3 and abs(np.mean(usable))>0: repeat=f'First-cycle anodic candidate current RSD: {100*np.std(usable,ddof=1)/abs(np.mean(usable)):.2f}% (n={len(usable)}). Confirm equivalent conditions and peak identity before interpreting.'
    actual=any(x[1]['source']=='live' for x in results)
    app='Potential applications, not validated claims: educational electrochemical instrumentation and signal-processing benchmarking. If repeatable ascorbic-acid oxidation is verified against a blank and concentration standards, explore vitamin C quantification and antioxidant sensing. A temperature series with controlled composition, reference-potential correction and replicates could support thermal-response investigations. Selectivity, detection limit and accuracy require dedicated calibration, interferent tests and independent validation.'
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>BORAT experiment report</title><style>body{{font:15px/1.55 Arial,sans-serif;max-width:1050px;margin:35px auto;padding:0 22px;color:#172535}}h1,h2,h3{{color:#163c55}}h2{{border-top:2px solid #c0d4df;padding-top:18px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td{{padding:6px;border:1px solid #cad7df;overflow-wrap:anywhere}}tr:nth-child(odd){{background:#f2f6f8}}img{{max-width:100%}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6f8;padding:12px;font-size:11px}}@media print{{body{{margin:0}}section{{break-before:page}}img,table{{break-inside:avoid}}}}</style><h1>BORAT | Cyclic voltammetry report</h1><p>Generated {esc(utc())} • {'Live acquisition session' if actual else 'Offline analysis session'}</p><h2>Objective and principle</h2><p>Investigate current response to a triangular working-electrode potential sweep and assess temperature and noise. Proposed live system: ExpEYES-17, dual TL072 packages, graphite WE/CE and calomel RE; PV1 is inverted relative to E, A1 senses buffered RE, A2 measures TIA output, A3 monitors attenuated CE drive, SEN reads NTC resistance.</p><h2>Method and quality criteria</h2><p>Live acquisition requires a dummy-cell check, physical validation, calibration and operator supervision. The filter is branch-wise Savitzky–Golay (window {s.filter_window}, polynomial 2); peaks are local prominence candidates (threshold {s.peak_prominence_ua:g} µA). Raw vs filtered peak targets: ≤10 mV shift and ≤5% current change. Residual RMS is removed signal content, not independently measured noise or SNR. Charge is trapezoidal integration where time is available. No automatic baseline subtraction or fabricated missing samples.</p>{''.join(sections)}<h2>Repeatability</h2><p>{esc(repeat)}</p><h2>Possible applications and next steps</h2><p>{esc(app)}</p><h2>Limitations and conclusion</h2><p>Graph features alone cannot establish analyte identity, concentration, reversibility, temperature causality or clinical suitability. Verify blank response, electrode area, reference potential, calibration and circuit stability; KCl is not a pH buffer. No automatic claim of successful hardware validation is made from a sample or imported file.</p></html>'''
    target=root/'report.html'; target.write_text(doc,encoding='utf-8'); return target
