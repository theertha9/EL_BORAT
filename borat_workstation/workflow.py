from pathlib import Path
from datetime import datetime
import os, uuid
from .settings import ROOT
from .acquisition import sample_repeat, live_repeat, check_calibration
from .analysis import analyze, report, import_trace

def run(mode,s,stop,emit=lambda kind,payload:None,cal=None,source=None,factory=None):
    s.validate(live=mode=='live')
    if mode=='live': check_calibration(s,cal)
    root=Path(os.environ.get('DATA_DIR',ROOT/'data'))/'workstation'/f'{datetime.now():%Y%m%d_%H%M%S}_{mode}_{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True,exist_ok=False); results=[]
    for rep in range(1,(1 if mode=='import' else s.n_repeats)+1):
        if stop.is_set(): break
        emit('log',f'Run {rep} started')
        folder=root/f'repeat_{rep:02d}'
        if mode=='sample': path,meta=sample_repeat(s,folder,rep)
        elif mode=='live': path,meta=live_repeat(s,cal,folder,stop,lambda row:emit('sample',row),factory)
        elif mode=='import': path,meta=import_trace(source,folder)
        else: raise ValueError('Unknown mode')
        try: m=analyze(path,meta,s)
        except Exception as e: m=None; meta={**meta,'error':str(meta.get('error') or '')+'; analysis: '+str(e)}; emit('log',meta['error'])
        results.append((path,meta,m)); emit('result',(path,meta,m))
        if meta.get('complete') is False and mode=='live': break
    result=report(root,results,s); emit('log',f'Report: {result}'); return result,results
