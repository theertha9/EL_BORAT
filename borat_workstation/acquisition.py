import csv, math, time, json, hashlib
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from .settings import read_repository_sample

FIELDS='sample_idx cycle branch t_rel_s command_time_s v_cmd_v pv1_cmd_v v_ref_buffer_v v_meas_v v_curr_sense_v current_a current_ua ce_drive_v tracking_error_v resistance_ohm temp_c temp_timestamp_s deadline_lateness_s'.split()

def utc(): return datetime.now(timezone.utc).isoformat()
def resistance_to_c(r,s):
    if not math.isfinite(r) or not 100<=r<=100000: raise ValueError('SEN resistance outside 100–100000 ohm')
    return 1/(1/298.15+math.log(r/s.ntc_r0_ohm)/s.ntc_beta_k)-273.15+s.ntc_offset_c

def sweep(s):
    result=[]; t=0.; previous=None
    for cycle in range(1,s.n_cycles+1):
        for a,b,branch in [(s.v_start,s.v_vertex,'forward'),(s.v_vertex,s.v_end,'reverse')]:
            n=math.ceil(abs(b-a)/s.step_v-1e-10)
            for v in np.linspace(a,b,n+1):
                v=float(v)
                if previous is not None and abs(v-previous)<1e-10: continue
                if previous is not None: t+=abs(v-previous)/s.scan_rate_v_per_s
                result.append((cycle,branch,t,v)); previous=v
    return result

@contextmanager
def device_session(factory=None):
    if factory is None:
        from eyes17 import eyes
        factory=eyes.open
    p=factory()
    if p is None or not getattr(p,'connected',False): raise RuntimeError('ExpEYES not connected; check USB/driver and close other apps')
    try: yield p
    finally:
        close=getattr(p,'close',None)
        if callable(close): close()
        else:
            fd=getattr(getattr(p,'H',None),'fd',None)
            if fd is not None and callable(getattr(fd,'close',None)): fd.close()

def identity(p): return str(getattr(p,'version','unknown'))
def read_v(p,ch):
    v=float(p.get_voltage(ch))
    if not math.isfinite(v): raise RuntimeError('Invalid '+ch+' reading')
    return v

def check_device(factory=None):
    with device_session(factory) as p:
        return {'connected':True,'version':identity(p),'A1_v':read_v(p,'A1'),'A2_v':read_v(p,'A2'),'A3_v':read_v(p,'A3')}

def wait_until(t,stop):
    while True:
        if stop.is_set(): raise InterruptedError('Stopped by operator')
        dt=t-time.perf_counter()
        if dt<=0: return
        stop.wait(min(dt,0.025))

def measure(p,s,offset=0,record=None):
    readings=[]
    for j in range(s.averages):
        reading=(read_v(p,'A1'),read_v(p,'A2'),read_v(p,'A3')); readings.append(reading)
        if record: record(j,reading)
    for a,b,c in readings:
        if abs(a)>2 or abs(b)>s.tia_limit_v or abs(c*s.ce_divider_ratio)>s.ce_limit_v or abs((b-offset)/s.rf_ohm)*1000>s.current_limit_ma: raise RuntimeError(f'Limit exceeded A1={a:.4g}, A2={b:.4g}, A3={c:.4g}; OPEN physical CE switch')
    a,b,c=np.mean(readings,axis=0)
    return float(a),float(b),float(c*s.ce_divider_ratio),readings

def reset(p):
    p.set_pv1(0.0)

def calibrate(s,stop,factory=None):
    s.validate(live=True)
    rows=[]
    with device_session(factory) as p:
        ver=identity(p)
        try:
            reset(p); wait_until(time.perf_counter()+0.5,stop)
            a,offset,ce,_=measure(p,s)
            if abs(a)>0.025 or abs(offset)>0.05: raise RuntimeError('Zero test failed')
            for e in (-0.2,0.0,0.2):
                p.set_pv1(-e); wait_until(time.perf_counter()+0.3,stop)
                a,b,ce,_=measure(p,s,offset); i=(b-offset)/s.rf_ohm; expected=e/s.dummy_ohm
                # 5 µA absolute floor allows for ADC/offset uncertainty at low gain.
                passed=abs(-a-e)<=s.tracking_limit_v and abs(i-expected)<=max(5e-6,abs(expected)*0.15) and abs(ce+e*(1+2000/s.dummy_ohm))<=0.10
                rows.append(dict(E_v=e,A1_v=a,A2_v=b,CE_v=ce,current_a=i,expected_a=expected,passed=bool(passed)))
            r=float(p.get_resistance()); temp=resistance_to_c(r,s)
        finally: reset(p)
    return dict(created_utc=utc(),hardware=s.hardware_key(),version=ver,offset_v=offset,tests=rows,temperature_c=temp,resistance_ohm=r,passed=all(x['passed'] for x in rows))

def check_calibration(s,cal):
    if not cal or not cal.get('passed') or cal.get('hardware')!=s.hardware_key(): raise ValueError('Run a passing dummy-cell calibration with current hardware settings first')
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(cal['created_utc'])).total_seconds()
    if not 0<=age<=3600: raise ValueError('Calibration expired (1 hour)')

def live_repeat(s,cal,folder,stop,emit=lambda x:None,factory=None):
    s.validate(live=True); check_calibration(s,cal)
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'raw.csv'; meta={'source':'live','created_utc':utc(),'complete':False,'settings':vars(s),'calibration':cal,'rows':0,'error':None}
    # Preserve instrument samples separately, including failed readings when available.
    try:
        with path.open('x',newline='') as f, (folder/'individual_samples.csv').open('x',newline='') as g, device_session(factory) as p:
            writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); f.flush()
            iw=csv.writer(g); iw.writerow(['sample_idx','subsample','A1_v','A2_v','A3_v']); g.flush()
            try:
                if identity(p)!=cal['version']: raise RuntimeError('Device version changed since calibration')
                plan=sweep(s); p.set_pv1(-plan[0][3]); wait_until(time.perf_counter()+s.equilibration_s,stop)
                t0=time.perf_counter(); next_temp=0.
                for idx,(cycle,branch,target,e) in enumerate(plan):
                    wait_until(t0+target,stop); started=time.perf_counter(); late=started-t0-target
                    if late>max(.025,.05*s.step_v/s.scan_rate_v_per_s): raise RuntimeError('Missed sweep deadline; reduce rate')
                    p.set_pv1(-e); wait_until(started+s.settle_s,stop)
                    def record(j,vals):
                        iw.writerow([idx,j,*vals]); g.flush()
                    before=time.perf_counter(); a,b,ce,individual=measure(p,s,cal['offset_v'],record); stamp=(before+time.perf_counter())/2-t0
                    i=(b-cal['offset_v'])/s.rf_ohm; err=abs(-a-e)
                    row=dict(sample_idx=idx,cycle=cycle,branch=branch,t_rel_s=stamp,command_time_s=started-t0,v_cmd_v=e,pv1_cmd_v=-e,v_ref_buffer_v=a,v_meas_v=-a,v_curr_sense_v=b,current_a=i,current_ua=i*1e6,ce_drive_v=ce,tracking_error_v=err,deadline_lateness_s=late)
                    temp_error=None
                    if stamp>=next_temp:
                        ts=time.perf_counter()
                        try:
                            r=float(p.get_resistance()); row.update(resistance_ohm=r,temp_timestamp_s=(ts+time.perf_counter())/2-t0); row['temp_c']=resistance_to_c(r,s)
                        except Exception as ex: temp_error=ex
                        next_temp=stamp+s.temperature_interval_s
                    writer.writerow(row); f.flush(); meta['rows']+=1; emit(row)
                    if temp_error: raise RuntimeError(f'Temperature acquisition failed: {temp_error}')
                    if err>s.tracking_limit_v: raise RuntimeError('Potential tracking failed; OPEN physical CE switch')
                meta['complete']=True
            finally:
                try: reset(p)
                except Exception as ex: meta['complete']=False; raise RuntimeError(f'PV1 reset failed: {ex}; OPEN physical CE switch') from ex
    except Exception as ex:
        meta['complete']=False; meta['error']=str(ex)
    finally: (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return path,meta

def sample_repeat(s,folder,repeat_idx,config_path=None):
    # Reimplements the existing repository's offline model using its sample settings.
    src,cfg=read_repository_sample(config_path)
    a,b,c=[float(cfg[k]) for k in ('v_start','v_vertex','v_end')]; rate=float(cfg['scan_rate_v_per_s']); step=float(cfg['step_v'])
    if not all(map(math.isfinite,(a,b,c,rate,step))) or rate<=0 or step<=0 or abs(b-a)/step+abs(c-b)/step>100000 or a==b or c==b: raise ValueError('Invalid repository sample sweep')
    if int(cfg['n_cycles'])!=1: raise ValueError('Original repository synthetic model supports one cycle per trace')
    vf=np.linspace(a,b,round(abs(b-a)/step)+1); vr=np.linspace(b,c,round(abs(c-b)/step)+1)[1:]; v=np.r_[vf,vr]; mask=np.arange(len(v))<len(vf)
    rng=np.random.default_rng(100+repeat_idx); noise=rng.normal(0,.35,len(v)); scale=np.sqrt(rate/.05)
    faradaic=np.where(mask,17*scale*np.exp(-((v-.25)/.065)**2),-16.5*scale*np.exp(-((v-.16)/.065)**2))
    area=s.sample_area_cm2 if cfg['electrode_area_cm2'].lower()=='none' else float(cfg['electrode_area_cm2'])
    if not math.isfinite(area) or area<=0: raise ValueError('Invalid sample area')
    cap=np.where(mask,1,-1)*np.sign(b-a)*20*area*rate; i=faradaic+cap+noise; vm=v+rng.normal(0,.0005,len(v)); times=np.linspace(0,(abs(b-a)+abs(c-b))/rate,len(v))
    folder.mkdir(parents=True,exist_ok=False); path=folder/'raw.csv'
    with path.open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['sample_idx','cycle','branch','t_rel_s','v_cmd_v','v_meas_v','v_curr_sense_v','current_a','current_ua','temp_c','faradaic_current_ua','capacitive_background_ua','random_noise_ua'])
        for j in range(len(v)): w.writerow([j,1,'forward' if mask[j] else 'reverse',times[j],v[j],vm[j],i[j]*1e-6*float(cfg['shunt_ohm']),i[j]*1e-6,i[j],25+.05*repeat_idx,faradaic[j],cap[j],noise[j]])
    meta=dict(source='repository_synthetic',complete=True,created_utc=utc(),rows=len(v),configuration_path=str(src),configuration_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),repository_config=cfg,assumed_area_cm2=area,model='Original reversible two-peak synthetic model; temperature is assigned, not sensed. No chemical identity established.',settings={'scan_rate_v_per_s':rate,'v_start':a,'v_vertex':b,'v_end':c,'step_v':step,'electrode_area_cm2':0})
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8'); return path,meta
