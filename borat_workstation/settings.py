from dataclasses import dataclass, asdict
from pathlib import Path
import math
import json

ROOT = Path(__file__).resolve().parent.parent

@dataclass(frozen=True)
class Settings:
    v_start: float = -0.20
    v_vertex: float = 0.60
    v_end: float = -0.20
    scan_rate_v_per_s: float = 0.02
    step_v: float = 0.01
    n_cycles: int = 1
    n_repeats: int = 1
    equilibration_s: float = 2.0
    settle_s: float = 0.10
    averages: int = 1
    rf_ohm: float = 1000.0
    dummy_ohm: float = 10000.0
    tracking_limit_v: float = 0.025
    current_limit_ma: float = 1.0
    tia_limit_v: float = 3.0
    ce_limit_v: float = 5.0
    ce_divider_ratio: float = 133/33
    temperature_interval_s: float = 1.0
    ntc_r0_ohm: float = 10000.0
    ntc_beta_k: float = 3950.0
    ntc_offset_c: float = 0.0
    analyte: str = 'Ascorbic acid'
    concentration_m: float = 0.05
    electrolyte: str = 'KCl'
    electrolyte_m: float = 0.1
    solvent: str = 'Distilled water'
    electrode_area_cm2: float = 0.0
    sample_area_cm2: float = 0.1
    filter_window: int = 11
    peak_prominence_ua: float = 2.0
    notes: str = ''

    def validate(self, live=False):
        d=asdict(self)
        for k,v in d.items():
            if isinstance(v,(float,int)) and not math.isfinite(v): raise ValueError(f'{k}: nonfinite')
        for k in ('scan_rate_v_per_s','step_v','rf_ohm','dummy_ohm','tracking_limit_v','current_limit_ma','tia_limit_v','ce_limit_v','ce_divider_ratio','temperature_interval_s','ntc_r0_ohm','ntc_beta_k','sample_area_cm2','peak_prominence_ua'):
            if d[k] <= 0: raise ValueError(f'{k} must be positive')
        if self.v_start==self.v_vertex or self.v_end==self.v_vertex or (self.v_vertex-self.v_start)*(self.v_vertex-self.v_end)<=0: raise ValueError('Vertex must be outside start/end, forming a reverse sweep')
        if self.n_cycles>1 and self.v_end!=self.v_start: raise ValueError('Multiple cycles require end = start')
        for k,limit in [('n_cycles',20),('n_repeats',20),('averages',10)]:
            if not isinstance(d[k],int) or not 1<=d[k]<=limit: raise ValueError(f'{k}: use integer 1–{limit}')
        if self.filter_window<5 or self.filter_window%2!=1: raise ValueError('Filter window must be odd and at least 5')
        if min(self.equilibration_s,self.settle_s,self.electrode_area_cm2,self.concentration_m,self.electrolyte_m)<0: raise ValueError('Negative setting')
        if self.step_v>min(abs(self.v_vertex-self.v_start),abs(self.v_vertex-self.v_end)): raise ValueError('Step exceeds sweep leg')
        if (abs(self.v_vertex-self.v_start)+abs(self.v_vertex-self.v_end))/self.step_v*self.n_cycles*self.n_repeats>100000: raise ValueError('Too many points')
        if live:
            if max(abs(self.v_start),abs(self.v_vertex),abs(self.v_end))>0.8: raise ValueError('Prototype live window limited to ±0.8 V; not a validated chemical window')
            if self.tia_limit_v>3 or self.ce_limit_v>5 or self.current_limit_ma>1 or self.tracking_limit_v>0.05: raise ValueError('Prototype safety limits exceeded')
            if not 1000<=self.rf_ohm<=100000 or not 9000<=self.dummy_ohm<=11000 or not 3.8<=self.ce_divider_ratio<=4.3: raise ValueError('Check Rf, 10 kΩ dummy and CE divider')
            if self.settle_s<0.08 or self.step_v/self.scan_rate_v_per_s < self.settle_s+0.15*self.averages+0.15: raise ValueError('Step period too short; reduce scan rate or increase step')
        return self

    def hardware_key(self):
        return {k:getattr(self,k) for k in ('rf_ohm','dummy_ohm','ce_divider_ratio','ntc_r0_ohm','ntc_beta_k','ntc_offset_c','tracking_limit_v','current_limit_ma','tia_limit_v','ce_limit_v')}


def read_repository_sample(path=None):
    path=Path(path) if path else ROOT/'sample_dataset.txt'
    if not path.is_file(): path=ROOT/'borat_workstation'/'repository_sample_snapshot.txt'
    values={}
    for line in path.read_text(encoding='utf-8').splitlines():
        line=line.split('#',1)[0].strip()
        if line:
            k,v=line.split(':',1); values[k.removeprefix('CFG.').strip()]=v.strip()
    required=('v_start','v_vertex','v_end','scan_rate_v_per_s','step_v','n_cycles','n_repeats','shunt_ohm','electrode_area_cm2')
    for k in required:
        if k not in values: raise ValueError('Repository sample missing '+k)
    return path,values
