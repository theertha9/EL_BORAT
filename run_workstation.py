"""Offline CLI; live acquisition is intentionally gated through the GUI."""
import argparse, threading
from dataclasses import replace
from borat_workstation.settings import Settings, read_repository_sample
from borat_workstation.workflow import run

def main():
    p=argparse.ArgumentParser(description='BORAT offline workstation'); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--sample','--simulate',action='store_true'); g.add_argument('--import-csv'); p.add_argument('--repeats',type=int); p.add_argument('--sample-area',type=float,default=.1); a=p.parse_args(); repeats=a.repeats if a.repeats is not None else int(read_repository_sample()[1]['n_repeats']) if a.sample else 1
    s=replace(Settings(),n_repeats=repeats,sample_area_cm2=a.sample_area)
    target,results=run('sample' if a.sample else 'import',s,threading.Event(),lambda k,v:print(v) if k=='log' else None,source=a.import_csv)
    print(target); return 0 if results and all(x[2] is not None for x in results) else 1
if __name__=='__main__': raise SystemExit(main())
