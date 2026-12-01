"""Owned assets and fixed units for the matched TF1 pilot."""
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import append,digest,write


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(Path(p).read_text())


def identity(pid=None):
    pid=os.getpid() if pid is None else pid
    row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=int(row[19]),state=row[0])


def cache(name):
    p=ROOT/'.cache/experiments/topic8-transported-factor'/name
    assert p.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    return p


def verify(scope):
    r=read(BASE/f'process/{scope}-source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in r['source_sha256'].items())
    return r


def unit(seed):
    record=read(ROOT/'research/4.temporal-consistency/process/exploration-r43/scale-calibration.json')
    assert record['completed_normally']
    return float(next(r for r in record['seeds'] if r['seed']==seed)['statistics']['head']['RMS'])
