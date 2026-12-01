"""Owned, independent source scope for fixed SDSD baseline migration."""
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import append,digest,write


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def read(path):return json.loads(Path(path).read_text())


def identity():
    f=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=int(f[19]),state=f[0])


def cache(name):
    p=ROOT/'.cache/experiments/topic8-sdsd-baseline'/name
    assert p.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    return p


def verify():
    scope=read(BASE/'process/baseline-source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in scope['source_sha256'].items())
    return scope
