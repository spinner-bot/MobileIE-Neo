"""Owned runtime and fixed protocol identities for NT1."""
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


def identity(pid=None):
    pid=os.getpid() if pid is None else pid
    row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=int(row[19]),state=row[0])


def cache(name):
    path=ROOT/'.cache/experiments/topic8-native-temporal-stem'/name
    assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    return path


def verify(name='qualification'):
    frozen=read(BASE/f'process/{name}-source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in frozen['source_sha256'].items())
    return frozen
