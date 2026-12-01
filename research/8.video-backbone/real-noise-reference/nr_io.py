"""Owned NR1 source and weight metadata; no Torch imported here."""
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
VENDOR=ROOT/'third_party/pocketdvdnet'
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import append,digest,write


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def read(path):return json.loads(Path(path).read_text())


def identity(pid=None):
    pid=os.getpid() if pid is None else pid
    p=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=int(p[19]),state=p[0])


def owned_cache(name):
    path=ROOT/'.cache/experiments/topic8-real-noise-reference'/name
    assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    return path


def verify_vendor():
    source=read(VENDOR/'SOURCE.json')
    assert all(digest(VENDOR/name)==row['sha256'] for name,row in source['files'].items())
    return source


def verify_preflight():
    verify_vendor()
    frozen=read(BASE/'process/preflight-source-freeze001.json')
    assert all(digest(ROOT/name)==h for name,h in frozen['source_sha256'].items())
    return frozen
