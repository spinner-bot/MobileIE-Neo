"""C1 owned assets and compact execution scope; no CUDA or Torch import."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import append, digest, write


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def identity():
    fields = Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=os.getpid(), start_ticks=int(fields[19]), state=fields[0])


def cache(name):
    path = ROOT/'.cache/experiments/topic8-selective-refresh'/name
    assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    return path


def verify():
    scope = read(BASE/'process/source-freeze001.json')
    assert all(digest(ROOT/p) == h for p, h in scope['source_sha256'].items())
    return scope
