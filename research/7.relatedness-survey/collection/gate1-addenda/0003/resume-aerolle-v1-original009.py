"""Resume one immutable public PDF; never execute acquired research code.

The earlier 24 MiB limited original remains immutable. A fresh copy is resumed
with an exact Range/If-Range guard and flushed to disk as chunks arrive.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[3]
OWN = BASE.joinpath('archive').resolve().parent
KEY = 'g1a3-r4-aerolle-arxiv-v1-pdf-full'
URL = 'https://arxiv.org/pdf/2608.00702v1'
EXPECTED = 44726929
PREFIX = 25165824
ETAG = '"sha256:aac6c3073be3bb49bb6803350456a098702672191475cbf9201c9520db15fab4"'
now = lambda: datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
receipt = BASE / 'collection/receipts' / (KEY + '.json')
prior_receipt = BASE / 'collection/receipts/g1a3-r4-aerolle-arxiv-v1-pdf.json'
old = json.loads(prior_receipt.read_text())
old_path = BASE / old['archive_path']
partial = OWN / 'archive' / (KEY + '.partial.pdf')
final = OWN / 'archive' / (KEY + '.pdf')
runtime = OWN / 'g1a0003' / (KEY + '-runtime.json')
assert not receipt.exists() and not partial.exists() and not final.exists()
assert old['status'] == 'size_limit_incomplete' and not old['complete']
assert old['final_url'] == URL and old['declared_bytes'] == EXPECTED
assert old['headers']['etag'] == ETAG
assert old_path.stat().st_size == PREFIX and digest(old_path) == old['sha256']
shutil.copyfile(old_path, partial)
record = dict(label=KEY, url=URL, category='primary_paper_original',
              requested_at=now(), author='Codex  (sqs_A100)',
              request_method='GET', request_url=URL,
              resumed_from_receipt=str(prior_receipt.relative_to(BASE)),
              prefix_bytes=PREFIX, prefix_sha256=old['sha256'],
              expected_total_bytes=EXPECTED, range_if_etag=ETAG,
              complete=False, status='in_progress')
runtime.parent.mkdir(exist_ok=True)
runtime.write_text(json.dumps(dict(pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
                                  url=URL, partial_path=str(partial), started_at=record['requested_at']), indent=2)+'\n')

def interrupted(sig, frame):
    raise InterruptedError(f'owned collector received signal {sig}')

signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    req = urllib.request.Request(URL, headers={
        'User-Agent': 'MobileIE-Neo-relatedness-survey/1.0 (public research; langxibielangle@qq.com)',
        'Range': f'bytes={PREFIX}-', 'If-Range': ETAG})
    with urllib.request.urlopen(req, timeout=25) as response:
        selected = {k.lower(): v for k, v in response.headers.items()
                    if k.lower() in ('etag', 'content-length', 'content-type', 'content-range', 'last-modified')}
        record.update(http_status=response.status, final_url=response.url, headers=selected)
        assert response.status == 206, 'server must honor Range; refuse to append a whole response'
        assert selected.get('etag') == ETAG, 'opaque entity version changed'
        assert selected.get('content-range') == f'bytes {PREFIX}-{EXPECTED-1}/{EXPECTED}'
        assert int(selected['content-length']) == EXPECTED-PREFIX
        with partial.open('ab') as sink:
            while True:
                block = response.read(64*1024)
                if not block:
                    break
                sink.write(block)
                sink.flush()
                assert sink.tell() <= EXPECTED, 'response exceeds advertised entity'
            os.fsync(sink.fileno())
    assert partial.stat().st_size == EXPECTED, 'total body length mismatch'
    with partial.open('rb') as stream:
        assert stream.read(5) == b'%PDF-'
        stream.seek(-2048, 2)
        assert b'%%EOF' in stream.read(), 'missing PDF terminal marker'
    partial.rename(final)
    record.update(status='success', complete=True, declared_bytes=EXPECTED)
except BaseException as exc:
    record.update(status='interrupted_incomplete' if isinstance(exc, (InterruptedError, KeyboardInterrupt))
                  else 'resume_failed_incomplete', error=repr(exc))
finally:
    saved = final if final.exists() else partial
    record.update(bytes=saved.stat().st_size, sha256=digest(saved),
                  archive_path='archive/'+saved.name, finished_at=now())
    receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    runtime.write_text(json.dumps(dict(pid=os.getpid(), status=record['status'],
                                      finished_at=record['finished_at'], receipt=str(receipt)), indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('label','status','bytes','complete')}), flush=True)
