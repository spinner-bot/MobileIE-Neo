"""Full, durable GET after the Range response changed its ETag.

Do not splice independently labelled entities. Preserve prior partials, and
compare this complete response's prefix only after acquisition.
"""
import datetime, hashlib, json, os, signal, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[3]
OWN = (BASE/'archive').resolve().parent
KEY = 'g1a3-r4-aerolle-arxiv-v1-pdf-complete-get'
URL = 'https://arxiv.org/pdf/2608.00702v1'
EXPECTED = 44726929
now = lambda: datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
receipt = BASE/'collection/receipts'/(KEY+'.json')
partial = OWN/'archive'/(KEY+'.partial.pdf')
final = OWN/'archive'/(KEY+'.pdf')
runtime = OWN/'g1a0003'/(KEY+'-runtime.json')
assert not receipt.exists() and not partial.exists() and not final.exists()
partial.touch(exist_ok=False)
record = dict(label=KEY, url=URL, category='primary_paper_original', requested_at=now(),
              author='Codex  (sqs_A100)', request_method='GET', request_url=URL,
              complete=False, status='in_progress',
              reason='Fresh full response: range206 had a different opaque ETag, so no bytes were appended')
runtime.write_text(json.dumps(dict(pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
                                  url=URL, partial_path=str(partial), started_at=record['requested_at']),indent=2)+'\n')
def interrupted(sig, frame):
    raise InterruptedError(f'owned collector received signal {sig}')
signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    req=urllib.request.Request(URL, headers={'User-Agent':'MobileIE-Neo-relatedness-survey/1.0 (public research; langxibielangle@qq.com)'})
    with urllib.request.urlopen(req,timeout=25) as response:
        record.update(http_status=response.status, final_url=response.url,
                      headers={k.lower():v for k,v in response.headers.items()
                               if k.lower() in ('etag','content-length','content-type','last-modified')})
        assert response.status==200
        assert int(response.headers['Content-Length'])==EXPECTED
        with partial.open('wb') as sink:
            while True:
                block=response.read(64*1024)
                if not block: break
                sink.write(block); sink.flush()
                assert sink.tell()<=EXPECTED
            os.fsync(sink.fileno())
    assert partial.stat().st_size==EXPECTED
    with partial.open('rb') as stream:
        assert stream.read(5)==b'%PDF-'
        stream.seek(-2048,2); assert b'%%EOF' in stream.read()
    prior=json.loads((BASE/'collection/receipts/g1a3-r4-aerolle-arxiv-v1-pdf.json').read_text())
    with partial.open('rb') as stream:
        prefix_hash=hashlib.sha256(stream.read(prior['bytes'])).hexdigest()
    record.update(prior_prefix_bytes=prior['bytes'],prior_prefix_sha256=prefix_hash,
                  prior_prefix_matches=prefix_hash==prior['sha256'])
    partial.rename(final)
    record.update(status='success',complete=True,declared_bytes=EXPECTED)
except BaseException as exc:
    record.update(status='interrupted_incomplete' if isinstance(exc,(InterruptedError,KeyboardInterrupt))
                  else 'transport_or_validation_incomplete',error=repr(exc))
finally:
    saved=final if final.exists() else partial
    record.update(bytes=saved.stat().st_size,sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
                  archive_path='archive/'+saved.name,finished_at=now())
    receipt.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    runtime.write_text(json.dumps(dict(pid=os.getpid(),status=record['status'],finished_at=record['finished_at'],
                                      receipt=str(receipt)),indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('label','status','complete','bytes')}),flush=True)
