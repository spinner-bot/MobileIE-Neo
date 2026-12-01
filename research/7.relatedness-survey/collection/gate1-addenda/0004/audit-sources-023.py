"""Read-only audit of retained sources and pre-addendum frozen work."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import hashlib
import json
import sys
import zipfile

B = Path(__file__).resolve().parents[3]
D = Path(__file__).resolve().parent
sys.path.insert(0, str(B/'scripts'))
from catalog_state import load_catalog, verify_freeze, verify_closed_resource, verify_required_review

read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
at = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
active, index, order = load_catalog(require_advancement=False)
assert active['version'] == 4 and len(index) == 132
verify_freeze(D/'scope-freeze001.json')
events = [json.loads(s) for s in (B/'catalog/analysis-log.jsonl').read_text().splitlines() if s]
closed = [x['resource_id'] for x in events if x['event']=='close']
begun = [x['resource_id'] for x in events if x['event']=='begin']
assert len(closed)==31 and len(begun)==32 and begun[-1]=='MIE-0029'
for rid in closed:
    verify_closed_resource(rid,events)
for p in (B/'collection/gate1-addenda').glob('*/status.json'):
    for req in read(p).get('required_reviews',[]):
        verify_required_review(req)

receipts = sorted((B/'collection/receipts').glob('g1a4*.json'))
critical = ['mie0029-official-workshop-2026-availability001',
            'mie0029-current-arxiv-history002','mie0029-codabench-competition-availability003',
            'mie0029-codabench-public-competition-api004','mie0029-official-factsheet-template005']
receipts += [B/'collection/receipts'/f'{n}.json' for n in critical]
rows=[]
for p in receipts:
    r=read(p)
    row={'receipt':str(p.relative_to(B)),'status':r['status'],'complete':r.get('complete')}
    for key in ['archive_path','raw_path']:
        if not r.get(key):
            continue
        raw=B/r[key]
        assert raw.is_file(),raw
        assert raw.stat().st_size==r['bytes'],raw
        assert sha(raw)==r['sha256'],raw
        row[key]=r[key]
    if r['status']=='success':
        assert r.get('complete') is True
        if r.get('declared_bytes') is not None:
            assert r['bytes']==r['declared_bytes']
    row.update(bytes=r.get('bytes',0),sha256=r.get('sha256'))
    rows.append(row)

# Recheck all nine pinned scoring-code blobs, without importing any code.
sm=read(D/'source-integrity003.json')
sr=read(B/sm['receipt'])
zp=B/sr['archive_path']
with zipfile.ZipFile(zp) as z:
    assert z.testzip() is None
    members={n.split('/',1)[1]:n for n in z.namelist() if not n.endswith('/')}
    assert set(members)=={r['path'] for r in sm['rows']}
    for r in sm['rows']:
        data=z.read(members[r['path']])
        assert len(data)==r['bytes']
        assert hashlib.sha256(data).hexdigest()==r['sha256']
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['git_blob_sha1']

def labels(value):
    if isinstance(value,dict):
        if isinstance(value.get('label'),str) and value.get('url'):
            yield value['label']
        for child in value.values():
            yield from labels(child)
    elif isinstance(value,list):
        for child in value:
            yield from labels(child)

jobs={}
for p in sorted(D.glob('*jobs*.json')):
    for label in labels(read(p)):
        jobs.setdefault(label,[]).append(str(p.relative_to(B)))
jobrows=[]
for label,origins in jobs.items():
    p=B/'collection/receipts'/f'{label}.json'
    assert p.is_file(),label
    r=read(p)
    assert r['status'] in ('success','http_error','error','size_limit_incomplete','resume_failed_incomplete'),r
    jobrows.append({'label':label,'registered_in':origins,'status':r['status'],'receipt':str(p.relative_to(B))})
assert {x for x in jobs if x.startswith('g1a4')}=={p.stem for p in receipts if p.stem.startswith('g1a4')}
assert set(jobs).issubset({p.stem for p in receipts})
jobsnapshot={'audited_at':at,'registered_labels':len(jobs),'all_registered_have_terminal_receipts':True,
             'unregistered_receipts':[],'missing_terminal_receipts':[],'inflight_acquisitions':[],
             'pending':[],'rows':jobrows}
audit={'audited_at':at,'receipt_pattern':'g1a4*.json plus five official MIE-0029 trigger sources',
       'receipt_count':len(rows),'addendum_receipt_count':sum(x.startswith('g1a4') for x in jobs),'statuses':dict(Counter(x['status'] for x in rows)),
       'saved_body_bytes':sum(x['bytes'] for x in rows),'all_retained_body_lengths_and_sha256_verified':True,
       'scoring_zip_crc_and_all_9_git_blobs_reverified':True,'errors':[],
       'inherited_state':{'active_version':4,'identities':132,'closed':31,'begun':32,'current':'MIE-0029',
                          'all_closed_and_required_reviews_verified':True,'all_existing_freezes_verified':True},
       'scope_and_gate_freeze_verified':True,'rows':rows,
       'limits':['HTTP200 competition frontend shell is availability only; public API is separate content evidence.',
                 'Patent direct English/Chinese GET503 error bodies are preserved, not successful text acquisition; search-reader records provide the available content.',
                 'GitHub capability/unsupported-route errors remain in original tool records; successful fallback evidence is not substituted into those records.',
                 'Original patent PDF/figures/government registry and legal status unverified; EN Pending and native Withdrawn conflict retained.',
                 'Repository creation/commit dates do not independently establish first public visibility or historical official-page link timing.',
                 'No research code/model/GPU, scoring executable, Docker image, dataset download, Gate3 or numerical replication executed.']}
for name,obj in [('job-reconciliation023.json',jobsnapshot),('source-integrity-review023.json',audit)]:
    p=D/name
    assert not p.exists(),p
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:audit[k] for k in ['receipt_count','addendum_receipt_count','statuses','saved_body_bytes','errors']}))
