"""Append Gate1-A0003 identities only AFTER its review/freeze and value scoring.

Preparing this local builder does not allocate IDs or analyze new resources.
It preserves the 32 begun identities and all 31 historical closure hashes.
The active pointer and addendum hold are released separately after validation.
"""
import copy
import datetime
import json
from zoneinfo import ZoneInfo
from catalog_state import B, read, sha, verify_freeze, verify_closed_resource, verify_required_review


def save(path, data):
    assert not path.exists(), 'Preserve existing artifact: '+str(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def rank(row):
    p=row['preliminary']
    return (-p['score'],p['family'],p['role_order'],row['temporary_key'])


def main():
    a=B/'collection/gate1-addenda/0003'
    review=read(a/'gate1-review001.json')
    assert review['gate1_passed'] and review['total_candidate_count']==132
    verify_freeze(a/'freeze-v1.json')
    # General advancement loading correctly rejects a125-row active catalog
    # after the132-row addendum freeze. Migration must validate the old pointer
    # directly before constructing the new catalog, rather than bypassing that
    # normal user-facing guard or temporarily weakening its required count.
    active=read(B/'catalog/active.json')
    assert sha(B/active['freeze'])==active['freeze_sha256']
    verify_freeze(B/active['freeze'])
    assert sha(B/active['index'])==active['index_sha256']
    assert sha(B/active['order'])==active['order_sha256']
    old=read(B/active['index']);old_order=read(B/active['order'])['order']
    verify_freeze(B/'gates/freeze-v1.json')
    verify_freeze(B/'collection/gate1-freeze001.json')
    for status_path in sorted((B/'collection/gate1-addenda').glob('*/status.json')):
        if (status_path.parent/'freeze-v1.json').exists():verify_freeze(status_path.parent/'freeze-v1.json')
        for requirement in read(status_path).get('required_reviews',[]):verify_required_review(requirement)
    assert active['version']==3 and len(old)==125
    events=[json.loads(s) for s in (B/'catalog/analysis-log.jsonl').read_text().splitlines() if s]
    prefix=[r['resource_id'] for r in events if r['event']=='begin']
    closed=[r['resource_id'] for r in events if r['event']=='close']
    assert len(prefix)==32 and len(closed)==31 and prefix==old_order[:32]
    assert prefix[-1]=='MIE-0029' and closed==prefix[:-1] and events[-1]['event']=='begin'
    for rid in closed: verify_closed_resource(rid,events)
    candidates=read(a/'new-candidates-v2.json')['rows']
    scoring=read(B/'catalog/scoring-v4.json')
    assert scoring['gate1_source']=='collection/gate1-addenda/0003/gate1-review001.json'
    assert scoring['gate1_sha256']==sha(a/'gate1-review001.json')
    scores={r['temporary_key']:r for r in scoring['new_resource_scores']}
    assert len(candidates)==len(scores)==7
    assert {r['temporary_key'] for r in candidates}==set(scores)
    new=[]
    for candidate in candidates:
        row=copy.deepcopy(candidate);p=copy.deepcopy(scores[row['temporary_key']])
        p.pop('temporary_key')
        assert p['score']==10*(p['R']+p['N']+p['U'])
        assert 0<=p['R']<=4 and all(0<=p[k]<=3 for k in ['N','U','E'])
        assert p['tier'] in ['A','B','C']
        row['preliminary']=p;new.append(row)
    now=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    new.sort(key=rank)
    for number,row in enumerate(new,126):
        row.update(resource_id=f'MIE-{number:04d}',analysis_status='pending',
                   status_is_initial_snapshot=True,indexed_at=now)
    rows=copy.deepcopy(old)+new
    order=prefix+[r['resource_id'] for r in sorted([r for r in rows if r['resource_id'] not in prefix],key=rank)]
    assert len(order)==len(set(order))==132
    assert order[:32]==prefix
    for row in rows:row['analysis_order']=order.index(row['resource_id'])+1
    for before,after in zip(old,rows):
        assert {k:v for k,v in before.items() if k!='analysis_order'}=={
            k:v for k,v in after.items() if k!='analysis_order'}
    save(B/'catalog/index-v4.json',rows)
    save(B/'catalog/order-v4.json',dict(created_at=now,version=4,
        policy='docs/0004-初级排序与静态索引规则-26112012.md',
        extension_decision='docs/0010-三次增补索引与队列决策-261202.md',
        gate1='collection/gate1-addenda/0003/gate1-review001.json',
        preserved_started_prefix=prefix,order=order,not_a_reading_or_approval_claim=True))
    save(B/'catalog/id-additions-v4.json',dict(created_at=now,old_ids_unchanged=True,
        rows=[dict(resource_id=r['resource_id'],temporary_key=r['temporary_key'],title=r['title'],
                   score=r['preliminary']['score'],analysis_order=r['analysis_order']) for r in new]))
    canonical={
        'addendum3-paper-litedenoisenet':'https://arxiv.org/abs/2605.03680',
        'addendum3-code-litedenoisenet':'https://github.com/ABrain-One/nn-dataset',
        'addendum3-code-awb-framework':'https://github.com/ChunxiaoLe/AWB-Framework',
        'addendum3-code-llie-bench-app':'https://github.com/zebka/llie-bench-app',
        'addendum3-code-imagelab-mobileie':'https://github.com/zeroswo/imagelab',
        'addendum3-code-watertool':'https://github.com/jonwenjen/WaterTool',
        'addendum3-other-layla-mobileie-uieb':'https://github.com/LaylaAlHomoud/LaylaAlHomoud',
    }
    for row in new:
        key=row['temporary_key'];resource=B/'resources'/row['resource_id']
        identity=copy.deepcopy(row)
        identity.update(canonical_url=canonical[key],created_at=now,family=row['preliminary']['family'],
                        catalog_version=4,source_snapshot_cutoff='2026-11-17',
                        identity_verification='Gate1 identity/scope only; scientific reading and Gate2 pending')
        if row.get('cutoff_commit'):identity['revision']=row['cutoff_commit']
        save(resource/'identity.json',identity)
        evidence=[s['source'] for s in row['sources']]
        paths={s for s in evidence if s.startswith('collection/receipts/')}
        if key=='addendum3-code-litedenoisenet':
            paths.update(r['receipt'] for r in read(a/'nn-dataset-acquisition-integrity001.json')['rows'])
        if key=='addendum3-code-llie-bench-app':
            paths.update(str(p.relative_to(B)) for p in (B/'collection/receipts').glob('g1a3-r2-zebka-*.json'))
            evidence.append('collection/gate1-addenda/0003/zebka-release-integrity002.json')
        receipts=[]
        for path in sorted(paths):
            r=read(B/path)
            if r.get('archive_path'):assert sha(B/r['archive_path'])==r['sha256']
            receipts.append(dict(path=str((B/path).relative_to(B/'collection')),status=r['status'],
                                 http=r.get('http_status'),complete=r.get('complete'),
                                 archive=r.get('archive_path'),sha256=r.get('sha256')))
        save(resource/'sources/manifest.json',dict(resource_id=row['resource_id'],created_at=now,
            snapshot_cutoff='2026-11-17',actual_collection_dates=['2026-11-21','2026-12-02'],
            receipts=receipts,discovery_evidence=row['sources'],collection_evidence=evidence,
            not_yet_analyzed=True,adequacy='See frozen Gate1 collection and explicit scope. No reading, device or reproduction claim.',
            path_conventions={'receipts[].path':'relative to workstation/collection',
                              'receipts[].archive':'relative to workstation',
                              'collection_evidence[]':'relative to workstation'}))
    protected=[B/x for x in ['catalog/index-v4.json','catalog/order-v4.json',
                            'catalog/id-additions-v4.json','catalog/scoring-v4.json',
                            'docs/0010-三次增补索引与队列决策-261202.md']]
    save(B/'catalog/freeze-v4.json',dict(created_at=now,version=4,
        files=[dict(path=str(p.relative_to(B)),sha256=sha(p)) for p in protected]))
    print('Appended7 identities; preserved32 begun and31 closed; active pointer unchanged.')


if __name__=='__main__':main()
