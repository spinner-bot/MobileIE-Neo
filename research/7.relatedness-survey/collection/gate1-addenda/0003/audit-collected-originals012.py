"""Audit acquisition receipts, actual saved bytes, and inherited immutable state.

No research code, model, or experiment is executed. Failed acquisition bodies
are checked as retained evidence, never promoted to complete originals.
"""
import argparse
import collections
import datetime
import hashlib
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

BASE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(BASE/'scripts'))
from catalog_state import load_catalog, verify_closed_resource, verify_required_review, sha

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='source-integrity-review012.json')
    args=parser.parse_args()
    assert Path(args.output).name==args.output and args.output.endswith('.json')
    target=Path(__file__).with_name(args.output)
    assert not target.exists(), 'Preserve audit snapshots'
    own=(BASE/'archive').resolve()
    rows=[]; errors=[]; statuses=collections.Counter(); checked={}
    for path in sorted((BASE/'collection/receipts').glob('g1a3*.json')):
        r=json.loads(path.read_text());statuses[r.get('status','missing')]+=1
        row=dict(receipt=str(path.relative_to(BASE)),status=r.get('status'),
                 complete=r.get('complete'),archive_path=r.get('archive_path'))
        if r.get('archive_path'):
            raw=BASE/r['archive_path']
            assert raw.resolve().is_relative_to(own),str(raw)
            row.update(exists=raw.is_file(),expected_bytes=r.get('bytes'))
            if raw.is_file():
                actual_hash=sha(raw)
                checked[str(raw.resolve())]=(raw.stat().st_size,actual_hash)
                row.update(actual_bytes=raw.stat().st_size,sha256=actual_hash,
                           hash_matches=actual_hash==r.get('sha256'),
                           length_matches=raw.stat().st_size==r.get('bytes'))
                if not row['hash_matches'] or not row['length_matches']:
                    errors.append(row['receipt'])
                if r.get('versioned_response'):
                    versioned=BASE/r['versioned_response']
                    row['versioned_copy_matches']=versioned.is_file() and sha(versioned)==actual_hash
                    if not row['versioned_copy_matches']: errors.append(row['receipt']+' versioned copy')
            else: errors.append(row['receipt']+' missing archive')
        elif r.get('bytes',0):
            errors.append(row['receipt']+' nonzero bytes without archive')
        if r.get('complete') and r.get('status')!='success':
            errors.append(row['receipt']+' invalid success/complete pairing')
        rows.append(row)
    # Git ls-tree inventories and locally derived source acquisitions are not
    # necessarily capture_sources receipts. Verify their explicit manifests too.
    auxiliary=[];aux_seen=set()
    def inspect(value,manifest):
        if isinstance(value,dict):
            path=value.get('archive_path');expected_hash=value.get('sha256');length=value.get('bytes')
            if isinstance(path,str) and path.startswith('archive/') and isinstance(expected_hash,str) and isinstance(length,int):
                token=(path,expected_hash,length)
                if token not in aux_seen:
                    aux_seen.add(token);raw=BASE/path;resolved=str(raw.resolve())
                    assert raw.resolve().is_relative_to(own),str(raw)
                    if resolved not in checked:
                        assert raw.is_file(),str(raw)
                        checked[resolved]=(raw.stat().st_size,sha(raw))
                    actual_size,actual_hash=checked[resolved]
                    ok=actual_size==length and actual_hash==expected_hash
                    auxiliary.append(dict(manifest=manifest,archive_path=path,bytes=actual_size,
                                          sha256=actual_hash,manifest_matches=ok))
                    if not ok:errors.append(manifest+' '+path)
            for child in value.values():inspect(child,manifest)
        elif isinstance(value,list):
            for child in value:inspect(child,manifest)
    for manifest in sorted(Path(__file__).parent.glob('*.json')):
        if not manifest.name.startswith('source-integrity-review'):
            inspect(json.loads(manifest.read_text()),str(manifest.relative_to(BASE)))
    active,index,order=load_catalog(require_advancement=False)
    assert active['version']==3 and len(index)==125
    events=[json.loads(s) for s in (BASE/'catalog/analysis-log.jsonl').read_text().splitlines() if s]
    begun=[r['resource_id'] for r in events if r['event']=='begin']
    closed=[r['resource_id'] for r in events if r['event']=='close']
    assert len(begun)==32 and len(closed)==31 and begun==order[:32]
    assert begun[-1]=='MIE-0029' and closed==begun[:-1]
    for rid in closed: verify_closed_resource(rid,events)
    a1=json.loads((BASE/'collection/gate1-addenda/0001/status.json').read_text())
    for requirement in a1.get('required_reviews',[]):verify_required_review(requirement)
    gate_sha=sha(BASE/'gates/gate1-v1.md')
    assert gate_sha=='f057b90010c0a1ca471e917f9c65cb78701d518758e9fbd51fa3b40013f476f7'
    out=dict(audited_at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             receipt_pattern='collection/receipts/g1a3*.json',receipt_count=len(rows),
             statuses=dict(statuses),saved_body_bytes=sum(r.get('actual_bytes',0) for r in rows),
             all_saved_bodies_hash_and_length_verified=not errors,errors=errors,
             inherited_state=dict(active_version=3,identities=125,closed=31,
                                  current='MIE-0029',all_closed_hashes_verified=True,
                                  all_required_appended_reviews_verified=True,
                                  gate1_standard_sha256=gate_sha),
             explicit_auxiliary_manifests_verified=auxiliary,
             unique_saved_paths_checked=len(checked),unique_saved_path_bytes=sum(x[0] for x in checked.values()),
             rows=rows,limits=['Counts include historical failed/incomplete responses and resumed copies; do not sum as unique original content.',
                              'This audit checks acquisition integrity and inherited state, not scientific correctness or all-internet completeness.',
                              'In-flight requests without terminal receipts must be resolved separately before Gate1 pass.'])
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['receipt_count','statuses','saved_body_bytes','errors']}))
    assert not errors

if __name__=='__main__':main()
