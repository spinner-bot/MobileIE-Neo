"""Bounded new output attempt using original CRC-checked SDSD member reader."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zlib

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
sys.path.insert(0,str(ROOT/'scripts'))
from fetch_sdsd_r67 import fetch_one
from causal_reference_io_r75 import append,digest,write
from project_assets import mounted_data


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def identity():
    f=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=int(f[19]),state=f[0])


def verify():
    scope=json.loads((BASE/'process/acquisition-source-freeze002.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in scope['source_sha256'].items())
    return scope


def main():
    mounted_data()
    plan_path=ROOT/'research/4.temporal-consistency/data/exploration-r67-sdsd/selection.json'
    plan=json.loads(plan_path.read_text())
    assert len(plan['members'])==128
    assert digest(ROOT/'research/4.temporal-consistency/docs/exploration-r67-sdsd-fixed-acquisition-protocol.md')==plan['protocol_sha256']
    out=BASE/'process/acquisition002';out.mkdir(exist_ok=False)
    assets=ROOT/'.cache/datasets/SDSD/pilot-r67/attempt002'
    assert assets.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    assets.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),
        selection_sha256=digest(plan_path),workers=4,maximum_range_bytes=1048576,
        old_partial_files_not_reused=True,image_decodes=0,CNN=0,GPU=False))
    began,complete=time.perf_counter(),False
    results=[];reused=0
    try:
        old=ROOT/'.cache/datasets/SDSD/pilot-r67/attempt001'
        old_receipts=[json.loads(p.read_text()) for p in sorted((old/'receipts').glob('*.json'))]
        pending=[]
        for row in plan['members']:
            receipt=next((r for r in old_receipts if r['member']==row['name']),None)
            if receipt is None:
                pending.append(row);continue
            path=ROOT/receipt['path']
            assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
            value=path.read_bytes()
            assert len(value)==row['size']==receipt['bytes'] and digest(path)==receipt['sha256']
            assert f'{zlib.crc32(value):08x}'==row['crc32']==receipt['crc32']
            result={**receipt,'reused_existing_asset':True,'transferred_bytes_this_attempt':0}
            results.append(result);reused+=1
            append(out/'members.jsonl',result)
        iterator=iter(pending)
        with ThreadPoolExecutor(max_workers=4) as pool:
            active={}
            def submit():
                row=next(iterator,None)
                if row is not None:
                    f=pool.submit(fetch_one,row,plan['archives'][row['domain']]['volumes'],assets)
                    active[f]=row
            for _ in range(4):submit()
            try:
                while active:
                    done,_=wait(active,return_when=FIRST_COMPLETED)
                    batch=[]
                    # Observe all currently completed failures before sending more requests.
                    for future in done:
                        del active[future]
                        batch.append(future.result())
                    for receipt in batch:
                        result={**receipt,'reused_existing_asset':False,'transferred_bytes_this_attempt':receipt['transferred_bytes']}
                        results.append(result);append(out/'members.jsonl',result)
                        print(json.dumps(dict(at=stamp(),complete_members=len(results),reused_members=reused,
                            newly_completed_members=len(results)-reused,scene=result['scene'],role=result['role'],ordinal=result['ordinal'])),flush=True)
                        submit()
            except BaseException:
                for future in active:future.cancel()
                raise
        assert len(results)==128 and sum(r['bytes'] for r in results)==plan['PNG_bytes']
        verify()
        write(out/'manifest.json',dict(at=stamp(),completed=True,selection_sha256=digest(plan_path),
            members=sorted(results,key=lambda r:(r['domain'],r['pair'],r['role'],r['ordinal'])),
            member_count=128,reused_members=reused,new_members=128-reused,PNG_bytes=plan['PNG_bytes'],
            pairing_table=plan['pairing_table'],images_decoded=0,enhancement_CNN=0,GPU=False,
            official_archive_SHA_not_available=True))
        complete=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        receipts=[json.loads(p.read_text()) for p in (assets/'receipts').glob('*.json')]
        write(out/'partial-manifest.json',dict(at=stamp(),completed=False,driver_collected_members=results,
            finished_new_worker_receipts=receipts,images_decoded=0,
            scope='Includes late completed worker receipts separately; no complete-acquisition claim'))
        raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=complete,
            seconds=time.perf_counter()-began,collected_members=len(results),reused_members=reused,
            images_decoded=0,enhancement_CNN=0,GPU=False))


if __name__=='__main__':main()
