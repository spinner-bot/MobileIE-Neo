"""One request per author-linked first member; no images or quota retry."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
PLAN=ROOT/'research/4.temporal-consistency/data/exploration-r67-sdsd/selection.json'


def main():
    plan=json.loads(PLAN.read_text())
    out=BASE/'process/source-recheck001.json'
    assert not out.exists()
    assets=ROOT/'.cache/datasets/SDSD/readiness-20261202'
    assert assets.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    assets.mkdir(parents=True,exist_ok=False)
    def one(domain):
        row=next(r for r in plan['members'] if r['domain']==domain)
        volume=plan['archives'][domain]['volumes'][row['disk']]
        start=row['local_offset'];expected=f'bytes {start}-{start+29}/{volume["bytes"]}'
        result=dict(domain=domain,member=row['name'],disk=row['disk'],url=volume['url'],
                    requested_range=f'bytes={start}-{start+29}',header_currently_readable=False)
        try:
            request=Request(volume['url'],headers={'Range':result['requested_range'],'Accept-Encoding':'identity'})
            try:response=urlopen(request,timeout=30)
            except HTTPError as error:response=error
            with response:
                result.update(status=response.status,headers={k:response.headers.get(k) for k in ['Content-Type','Content-Length','Content-Range','ETag']})
                payload=response.read(31 if response.status==206 else 4096)
            raw=assets/(domain+'.response')
            raw.write_bytes(payload)
            result.update(bytes_read=len(payload),raw_path=str(raw.relative_to(ROOT)),sha256=hashlib.sha256(payload).hexdigest())
            if result['status']==206:
                result['header_currently_readable']=(result['headers']['Content-Range']==expected and result['headers']['Content-Length']=='30' and len(payload)==30 and payload[:4]==b'PK\x03\x04')
            elif 'html' in (result['headers']['Content-Type'] or ''):
                result['HTML_title']=re.findall(r'<title>(.*?)</title>',payload.decode('utf-8','replace'),re.S)
        except Exception as error:result['error']=repr(error)
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,['indoor','outdoor']))
    value=dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),author='Codex  (sqs_A100)',
        plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),requests_per_domain=1,
        results=results,image_payloads_fetched=0,images_decoded=0,new_CNN_or_training=False,GPU_used=False,
        full_acquisition_established=False,independent_final_opened=False)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(value,ensure_ascii=False))


if __name__=='__main__':main()
