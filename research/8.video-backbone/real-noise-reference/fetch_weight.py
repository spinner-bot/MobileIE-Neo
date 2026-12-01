"""One bounded public fixed-commit request for the paper student, no execution."""
import hashlib
import time
import traceback
from urllib.request import urlopen
from nr_io import BASE,ROOT,identity,stamp,verify_vendor,write

COMMIT='46b6e9dfe17529dc8829011e756013a32ed34161'
BLOB='f99839700ad8dd498f25f3c0530310e1ba20aff3'
SIZE=7839247
URL=f'https://raw.githubusercontent.com/crispianm/PocketDVDNet/{COMMIT}/checkpoints/pocketdvdnet.pt'


def main():
    out=BASE/'process/weight001';out.mkdir(exist_ok=False)
    target=ROOT/'.cache/checkpoints/pocketdvdnet/paper-v1.0'/COMMIT/'pocketdvdnet.pt'
    assert target.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists()
    part=target.with_suffix('.pt.part')
    write(out/'config.json',dict(at=stamp(),source=verify_vendor(),URL=URL,expected_bytes=SIZE,
                                expected_git_blob=BLOB,network_requests=1,maximum_bytes=8*1024**2))
    began,normal=time.perf_counter(),False
    try:
        sha=hashlib.sha256();blob=hashlib.sha1(b'blob '+str(SIZE).encode()+b'\0');total=0
        with urlopen(URL,timeout=45) as response,part.open('xb') as stream:
            assert response.status==200
            headers={k:response.headers.get(k) for k in ['Content-Type','Content-Length','ETag']}
            while True:
                value=response.read(1024*1024)
                if not value:break
                total+=len(value);assert total<=8*1024**2
                stream.write(value);sha.update(value);blob.update(value)
        assert total==SIZE and blob.hexdigest()==BLOB
        part.rename(target)
        write(out/'weight.json',dict(at=stamp(),path=str(target.relative_to(ROOT)),bytes=total,
            sha256=sha.hexdigest(),git_blob=blob.hexdigest(),commit=COMMIT,URL=URL,headers=headers,
            checkpoint_version='paper-v1.0',upstream_checkpoint_executed=False))
        normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,network_requests=1,new_CNN_or_training=False,GPU=False))


if __name__=='__main__':main()
