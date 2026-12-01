"""Sequential fixed pretraining/check; never launches joint training implicitly."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import subprocess
import time
import traceback
from cf_io import BASE,ROOT,append,identity,read,stamp,verify,write


def main():
    out=BASE/'process/pre-chain001';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('pretrain'),
        stages=['pretrain.py','precheck.py'],GPU=False,automatic_scientific_retry=False,wall_clock_cutoff=False))
    try:
        for stage in ('pretrain.py','precheck.py'):
            command=[str(ROOT/'scripts/project-python'),str(BASE/stage)]
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                record=identity(child.pid)
                append(out/'events.jsonl',dict(at=stamp(),event='launched',stage=stage,process=record,command=command))
                code=child.wait()
                append(out/'events.jsonl',dict(at=stamp(),event='exited',stage=stage,process=record,returncode=code))
            if code:raise RuntimeError(f'{stage} exit {code}; no automatic retry')
        verify('pretrain');normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False))


if __name__=='__main__':main()
