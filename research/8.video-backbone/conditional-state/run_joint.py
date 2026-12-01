"""Only all-four-pass permits the fixed joint training and complete task evaluation."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import subprocess
import time
import traceback
from cf_io import BASE,ROOT,append,identity,read,stamp,verify,write


def main():
    assert read(BASE/'results/precheck001/runtime.json')['completed_normally']
    assert read(BASE/'results/precheck001/gates.json')['all_four_passed']
    out=BASE/'process/joint-chain001';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('joint'),
        stages=['joint.py','evaluate.py'],GPU=False,automatic_scientific_retry=False,wall_clock_cutoff=False))
    try:
        for stage in ('joint.py','evaluate.py'):
            command=[str(ROOT/'scripts/project-python'),str(BASE/stage)]
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                record=identity(child.pid)
                append(out/'events.jsonl',dict(at=stamp(),event='launched',stage=stage,process=record,command=command))
                code=child.wait()
                append(out/'events.jsonl',dict(at=stamp(),event='exited',stage=stage,process=record,returncode=code))
            if code:raise RuntimeError(f'{stage} exit {code}; no automatic retry')
        verify('joint');normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False))


if __name__=='__main__':main()
