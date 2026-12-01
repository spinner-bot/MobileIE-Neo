"""Sequential CPU pilot and complete evaluation, with actual child identities."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import subprocess
import time
import traceback

from study_io import BASE,ROOT,append,identity,stamp,verify,write


def main():
    out=BASE/'process/chain001';out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();normal=False
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        GPU=False,wall_clock_cutoff=False,automatic_scientific_retry=False,stages=['train.py','evaluate.py']))
    try:
        for stage in ('train.py','evaluate.py'):
            command=[str(ROOT/'scripts/project-python'),str(BASE/stage)]
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                current=identity(child.pid)
                append(out/'events.jsonl',dict(at=stamp(),event='launched',stage=stage,process=current,command=command))
                code=child.wait()
                append(out/'events.jsonl',dict(at=stamp(),event='exited',stage=stage,process=current,returncode=code))
            if code:raise RuntimeError(f'{stage} exited with {code}; no automatic retry')
        verify('training');normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-started,GPU=False))


if __name__=='__main__':main()
