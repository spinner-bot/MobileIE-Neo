"""Sequential finite TF1 training and full evaluation; no automatic retries."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import subprocess
import time
import traceback
from tf_io import BASE,ROOT,append,cache,identity,stamp,verify,write


def main():
    out=BASE/'process/chain001';out.mkdir(parents=True,exist_ok=False)
    logs=cache('chain001');logs.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        stages=['train.py','evaluate.py'],GPU=False,automatic_scientific_retry=False,wall_clock_cutoff=False))
    try:
        for stage in ('train.py','evaluate.py'):
            command=[str(ROOT/'scripts/project-python'),str(BASE/stage)]
            path=logs/(stage+'.stdout.txt')
            with path.open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                record=identity(child.pid)
                append(out/'events.jsonl',dict(at=stamp(),event='launched',stage=stage,process=record,
                    command=command,stdout_path=str(path.relative_to(ROOT))))
                code=child.wait()
                append(out/'events.jsonl',dict(at=stamp(),event='exited',stage=stage,process=record,returncode=code))
            if code:raise RuntimeError(f'{stage} exit {code}; no scientific retry')
        verify('training');normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False))


if __name__=='__main__':main()
