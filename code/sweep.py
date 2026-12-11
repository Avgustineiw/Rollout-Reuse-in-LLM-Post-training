"""Serial proposed-first training matrix; a single aggregate user-specified budget."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from prepare import ARMS, SEEDS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu-seconds',type=float,required=True);p.add_argument('--prefix',required=True)
    a=p.parse_args();started=time.monotonic()
    if a.gpu_seconds<=0:p.error('Positive whole-sweep budget required')
    tasks=[(seed,arm) for seed in SEEDS for arm in ARMS]
    for i,(seed,arm) in enumerate(tasks):
        remaining=a.gpu_seconds-(time.monotonic()-started)
        if remaining<600:
            raise SystemExit(f'Resource stop. Remaining runs: {tasks[i:]}')
        command=[sys.executable,str(Path(__file__).with_name('train.py')),'--arm',arm,
                 '--seed',str(seed),'--name',f'{a.prefix}-s{seed}-{arm}',
                 '--gpu-seconds',str(remaining)]
        subprocess.run(command,check=True)


if __name__=='__main__':main()
