#!/usr/bin/env python3
"""Run several gen_data.py processes at once, one output file each.

A single self-play process leaves most of the cores idle: measured here, one
process reaches 217 positions/s while eight reach 862, so the machine is
saturated at eight and adding more only adds overhead. Each worker gets its own
output file, so the writes never interleave, its own seed, so the games differ,
and a --until cap, so relaunching the same command resumes every file where it
stopped instead of starting over.

Worker output goes to <file>.log; this launcher prints one aggregate line every
30 seconds.

Usage:
  python gen_parallel.py --out data/sf_par --positions 20000000 --workers 8

  then train on all of them at once:
  python train.py --data data/sf_par_0.bin data/sf_par_1.bin ... --out data/thorns_v8.nnue
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BYTES_PER_POSITION = 59        # measured on data/sf_5m.bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/sf_par',
                    help='common prefix of the output files: <prefix>_0.bin, ...')
    ap.add_argument('--positions', type=int, default=20000000,
                    help='positions across all workers')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--engine', default=None, help='passed on to gen_data.py')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    per = args.positions // args.workers
    files = [f'{args.out}_{i}.bin' for i in range(args.workers)]

    procs = []
    for i, path in enumerate(files):
        cmd = [sys.executable, os.path.join(HERE, 'gen_data.py'),
               '--out', path, '--until', str(per), '--depth', str(args.depth),
               '--seed', str(args.seed + i)]
        if args.engine:
            cmd += ['--engine', args.engine]
        log = open(path + '.log', 'w')
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, path))

    print(f'{args.workers} workers, {per:,} positions each ({per * args.workers:,} total)',
          flush=True)
    t0 = time.time()
    try:
        while True:
            alive = [p for p, _, _ in procs if p.poll() is None]
            if not alive:
                break
            time.sleep(5 if time.time() - t0 < 60 else 30)
            size = sum(os.path.getsize(path) for path in files if os.path.exists(path))
            print(f'  {(time.time() - t0) / 60:6.1f} min, {size / 1e6:8.1f} MB '
                  f'(~{size / BYTES_PER_POSITION / 1e6:.1f}M positions), '
                  f'{args.workers - len(alive)}/{args.workers} workers done', flush=True)
    except KeyboardInterrupt:
        for p, _, _ in procs:
            p.terminate()
        raise SystemExit('interrupted; the files are safe, relaunch to resume')

    for p, log, path in procs:
        log.close()
        if p.returncode != 0:
            print(f'  {path} exited with status {p.returncode}, see {path}.log', flush=True)

    size = sum(os.path.getsize(path) for path in files)
    print(f'done in {(time.time() - t0) / 60:.1f} min, {size / 1e6:.1f} MB')
    print('train with:\n  python train.py --data ' + ' '.join(files))


if __name__ == '__main__':
    main()
