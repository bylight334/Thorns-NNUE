#!/usr/bin/env python3
"""Convert the Lichess evaluation database into train.py's binary format.

Source: https://database.lichess.org/lichess_db_eval.jsonl.zst (CC0, updated
monthly, 418M positions, 22.5 GB compressed). One JSON object per line:

  {"fen": "...", "evals": [{"pvs": [{"line": "...", "cp": 21}, ...],
                            "knodes": 1874, "depth": 24}, ...]}

A position normally carries several engine runs; the deepest one is taken, and
its first principal variation gives the score. `cp` is **White-POV** in that
database, while train.py wants side-to-move scores, so the sign is flipped for
Black to move -- the same convention gen_data.py writes from Stockfish.

Filters, to keep the labels stronger than what a depth-8 self-play run produces
and to drop positions the network can never fit:

  * deepest run at least --min-depth (20) plies deep,
  * a mate score or no score at all: dropped,
  * |cp| above --max-cp (1200): dropped.

Output layout is the one train.py reads: <count> then per position
<len><fen bytes><score int32>. The count is patched at the end, and a run that
was interrupted is repaired on the way back in, so `--append` resumes instead of
starting over: the conversion is deterministic, so the first `kept` positions are
simply skipped in the stream.

Usage:
  python lichess_to_bin.py --input lichess_db_eval.jsonl.zst --out data/lichess_25m.bin
  python train.py --data data/lichess_25m.bin --epochs 10 --out data/thorns_v8.nnue
"""

import argparse
import contextlib
import io
import json
import os
import struct
import time

from gen_data import repair

try:
    import zstandard
except ImportError:                       # only needed for .zst input
    zstandard = None


def open_lines(path, stack):
    """Yield the lines of a .jsonl or .jsonl.zst file, decompressing on the fly."""
    raw = stack.enter_context(open(path, 'rb'))
    if path.endswith('.zst'):
        if zstandard is None:
            raise SystemExit('reading .zst needs the zstandard module: '
                             'pip install zstandard')
        stream = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(
            raw, read_size=1 << 20))
        return io.TextIOWrapper(stream, encoding='utf-8')
    return io.TextIOWrapper(raw, encoding='utf-8')


def best_score(evals):
    """(depth, cp or None) of the deepest engine run in a line."""
    depth, cp = 0, None
    for e in evals:
        if e.get('depth', 0) > depth:
            pvs = e.get('pvs') or []
            depth = e.get('depth', 0)
            cp = pvs[0].get('cp') if pvs else None
    return depth, cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='lichess_db_eval.jsonl.zst')
    ap.add_argument('--out', default='data/lichess_25m.bin')
    ap.add_argument('--limit', type=int, default=25_000_000,
                    help='stop once the file holds this many positions (0: no limit)')
    ap.add_argument('--min-depth', type=int, default=20)
    ap.add_argument('--max-cp', type=int, default=1200)
    ap.add_argument('--stride', type=int, default=1,
                    help='keep one filtered position out of every N, to spread a '
                         'small sample over the whole file instead of taking a prefix')
    ap.add_argument('--append', action='store_true',
                    help='continue the existing output file instead of overwriting it')
    args = ap.parse_args()

    kept = 0
    if args.append and os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        kept = repair(args.out)
        print(f'  continuing {args.out}: {kept:,} positions already there', flush=True)

    finished = 0
    if args.limit and kept >= args.limit:
        print(f'{args.out} already holds {kept:,} positions, nothing to do')
        return

    read = accepted = candidates = written = malformed = 0
    shallow = wide = mate = 0
    t0 = time.time()

    with contextlib.ExitStack() as stack:
        lines = open_lines(args.input, stack)
        out = stack.enter_context(open(args.out, 'r+b' if kept else 'wb'))
        if kept:
            out.seek(0, os.SEEK_END)
        else:
            out.write(struct.pack('<I', 0))      # patched with the real count below

        # An interrupted download leaves a truncated .zst, which ends mid-stream or
        # mid-character: stop cleanly at the tear instead of unwinding with a
        # traceback -- the --append path repairs the file on the way back in.
        truncated = (UnicodeDecodeError, OSError) + ((zstandard.ZstdError,) if zstandard else ())
        source = iter(lines)
        while True:
            try:
                line = next(source)
            except StopIteration:
                break
            except truncated as exc:
                print(f'  input ended early ({type(exc).__name__}: {exc})', flush=True)
                break
            read += 1
            if read % 2_000_000 == 0:
                rate = (kept + written) / max(1e-9, time.time() - t0)
                print(f'  {read / 1e6:.1f}M lines, {kept + written:,} positions kept, '
                      f'{rate:.0f} pos/s, {(time.time() - t0) / 60:.0f} min', flush=True)
            try:
                obj = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            fen = obj.get('fen')
            parts = fen.split(' ') if fen else ()
            if len(parts) < 2 or parts[1] not in ('w', 'b'):
                malformed += 1
                continue

            depth, cp = best_score(obj.get('evals') or ())
            if cp is None:
                mate += 1
                continue
            if depth < args.min_depth:
                shallow += 1
                continue
            if abs(cp) > args.max_cp:
                wide += 1
                continue

            accepted += 1
            if accepted % args.stride:
                continue
            candidates += 1
            if candidates <= kept:          # already in the file from an earlier run
                continue
            if args.limit and kept + written >= args.limit:
                finished = 1
                break

            data = fen.encode()
            out.write(struct.pack('<I', len(data)))
            out.write(data)
            out.write(struct.pack('<i', cp if parts[1] == 'w' else -cp))
            written += 1

        out.seek(0)
        out.write(struct.pack('<I', kept + written))

    total = kept + written
    print(f'{"reached --limit" if finished else "end of input"}: '
          f'{total:,} positions in {args.out} '
          f'({os.path.getsize(args.out) / 1e6:.0f} MB), '
          f'{written:,} written this run')
    print(f'  read {read:,} lines in {(time.time() - t0) / 60:.1f} min; '
          f'dropped {mate:,} without a cp score, {shallow:,} shallower than '
          f'{args.min_depth}, {wide:,} beyond {args.max_cp} cp, {malformed:,} malformed')
    if accepted:
        print(f'  kept {accepted / read * 100:.0f}% of the lines read, '
              f'one in {args.stride} of those')


if __name__ == '__main__':
    main()
