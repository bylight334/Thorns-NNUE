#!/usr/bin/env python3
"""Train and export a Thorns HalfKA_hm network (format "THN4").

Fixes over the first pipeline, which produced unusable networks:

  * targets were the PGN evaluations, which are White-POV, while the features
    are built from the side to move: black-to-move positions trained with the
    wrong sign. Targets are now side-to-move relative.
  * the piece table used to build features in the engine was off by one for the
    black pieces; features here use the same table the engine now has.
  * the first layer was quantised so that the *sum* of a position's rows fit in
    a byte, which left the int8 weights using about a tenth of their range.
    Weights now use the full int8 range and the export stores a right shift
    (header reserved[0]) that the evaluator applies before clipping, which
    recovers that precision.

The features now depend on the perspective. A square is oriented first (ranks
flip for Black, files flip when that colour's king stands on the e-h half) and
pieces are numbered from the point of view of that colour, so both colours and
both halves of the board read the same single weight bank.

Targets are Stockfish centipawns taken as they are. `--wdl-lambda L` instead
mixes the result of the game into the label in win-probability space,
sigmoid(cp/scale), and comes back to centipawns, so the loss, the export and the
evaluator keep working on cp: a position labelled +500 that ended in a draw is
then told so. L is 0 by default, which leaves the targets exactly as they were;
the field trains with 0.1-0.3, and 0.5 measured worse. Positions from a file
with no game attached (Lichess evals) keep their raw label.

Usage:
  python train.py --data data/fishtest_data.bin --limit 200000 --epochs 2 \
      --out data/thorns_v5_smoke.nnue
  python train.py --data data/sf_par_0.bin data/sf_par_1.bin --epochs 8 \
      --out data/thorns_v8.nnue
  python train.py --data data/sf_wdl.bin --wdl-lambda 0.1 --out data/thorns_v18.nnue
"""

import argparse
import math
import mmap
import os
import re
import struct
import time

from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

PIECE_FEATURES = 640   # 10 pieces x 64 squares
# King buckets: 16 (rank x half file) or 32 (rank x file). 32 measured 0.5 cp
# worse on held-out Stockfish positions, so 16 is the default and matches the
# engine's Nnue::KingBuckets.
BUCKETS = 16
FT_IN = BUCKETS * PIECE_FEATURES
# Defaults match the engine (Nnue::L1Dims / L2Dims); --ft-out and --hidden pick
# another shape, and the export writes whichever one the run used.
FT_OUT = 256
HIDDEN = 32
MAX_ACTIVE = 32        # a position has at most 30 non-king pieces
PAD = FT_IN            # extra embedding row, always zero, used as padding

MAGIC_THN4 = 0x344E4854
# Position files start with the count. The ones written since the game result is
# stored start with this magic before it and carry one more byte per record: the
# outcome of that game from the side to move of the record, 1 won, 0 drew, -1
# lost, 2 unknown (Lichess evals have no game, and neither does a self-play game
# cut short by the ply limit). A count is far below the magic, so an older file
# cannot be mistaken for a newer one.
MAGIC_BIN = 0x324E4854
TYPES = {'p': 0, 'n': 1, 'b': 2, 'r': 3, 'q': 4}


def set_buckets(count):
    """Pick the king-bucket grid; the engine's Nnue::KingBuckets must match."""
    if count not in (16, 32):
        raise SystemExit('--king-buckets must be 16 or 32')
    global BUCKETS, FT_IN, PAD
    BUCKETS = count
    FT_IN = BUCKETS * PIECE_FEATURES
    PAD = FT_IN


# ── Data ────────────────────────────────────────────────────────────────────

def mirrored(ksq):
    return (ksq & 7) >= 4


def perspective_codes(pieces, king, king_is_white):
    """Feature codes of one perspective, plus its king bucket.

    A code is `piece id * 64 + oriented square`, where the pieces of the colour
    the features are read from are numbered 0-4 and the opponent's 5-9, and the
    square is flipped for Black and mirrored when the king is on the e-h half.
    """
    flip = 0 if king_is_white else 56
    mask = 7 if mirrored(king) else 0
    codes = []
    for pid_abs, sq in pieces:
        own = (pid_abs < 5) == king_is_white
        pid = (pid_abs % 5) + (0 if own else 5)
        codes.append(pid * 64 + (sq ^ flip ^ mask))
    ok = king ^ flip ^ mask
    # After the mirror the file is in 0-3, so a 32-bucket grid gives the king
    # square its own bucket and a 16-bucket grid folds two files together.
    per_rank = BUCKETS // 8                     # 2 halves or 4 quarters
    bucket = (ok // 8) * per_rank + (ok % 8) * per_rank // 4
    return codes, bucket


def features(fen):
    """Return (codes_us, codes_them, bucket_us, bucket_them) for one position."""
    parts = fen.split(' ')
    white_to_move = parts[1] == 'w'

    pieces = []
    white_king = black_king = -1
    rank = 7
    file = 0
    for ch in parts[0]:
        if ch == '/':
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            sq = rank * 8 + file
            low = ch.lower()
            if low == 'k':
                if ch == 'K':
                    white_king = sq
                else:
                    black_king = sq
            else:
                pieces.append((TYPES[low] + (0 if ch.isupper() else 5), sq))
            file += 1

    if white_king < 0 or black_king < 0:
        return None

    if white_to_move:
        us_king, them_king = white_king, black_king
    else:
        us_king, them_king = black_king, white_king

    us_codes, us_bucket = perspective_codes(pieces, us_king, white_to_move)
    them_codes, them_bucket = perspective_codes(pieces, them_king, not white_to_move)
    return us_codes, them_codes, us_bucket, them_bucket


def probe_format(path):
    """Header size and trailing bytes per record, from the file's magic."""
    with open(path, 'rb') as f:
        head = f.read(4)
    if len(head) == 4 and struct.unpack('<I', head)[0] == MAGIC_BIN:
        return 8, 1
    return 4, 0


def scan_count(path):
    """Number of positions a binarised file claims to hold, from its header."""
    offset, _ = probe_format(path)
    with open(path, 'rb') as f:
        f.seek(offset - 4)
        head = f.read(4)
    return struct.unpack('<I', head)[0] if len(head) == 4 else 0


# One board field: eight ranks of pieces and digit runs. Counting the slashes and
# the spaces is not enough -- the payload of a record already contains seven of
# both, so a jumped-into offset lands on false positives inside a FEN and the
# worker then reads a record out of phase (`KeyError: ';'` came from exactly
# that). Matching the whole board makes an accidental hit implausible.
_BOARD = re.compile(rb'^(?:[pnbrqkPNBRQK1-8]+/){7}[pnbrqkPNBRQK1-8]+$')


def _plausible_record(buf, o, extra):
    """True when the bytes at `o` look like a record, and the next one does too.

    Used to align a worker to a record boundary after jumping into the file at
    an estimated byte offset.
    """
    end = len(buf)
    if o + 4 > end:
        return False
    ln = struct.unpack_from('<I', buf, o)[0]
    if not 20 <= ln <= 200:
        return False
    start = o + 4
    if start + ln + 4 + extra > end:
        return False
    fields = buf[start:start + ln].split(b' ')
    if len(fields) < 4 or not _BOARD.match(fields[0]) or fields[1] not in (b'w', b'b'):
        return False
    nxt = start + ln + 4 + extra
    if nxt == end:
        return True
    if nxt + 4 > end:
        return False
    ln2 = struct.unpack_from('<I', buf, nxt)[0]
    return 20 <= ln2 <= 200


def _align(buf, off, extra, span=8192):
    """First record boundary at or after `off`, or None if there is none near."""
    off = max(4, min(off, len(buf)))
    for o in range(off, min(len(buf), off + span)):
        if _plausible_record(buf, o, extra):
            return o
    return None


def _room(a, need):
    """`a` grown to hold `need` rows; the record count is not known upfront."""
    if need <= len(a):
        return a
    rows = a.shape[1] if a.ndim > 1 else None
    out = np.zeros((max(need, 2 * len(a)), rows), a.dtype) if rows else \
        np.zeros(max(need, 2 * len(a)), a.dtype)
    out[:len(a)] = a
    return out


def _read_range(job):
    """Parse the records in [start, stop); one worker's slice of a file."""
    path, start, stop, cap, white_pov, extra = job
    codes_us = np.zeros((cap, MAX_ACTIVE), dtype=np.int16)
    codes_them = np.zeros((cap, MAX_ACTIVE), dtype=np.int16)
    counts = np.zeros(cap, dtype=np.int8)
    b_us = np.zeros(cap, dtype=np.int8)
    b_them = np.zeros(cap, dtype=np.int8)
    scores = np.zeros(cap, dtype=np.int16)
    results = np.full(cap, 2, dtype=np.int8)

    n = 0
    skipped = 0
    with open(path, 'rb') as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            o = start
            end = min(stop, len(buf))
            while o + 4 <= end:
                # A record that does not decode means this range lost the phase
                # (its start was not where the plan thought): stop instead of
                # feeding the training garbage for the rest of the slice.
                res = 2
                try:
                    ln = struct.unpack_from('<I', buf, o)[0]
                    o += 4
                    fen = buf[o:o + ln].decode()
                    o += ln
                    score = struct.unpack_from('<i', buf, o)[0]
                    o += 4
                    if extra:
                        # Indexing an mmap gives the byte unsigned, and a lost
                        # game is stored as -1: unpack it signed.
                        res = struct.unpack_from('<b', buf, o)[0]
                        o += 1
                    feats = features(fen)
                except (struct.error, UnicodeDecodeError, KeyError, IndexError, ValueError):
                    skipped += 1
                    print(f'  {path}: range stopped at byte {o} after {n:,} positions',
                          flush=True)
                    break
                if feats is None:
                    skipped += 1
                    continue
                us, them, us_bucket, them_bucket = feats
                if len(us) > MAX_ACTIVE:
                    skipped += 1
                    continue
                if n == len(counts):
                    codes_us = _room(codes_us, n + 1)
                    codes_them = _room(codes_them, n + 1)
                    counts = _room(counts, n + 1)
                    b_us = _room(b_us, n + 1)
                    b_them = _room(b_them, n + 1)
                    scores = _room(scores, n + 1)
                    results = _room(results, n + 1)
                codes_us[n, :len(us)] = us
                codes_them[n, :len(them)] = them
                counts[n] = len(us)
                b_us[n] = us_bucket
                b_them[n] = them_bucket
                if white_pov and fen.split(' ')[1] == 'b':
                    score = -score
                    if res <= 1:
                        res = -res
                scores[n] = score
                results[n] = res
                n += 1
        finally:
            buf.close()
    return dict(n=n, skipped=skipped, codes_us=codes_us[:n], codes_them=codes_them[:n],
                counts=counts[:n], b_us=b_us[:n], b_them=b_them[:n], scores=scores[:n],
                results=results[:n])


def _plan(path, n_want, workers):
    """Split a file into byte ranges (start, stop, rows to pre-allocate) per worker."""
    if workers <= 1 or n_want < 400_000:
        return None
    size = os.path.getsize(path)
    have = scan_count(path)
    offset, extra = probe_format(path)
    if not have or not size:
        return None
    # Positions are roughly the same length, so a byte offset tracks record
    # index closely; the range edge then snaps forward to a real record start,
    # and each worker reads up to the *next* worker's start. Ranges therefore
    # tile the file without overlaps or holes whatever the estimate was.
    span = size if n_want >= have else max(1, int(n_want * size / have))
    chunks = max(1, min(4 * workers, n_want // 300_000))
    step = span / chunks
    edges = [offset]
    with open(path, 'rb') as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for k in range(1, chunks):
                o = _align(buf, int(offset + step * k), extra)
                if o is None:
                    return None
                if o > edges[-1]:
                    edges.append(o)
            if offset + span < size:
                o = _align(buf, int(offset + span), extra)
                if o is None:
                    return None
                edges.append(o)
            else:
                edges.append(size)
        finally:
            buf.close()
    out = []
    for start, stop in zip(edges, edges[1:]):
        # The average record length is only approximate (endgame FENs are
        # shorter), so leave room rather than grow and copy a 200 MB array.
        rows = int((stop - start) / size * have * 1.08) + 4096
        out.append((start, stop, rows))
    return out


def load_datasets(paths, limit=None, white_pov=False, workers=None):
    """Read one or more binarised position files into flat arrays.

    Record layout: <count> then per position <len><fen bytes><score int32>, and
    one more byte per record holding the game result when the file starts with
    MAGIC_BIN. Scores come out side-to-move relative: Stockfish reports them
    that way, while the old fishtest file stored White-POV scores and needs
    `white_pov`. Results are side-to-move too, and 2 where there is none.

    The files are read into a single set of arrays, so `--data a.bin b.bin`
    trains on their union -- the parallel generator writes one file per process.
    Only the headers are read first, to learn the total, so the arrays are
    allocated once at their final size instead of being doubled at the end by a
    concatenation. `limit` caps the positions taken from each file.

    Building the features is pure Python and dominates the load, so the work is
    split into byte ranges of the same file and farmed out to `workers`
    processes. Each range ends where the next one starts, so the result is the
    same positions in the same order as a single-threaded read.
    """
    if not paths:
        raise SystemExit('no data files given')
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    per_file = []
    for path in paths:
        have = scan_count(path)
        per_file.append(have if limit is None else min(have, limit))
    total = sum(per_file)

    codes_us = np.zeros((total, MAX_ACTIVE), dtype=np.int16)
    codes_them = np.zeros((total, MAX_ACTIVE), dtype=np.int16)
    counts = np.zeros(total, dtype=np.int8)
    b_us = np.zeros(total, dtype=np.int8)
    b_them = np.zeros(total, dtype=np.int8)
    scores = np.zeros(total, dtype=np.int16)
    results = np.full(total, 2, dtype=np.int8)

    n = 0
    skipped = 0
    t0 = time.time()

    def store(at, res):
        # A range edge is rounded to a record start, so the last chunk can hold
        # a few positions more than the caller asked for.
        k = min(res['n'], len(counts) - at)
        codes_us[at:at + k] = res['codes_us']
        codes_them[at:at + k] = res['codes_them']
        counts[at:at + k] = res['counts']
        b_us[at:at + k] = res['b_us']
        b_them[at:at + k] = res['b_them']
        scores[at:at + k] = res['scores']
        results[at:at + k] = res['results']
        return k, res['skipped']

    for path, n_want in zip(paths, per_file):
        start = n
        offset, extra = probe_format(path)
        jobs = _plan(path, n_want, workers)
        if jobs is not None:
            jobs = [(path, o, s, rows, white_pov, extra) for o, s, rows in jobs]
            with Pool(workers) as pool:
                for res in pool.imap(_read_range, jobs):
                    k, skip = store(n, res)
                    n += k
                    skipped += skip
                    print(f'  {path}: {n - start:,}/{n_want:,} positions read '
                          f'({time.time() - t0:.0f}s)', flush=True)
        else:
            with open(path, 'rb') as f:
                f.read(offset)
                for i in range(n_want):
                    head = f.read(4)
                    if len(head) < 4:
                        print(f'  warning: {path} ended after {i:,} positions', flush=True)
                        break
                    ln = struct.unpack('<I', head)[0]
                    fen = f.read(ln).decode()
                    score = struct.unpack('<i', f.read(4))[0]
                    res = struct.unpack('<b', f.read(1))[0] if extra else 2
                    feats = features(fen)
                    if feats is None:
                        skipped += 1
                        continue
                    us, them, us_bucket, them_bucket = feats
                    if len(us) > MAX_ACTIVE:
                        skipped += 1
                        continue
                    codes_us[n, :len(us)] = us
                    codes_them[n, :len(them)] = them
                    counts[n] = len(us)
                    b_us[n] = us_bucket
                    b_them[n] = them_bucket
                    if white_pov and fen.split(' ')[1] == 'b':
                        score = -score
                        if res <= 1:
                            res = -res
                    scores[n] = score
                    results[n] = res
                    n += 1
                    if (i + 1) % 500000 == 0:
                        print(f'  {path}: {i + 1:,} positions read '
                              f'({time.time() - t0:.0f}s)', flush=True)
        print(f'  {path}: kept {n - start:,} of {n_want:,} ({time.time() - t0:.0f}s)',
              flush=True)

    print(f'  loaded {n:,} positions from {len(paths)} file(s), skipped {skipped:,} '
          f'in {time.time() - t0:.0f}s')
    return (codes_us[:n], codes_them[:n], counts[:n], b_us[:n], b_them[:n], scores[:n],
            results[:n])


def wdl_target(cp, results, lam, scale=410.0):
    """Blend a Stockfish score with the game result, back in centipawns.

    A +500 that ended in a draw and a +500 that is really winning look the same
    as raw labels, which is why the field stopped training on cp alone. The score
    is mapped to a win probability with sigmoid(cp/scale), mixed with the result
    (1 win, 0.5 draw, 0 loss) by `lam`, and mapped back, so the network still
    predicts centipawns and nothing downstream changes.

    `results` is side-to-move relative and 2 where the file had no game: those
    rows keep the score they came with, whatever `lam` is.
    """
    p = (1.0 / (1.0 + np.exp(-cp / np.float32(scale)))).astype(np.float32)
    r = np.where(results > 0, 1.0, np.where(results < 0, 0.0, 0.5)).astype(np.float32)
    mix = np.where(results <= 1, np.float32(lam), np.float32(0.0)).astype(np.float32)
    p = mix * r + (1.0 - mix) * p
    # A decisive game at lambda 1 would push p to 0 or 1 and the logit to
    # infinity; the clamp turns those into about +/-3800 cp. Blending also
    # widens the range beyond --clip-target, which is why lambda is meant to
    # stay at 0.1-0.3 rather than at 1.
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return (scale * np.log(p / (1.0 - p))).astype(np.float32)


def active_mask(counts):
    return np.arange(MAX_ACTIVE)[None, :] < counts[:, None]


# ── Model ───────────────────────────────────────────────────────────────────

class HalfKBNet(nn.Module):
    def __init__(self, sparse_ft=True):
        super().__init__()
        # One bank for both colours: the codes are already oriented, so the two
        # accumulators differ only by which perspective produced them.
        #
        # A sparse gradient only visits the rows a batch touches, but SparseAdam
        # has to coalesce and sort those indices on every step; a dense one
        # computes 10240x512 values per step and needs a plain Adam. Which wins
        # is a property of the backend, so it stays a switch.
        self.ft = nn.EmbeddingBag(FT_IN + 1, FT_OUT, mode='sum', sparse=sparse_ft)
        self.ft_b = nn.Parameter(torch.zeros(FT_OUT))
        self.hidden = nn.Linear(2 * FT_OUT, HIDDEN)
        self.output = nn.Linear(HIDDEN, 1)

        with torch.no_grad():
            self.ft.weight.normal_(0.0, 0.01)
            self.ft.weight[PAD].zero_()
            bound_h = 1 / math.sqrt(2 * FT_OUT)
            self.hidden.weight.uniform_(-bound_h, bound_h)
            self.hidden.bias.zero_()
            bound_o = 1 / math.sqrt(HIDDEN)
            self.output.weight.uniform_(-bound_o, bound_o)
            self.output.bias.zero_()

    def _accumulate(self, codes, counts, buckets):
        idx = codes + buckets.unsqueeze(1) * PIECE_FEATURES
        # Slots past `counts` are padding and point at the always-zero row.
        # The arange has to live on the batch's device: a CPU arange compared
        # with a CUDA tensor raises a device-mismatch error on the first step.
        positions = torch.arange(codes.shape[1], device=codes.device)
        keep = positions.unsqueeze(0) < counts.unsqueeze(1)
        idx = torch.where(keep, idx, torch.full_like(idx, PAD))
        return self.ft(idx) + self.ft_b

    def forward(self, codes_us, counts, b_us, codes_them, b_them):
        x = torch.cat([self._accumulate(codes_us, counts, b_us),
                       self._accumulate(codes_them, counts, b_them)], dim=1)
        x = torch.relu(x)
        x = torch.relu(self.hidden(x))
        return self.output(x).squeeze(1)


# ── Quantisation ────────────────────────────────────────────────────────────

def quantise(w):
    max_abs = float(np.max(np.abs(w)))
    if max_abs < 1e-8:
        return np.zeros(w.shape, dtype=np.int8), 1.0
    scale = 127.0 / max_abs
    return np.clip(np.round(w * scale), -128, 127).astype(np.int8), scale


def export(model, path, codes_us, counts, b_us, codes_them, b_them, sample=8192):
    """Write the network in the THN4 layout the engine loads."""
    ft_q, s_ft = quantise(model.ft.weight.detach().cpu().numpy()[:FT_IN])
    ft_b_q = np.clip(np.round(model.ft_b.detach().cpu().numpy() * s_ft),
                     -32768, 32767).astype(np.int16)

    hidden_q, s_hid = quantise(model.hidden.weight.detach().cpu().numpy().T)
    output_q, s_out = quantise(model.output.weight.detach().cpu().numpy().T)

    # Pick the shift that brings the largest accumulator into a byte. The
    # evaluator applies the same shift before clipping, so the first layer keeps
    # full int8 resolution instead of being scaled down to fit the sum.
    sub = slice(0, min(sample, len(counts)))
    mask = active_mask(counts[sub])
    idx_us = codes_us[sub].astype(np.int32) + b_us[sub].astype(np.int32)[:, None] * PIECE_FEATURES
    idx_them = codes_them[sub].astype(np.int32) + b_them[sub].astype(np.int32)[:, None] * PIECE_FEATURES
    peak = 0
    for i in range(idx_us.shape[0]):
        m = mask[i]
        acc_us = ft_b_q.astype(np.int32) + ft_q[idx_us[i][m]].sum(axis=0, dtype=np.int32)
        acc_them = ft_b_q.astype(np.int32) + ft_q[idx_them[i][m]].sum(axis=0, dtype=np.int32)
        peak = max(peak, int(np.abs(acc_us).max()), int(np.abs(acc_them).max()))

    # The evaluator adds half a step before shifting, so the rounding must still
    # fit in a byte: pick the shift against the largest *rounded* accumulator.
    shift = 0
    while (peak + ((1 << shift) >> 1)) >> shift > 127:
        shift += 1
    scale = float(1 << shift)

    combined = s_ft * s_hid / scale
    hidden_b_q = np.clip(np.round(model.hidden.bias.detach().cpu().numpy() * combined),
                         -2147483648, 2147483647).astype(np.int32)
    output_b_q = np.int32(np.round(model.output.bias.detach().cpu().item()
                                   * combined * s_out))
    raw_output_scale = 100.0 * 1024.0 / (combined * s_out)

    print(f'  quantisation: s_ft={s_ft:.3f} s_hid={s_hid:.3f} s_out={s_out:.3f}')
    print(f'  accumulator peak {peak} -> shift {shift}; output scale {raw_output_scale:.4f}')

    with open(path, 'wb') as f:
        f.write(struct.pack('<IIIIIIfffIII', MAGIC_THN4, 4, FT_IN, FT_OUT, HIDDEN, 1,
                            1.0, 1.0, raw_output_scale, shift, 0, 0))
        f.write(ft_q.tobytes())
        f.write(ft_b_q.tobytes())
        f.write(hidden_q.tobytes())
        f.write(hidden_b_q.tobytes())
        f.write(output_q.tobytes())
        f.write(output_b_q.tobytes())

    print(f'  wrote {path} ({os.path.getsize(path) / 1024:.0f} KB)')
    return dict(ft_q=ft_q, ft_b_q=ft_b_q, hidden_q=hidden_q, hidden_b_q=hidden_b_q,
                output_q=output_q, output_b_q=output_b_q, shift=shift,
                out_scale=raw_output_scale)


def evaluate_quantised(q, codes_us, counts, b_us, codes_them, b_them):
    """Mirror of the engine's arithmetic, to measure the quantisation loss."""
    mask = active_mask(counts)
    idx_us = codes_us.astype(np.int32) + b_us.astype(np.int32)[:, None] * PIECE_FEATURES
    idx_them = codes_them.astype(np.int32) + b_them.astype(np.int32)[:, None] * PIECE_FEATURES
    hidden_t = q['hidden_q'].astype(np.int32).T          # (2*FT_OUT, HIDDEN)
    half = (1 << q['shift']) >> 1                        # same rounding as the engine
    out_w = q['output_q'].astype(np.int64).ravel()       # (32,)
    out = np.zeros(len(codes_us), dtype=np.float64)
    for i in range(len(codes_us)):
        m = mask[i]
        a_us = q['ft_b_q'].astype(np.int32) + q['ft_q'][idx_us[i][m]].sum(axis=0, dtype=np.int32)
        a_them = q['ft_b_q'].astype(np.int32) + q['ft_q'][idx_them[i][m]].sum(axis=0, dtype=np.int32)
        a = np.concatenate([np.clip((a_us + half) >> q['shift'], 0, 127),
                            np.clip((a_them + half) >> q['shift'], 0, 127)])
        h = np.maximum(0, q['hidden_b_q'] + hidden_t @ a)
        out[i] = (q['output_b_q'] + int(h.astype(np.int64) @ out_w)) * q['out_scale'] / 1024.0
    return out


# ── Training ────────────────────────────────────────────────────────────────

def main():
    global FT_OUT, HIDDEN
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=['data/fishtest_data.bin'],
                    help='binarised position files; several are read as one set')
    ap.add_argument('--limit', type=int, default=None,
                    help='positions taken from each file (default: all)')
    ap.add_argument('--out', default='data/thorns_v5.nnue')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--workers', type=int, default=None,
                    help='processes that parse the data files (default: 4)')
    ap.add_argument('--seed', type=int, default=None,
                    help='seed for the weights and the batch order, so two runs '
                         'of the same recipe are comparable')
    ap.add_argument('--clip-target', type=int, default=0, metavar='CP',
                    help='clip the labels to +/-CP centipawns (0 keeps them). '
                         'On the held-out set 15.6%% of the positions carry '
                         '|label| > 400 and they own 47%% of the squared error, '
                         'while the engine does not need the difference between '
                         '+600 and +700: clipping spends the capacity and the '
                         'validation score on positions that still matter')
    ap.add_argument('--wdl-lambda', type=float, default=0.0, metavar='L',
                    help='mix the result of the game into the label: L is the '
                         'weight of the result in win-probability space, 0 keeps '
                         'the raw Stockfish scores (default: 0). Positions from a '
                         'file that carries no result are left alone')
    ap.add_argument('--wdl-scale', type=float, default=410.0, metavar='CP',
                    help='centipawns per win-probability unit, the scale in '
                         'sigmoid(cp/scale); 410 is the value that fits '
                         'Stockfish scores (default)')
    ap.add_argument('--dense-ft', action='store_true',
                    help='give the first layer a dense gradient and a plain Adam')
    ap.add_argument('--limit-batches', type=int, default=None,
                    help='stop after this many batches, for measuring throughput')
    ap.add_argument('--val', type=float, default=0.01)
    ap.add_argument('--val-data', nargs='+', default=None,
                    help='file(s) held out from another source: the whole of '
                         '--data is then trained on and the export is chosen on '
                         'this set (default: a slice of --data)')
    ap.add_argument('--white-pov', action='store_true',
                    help='file stores White-POV scores instead of side-to-move')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                    help='where the training step runs (auto: cuda when available)')
    ap.add_argument('--init', default=None,
                    help='checkpoint or state dict to start from instead of random weights')
    ap.add_argument('--king-buckets', type=int, default=BUCKETS, choices=(16, 32),
                    help='king bucket grid: 32 keeps the file of the king, 16 '
                         'folds the two halves together (default 16)')
    ap.add_argument('--ft-out', type=int, default=FT_OUT,
                    help='first layer outputs, i.e. the accumulator width (default 512)')
    ap.add_argument('--hidden', type=int, default=HIDDEN,
                    help='hidden layer width (default 64)')
    args = ap.parse_args()

    # The architecture is module-level because the export and the engine header
    # carry it; the flags only pick which shape a run uses.
    set_buckets(args.king_buckets)
    FT_OUT, HIDDEN = args.ft_out, args.hidden
    if FT_OUT < 1 or HIDDEN < 1:
        raise SystemExit('--ft-out and --hidden must be positive')

    torch.set_num_threads(args.threads)
    has_cuda = torch.cuda.is_available()
    if args.device == 'cuda' and not has_cuda:
        raise SystemExit('--device cuda was requested but torch.cuda.is_available() is False: '
                         'no GPU in this machine, or a CPU-only torch build')
    if args.device == 'auto':
        device = torch.device('cuda' if has_cuda else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'torch {torch.__version__}, {args.threads} threads, {device.type}', flush=True)
    print(f'  architecture {FT_IN}x{FT_OUT} -> {2 * FT_OUT} -> {HIDDEN} -> 1', flush=True)
    if device.type == 'cuda':
        print(f'  {torch.cuda.get_device_name(0)}, '
              f'{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB')

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    data = load_datasets(args.data, args.limit, args.white_pov, args.workers)
    codes_us, codes_them, counts, b_us, b_them, scores, results = data
    n = len(scores)

    if args.wdl_lambda > 0.0:
        known = int((results <= 1).sum())
        print(f'  wdl: lambda {args.wdl_lambda:.2f} at {args.wdl_scale:.0f} cp/unit, '
              f'{known:,} of {n:,} positions carry a game result', flush=True)
        if not known:
            print('  warning: no position carries a game result, so there is '
                  'nothing to mix in and the targets are the raw scores', flush=True)

    # Split by index instead of copying the arrays: two code sets are already
    # ~640 MB for five million positions. With --val-data the whole training
    # file is used and the held-out file is the only thing the export is
    # selected on: a slice of the training file shares its label bias, and a
    # network that scored better on it than v9 evaluated 12 cp worse against
    # Stockfish's scores, so the split cannot tell overfitting from progress.
    if args.val_data:
        val_data = load_datasets(args.val_data, None, args.white_pov, args.workers)
        train_idx = np.arange(n)
        val_idx = np.arange(len(val_data[-1]))
    else:
        order = np.random.default_rng(1234).permutation(n)
        n_val = max(1000, int(n * args.val))
        val_idx = np.sort(order[:n_val])
        train_idx = np.sort(order[n_val:])
        val_data = data
    vcodes_us, vcodes_them, vcounts, vb_us, vb_them, vscores, vresults = val_data
    print(f'train {len(train_idx):,} / val {len(val_idx):,}', flush=True)

    model = HalfKBNet(sparse_ft=not args.dense_ft).to(device)
    if args.init:
        state = torch.load(args.init, map_location=device)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        model.load_state_dict(state)
        print(f'  warm start from {args.init}', flush=True)
    if args.dense_ft:
        opt_dense = torch.optim.Adam(model.parameters(), lr=args.lr)
        opts = [opt_dense]
    else:
        opts = [torch.optim.SparseAdam([model.ft.weight], lr=args.lr)]
        dense = [p for name, p in model.named_parameters() if name != 'ft.weight']
        opt_dense = torch.optim.Adam(dense, lr=args.lr)
        opts.append(opt_dense)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dense, T_max=args.epochs)
    crit = nn.MSELoss()

    def batches(arrays, idx, bs, shuffle=True, tag=0):
        a_us, a_them, a_counts, a_b_us, a_b_them, a_scores, a_results = arrays
        seed = None if args.seed is None else args.seed * 1000 + tag
        order = np.random.default_rng(seed).permutation(len(idx)) if shuffle \
            else np.arange(len(idx))
        for start in range(0, len(idx), bs):
            sel = idx[order[start:start + bs]]
            cp = a_scores[sel].astype(np.float32)
            if args.clip_target:
                cp = np.clip(cp, -args.clip_target, args.clip_target)
            if args.wdl_lambda > 0.0:
                cp = wdl_target(cp, a_results[sel], args.wdl_lambda, args.wdl_scale)
            y = cp / 100.0
            yield tuple(t.to(device) for t in (
                torch.from_numpy(a_us[sel].astype(np.int64)),
                torch.from_numpy(a_counts[sel].astype(np.int64)),
                torch.from_numpy(a_b_us[sel].astype(np.int64)),
                torch.from_numpy(a_them[sel].astype(np.int64)),
                torch.from_numpy(a_b_them[sel].astype(np.int64)),
                torch.from_numpy(y)))

    def val_rmse():
        model.eval()
        total = 0.0
        seen = 0
        with torch.no_grad():
            for c_us, k, us, c_them, them, y in batches(val_data, val_idx, args.batch,
                                                       shuffle=False):
                total += float(((model(c_us, k, us, c_them, them) - y) ** 2).sum())
                seen += len(y)
        model.train()
        return math.sqrt(total / seen) * 100.0

    t0 = time.time()
    best = float('inf')
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for i, (c_us, k, us, c_them, them, y) in enumerate(
                batches(data, train_idx, args.batch, tag=epoch)):
            pred = model(c_us, k, us, c_them, them)
            loss = crit(pred, y)
            for opt in opts:
                opt.zero_grad(set_to_none=False)
            loss.backward()
            for opt in opts:
                opt.step()
            with torch.no_grad():
                model.ft.weight[PAD].zero_()
            running += float(loss.item()) * len(y)
            seen += len(y)
            if (i + 1) % 100 == 0:
                print(f'  epoch {epoch + 1} {seen:,}/{len(train_idx):,} '
                      f'rmse {math.sqrt(running / seen) * 100:.1f} cp '
                      f'({time.time() - t0:.0f}s)', flush=True)
            if args.limit_batches and i + 1 >= args.limit_batches:
                break
        if args.limit_batches:
            print(f'stopped after {seen:,} positions: '
                  f'{seen / (time.time() - t0) / 1000:.1f}k pos/s', flush=True)
            return
        sched.step()
        score = val_rmse()
        print(f'epoch {epoch + 1}: train rmse {math.sqrt(running / seen) * 100:.1f} cp, '
              f'val rmse {score:.1f} cp ({time.time() - t0:.0f}s)', flush=True)
        # Rolling checkpoint, so a session cut short (Kaggle stops at 12h) can be
        # resumed with --init instead of restarting from scratch.
        torch.save({'model': model.state_dict(), 'epoch': epoch + 1, 'val': score},
                   args.out.replace('.nnue', '') + '_last.pt')
        if score < best:
            best = score
            sel = train_idx[:min(8192, len(train_idx))]
            export(model, args.out, codes_us[sel], counts[sel], b_us[sel],
                   codes_them[sel], b_them[sel])
            torch.save(model.state_dict(), args.out.replace('.nnue', '.pt'))

    q = load_nnue(args.out)

    print('comparing float and quantised evaluation:')
    sub = val_idx[:min(50, len(val_idx))]
    model.eval()
    with torch.no_grad():
        ref = model(torch.from_numpy(vcodes_us[sub].astype(np.int64)).to(device),
                    torch.from_numpy(vcounts[sub].astype(np.int64)).to(device),
                    torch.from_numpy(vb_us[sub].astype(np.int64)).to(device),
                    torch.from_numpy(vcodes_them[sub].astype(np.int64)).to(device),
                    torch.from_numpy(vb_them[sub].astype(np.int64)).to(device)
                    ).cpu().numpy() * 100.0
    got = evaluate_quantised(q, vcodes_us[sub], vcounts[sub], vb_us[sub],
                             vcodes_them[sub], vb_them[sub])
    err = np.abs(got - ref)
    print(f'  max |difference| {err.max():.1f} cp, mean {err.mean():.1f} cp')
    print(f'  first values: float {ref[:5].round(0)} vs quantised {got[:5].round(0)}')
    print(f'  validation targets {vscores[sub][:5]}, quantised-from-target '
          f'{got[:5].round(0)}')


def load_nnue(path):
    """Read an exported network back, to verify it against the engine."""
    raw = open(path, 'rb').read()
    ft_in, ft_out, hid = struct.unpack_from('<III', raw, 8)
    out_scale = struct.unpack_from('<f', raw, 32)[0]
    shift = struct.unpack_from('<I', raw, 36)[0]
    o = 48

    ft = np.frombuffer(raw, np.int8, ft_in * ft_out, o).reshape(ft_in, ft_out)
    o += ft_in * ft_out
    ft_b = np.frombuffer(raw, np.int16, ft_out, o)
    o += 2 * ft_out
    hidden = np.frombuffer(raw, np.int8, 2 * ft_out * hid, o).reshape(2 * ft_out, hid)
    o += 2 * ft_out * hid
    hidden_b = np.frombuffer(raw, np.int32, hid, o)
    o += 4 * hid
    output = np.frombuffer(raw, np.int8, hid, o)
    o += hid
    output_b = np.frombuffer(raw, np.int32, 1, o)[0]

    return dict(ft_q=ft, ft_b_q=ft_b, hidden_q=hidden, hidden_b_q=hidden_b,
                output_q=output.reshape(hid, 1), output_b_q=output_b,
                shift=int(shift), out_scale=out_scale)


def evaluate_fens(path, fens):
    """Quantised evaluation of raw FENs, for comparing with the engine."""
    q = load_nnue(path)
    rows = [features(f) for f in fens]
    codes_us = np.zeros((len(rows), MAX_ACTIVE), dtype=np.int16)
    codes_them = np.zeros((len(rows), MAX_ACTIVE), dtype=np.int16)
    counts = np.zeros(len(rows), dtype=np.int8)
    b_us = np.zeros(len(rows), dtype=np.int8)
    b_them = np.zeros(len(rows), dtype=np.int8)
    for i, (us, them, us_bucket, them_bucket) in enumerate(rows):
        codes_us[i, :len(us)] = us
        codes_them[i, :len(them)] = them
        counts[i] = len(us)
        b_us[i] = us_bucket
        b_them[i] = them_bucket
    return evaluate_quantised(q, codes_us, counts, b_us, codes_them, b_them)


if __name__ == '__main__':
    main()
