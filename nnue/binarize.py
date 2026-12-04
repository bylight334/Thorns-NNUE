#!/usr/bin/env python3
"""Pre-binarize fishtest positions to numpy features for fast training."""
import sys, os, struct, time
import numpy as np
import chess

sys.path.insert(0, os.path.dirname(__file__))

FT_IN_DIMS = 768
MAX_ACTIVE = 32

PIECE_MAP = {
    (chess.PAWN, chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4, (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11,
}

def collect_features(board):
    feats = []
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is None:
            continue
        pid = PIECE_MAP[(pc.piece_type, pc.color)]
        feats.append(pid * 64 + sq)
    return feats

def binarize(input_bin, output_npz, max_pos=None):
    t0 = time.time()
    features = []
    scores = []
    skipped = 0
    count = 0

    with open(input_bin, 'rb') as f:
        total = struct.unpack('<I', f.read(4))[0]
        limit = min(total, max_pos or total)
        print(f"Reading {limit:,} positions from {input_bin}")

        for _ in range(limit):
            buf = f.read(4)
            if len(buf) < 4: break
            fl = struct.unpack('<I', buf)[0]
            fen = f.read(fl)
            if len(fen) < fl: break
            buf2 = f.read(4)
            if len(buf2) < 4: break
            sc = struct.unpack('<i', buf2)[0]

            fen_str = fen.decode('ascii', errors='replace')
            try:
                board = chess.Board(fen_str)
            except ValueError:
                skipped += 1
                continue

            feats = collect_features(board)
            if len(feats) > MAX_ACTIVE:
                feats = feats[:MAX_ACTIVE]

            feat_arr = np.zeros(MAX_ACTIVE, dtype=np.int16)
            feat_arr[:len(feats)] = np.array(feats, dtype=np.int16) + 1  # +1: 0=padding, 1..768=valid
            features.append(feat_arr)
            scores.append(sc / 100.0)
            count += 1

            if count % 500000 == 0:
                elapsed = time.time() - t0
                print(f"  {count:,}/{limit:,} ({elapsed:.1f}s, {count/elapsed:.0f} pos/s)")

    features = np.array(features, dtype=np.int16)
    scores = np.array(scores, dtype=np.float32)

    np.savez_compressed(output_npz, features=features, scores=scores)
    elapsed = time.time() - t0
    sz = os.path.getsize(output_npz)
    print(f"\nDone: {count:,} positions, {skipped:,} skipped")
    print(f"  Time: {elapsed:.1f}s ({count/elapsed:.0f} pos/s)")
    print(f"  File: {output_npz} ({sz/1024/1024:.1f} MB)")
    print(f"  Features: {features.shape}, Scores: {scores.shape}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=os.path.join(os.path.dirname(__file__), 'data', 'fishtest_data.bin'))
    parser.add_argument('--output', default=os.path.join(os.path.dirname(__file__), 'data', 'fishtest_features.npz'))
    parser.add_argument('--max-positions', type=int, default=None)
    args = parser.parse_args()
    binarize(args.input, args.output, args.max_positions)
