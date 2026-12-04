#!/usr/bin/env python3
"""Generate training data with Stockfish self-play.

Writes the binary format train.py reads: a magic, the count, then per position
<len><fen bytes><score int32><result int8>. The score is relative to the side to
move -- Stockfish reports it that way, so no sign gymnastics are needed. The old
fishtest file had its labels attached to the wrong node, which left the scores
uncorrelated with material (0.03) and produced a material-blind network.

The result byte is how that game ended, from the side to move of the record: 1
won, 0 drew, -1 lost, 2 unknown (a game stopped at --max-plies has no result and
is not given a guessed one). It is what `train.py --wdl-lambda` blends into the
label, and it is why positions are written when the game ends rather than as it
goes: halfway through nobody knows the outcome.

Usage:
  python gen_data.py --out data/sf_5m.bin --until 5000000 --depth 8

--until is the form to use for a long run: it tops the file up to that number
of positions and exits, so relaunching the same command after an interruption
resumes instead of duplicating, in any shell (cmd, PowerShell, bash).

Generating millions of positions takes hours, so the run can be split across
sessions: pass --append and the same --out, and each run continues after the
last complete record instead of starting over. A file cut short by a killed
process is repaired on the way in (the trailing partial record is dropped and
the count header is rewritten), which is the failure we hit the first time.
"""

import argparse
import os
import random
import struct
import subprocess
import sys
import time

import chess

DEFAULT_ENGINE = os.path.join(os.path.dirname(__file__), 'data', 'stockfish_extracted',
                              'stockfish', 'stockfish-windows-x86-64-avx2.exe')

MAGIC = 0x324E4854     # "THN2": a file whose records carry a game result


class Engine:
    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.send('uci')
        self.wait('uciok')

    def send(self, cmd):
        self.p.stdin.write(cmd + '\n')
        self.p.stdin.flush()

    def wait(self, token):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine died')
            if line.strip() == token:
                return

    def search(self, fen, moves, depth):
        """Return (score in cp from the side to move, best move in uci)."""
        cmd = f'position fen {fen}'
        if moves:
            cmd += ' moves ' + ' '.join(moves)
        self.send(cmd)
        self.send(f'go depth {depth}')

        score = None
        best = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine died')
            if line.startswith('info') and ' score ' in line:
                tok = line.split()
                i = tok.index('score')
                if tok[i + 1] == 'cp':
                    score = int(tok[i + 2])
                elif tok[i + 1] == 'mate':
                    plies = int(tok[i + 2])
                    score = (30000 - abs(plies)) * (1 if plies > 0 else -1)
            elif line.startswith('bestmove'):
                best = line.split()[1]
                break
        return score, best

    def close(self):
        try:
            self.send('quit')
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def probe(path):
    """Header size and trailing bytes per record, from the file's magic.

    Files written before the result was stored start with the count and have no
    trailer; appending to one keeps it that way instead of leaving a file whose
    first half is in one layout and whose second half is in another.
    """
    with open(path, 'rb') as f:
        head = f.read(4)
    if len(head) == 4 and struct.unpack('<I', head)[0] == MAGIC:
        return 8, 1
    return 4, 0


def repair(path):
    """Drop a trailing partial record and return the number of complete ones."""
    offset, extra = probe(path)
    with open(path, 'r+b') as f:
        size = f.seek(0, os.SEEK_END)
        if size < offset:
            return 0
        count = 0
        good = offset
        while good + 8 + extra <= size:
            f.seek(good)
            ln = struct.unpack('<I', f.read(4))[0]
            end = good + 8 + ln + extra
            if end > size:
                break
            good = end
            count += 1
        if good < size:
            f.truncate(good)
        f.seek(offset - 4)
        f.write(struct.pack('<I', count))
        return count


def play_game(engine, depth, opening, max_plies):
    """Play one game; return the positions it visited and how it ended.

    Holding a game in memory costs at most `max_plies` records, and it is the
    only way to write the result next to the positions: it is not known until
    the game is over.
    """
    board = chess.Board()
    moves = []
    for move in opening:
        board.push(move)
        moves.append(move.uci())

    positions = []
    while not board.is_game_over() and len(moves) < max_plies:
        score, best = engine.search(board.fen(), [], depth)
        if score is None or best in (None, '(none)'):
            break
        if abs(score) < 29900:              # skip decided/mate positions
            positions.append((board.fen(), score))
        move = chess.Move.from_uci(best)
        if move not in board.legal_moves:
            break
        board.push(move)
        moves.append(best)
    return positions, board.result()


def result_code(result, stm_is_white):
    """The game's outcome from the side to move: 1 won, 0 drew, -1 lost.

    2 means there is no result to record -- '*' is what python-chess reports for
    a game that stopped before it was over, and a guessed result would quietly
    teach the network something false.
    """
    if result == '1-0':
        white = 1
    elif result == '0-1':
        white = -1
    elif result == '1/2-1/2':
        white = 0
    else:
        return 2
    return white if stm_is_white else -white


def random_opening(rng, max_plies):
    """Random book moves from the start position.

    Stops early when the game is already over: random play can mate itself (the
    fool's mate 1.f3 e5 2.g4 Qh4# is reachable within six plies), and asking for
    a move in a mated position is an IndexError, which killed a 2.9M run.
    """
    board = chess.Board()
    moves = []
    for _ in range(rng.randint(0, max_plies)):
        legal = list(board.legal_moves)
        if not legal:
            break
        move = rng.choice(legal)
        moves.append(move)
        board.push(move)
    return board, moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default=DEFAULT_ENGINE)
    ap.add_argument('--out', default='data/sf_selfplay.bin')
    ap.add_argument('--positions', type=int, default=200000)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--opening', type=int, default=6, help='max random opening plies')
    ap.add_argument('--max-plies', type=int, default=160)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--append', action='store_true',
                    help='continue an existing file instead of overwriting it')
    ap.add_argument('--until', type=int, default=0,
                    help='keep going until the file holds this many positions in total, '
                         'implies --append (a single long run, safe to relaunch)')
    args = ap.parse_args()

    if args.until:
        args.append = True

    kept = 0
    offset, extra = 8, 1          # a new file carries the result of the game
    if args.append and os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        kept = repair(args.out)
        offset, extra = probe(args.out)   # an older file keeps its own layout
        print(f'  continuing {args.out}: {kept:,} positions already there', flush=True)

    # Shift the seed by what is already collected: relaunching the same command
    # then produces new games instead of repeating the first chunk's openings.
    rng = random.Random(args.seed + kept)
    engine = Engine(args.engine)

    target = args.positions
    if args.until:
        target = max(0, args.until - kept)
        if target <= 0:
            engine.close()
            print(f'{args.out} already holds {kept:,} positions, nothing to do')
            return

    written = 0
    games = 0
    t0 = time.time()
    # 'ab' would force every write to the end of the file and break the header
    # patch at the end, so reopen read/write and seek past the last record.
    with open(args.out, 'r+b' if kept else 'wb') as f:
        if kept:
            f.seek(0, os.SEEK_END)
        else:
            # the count is patched with the real one at the end
            f.write(struct.pack('<II', MAGIC, 0))

        def write(fen, score, result):
            nonlocal written
            data = fen.encode()
            f.write(struct.pack('<I', len(data)))
            f.write(data)
            f.write(struct.pack('<i', score))
            if extra:
                f.write(struct.pack('<b', result_code(result, fen.split(' ')[1] == 'w')))
            written += 1

        while written < target:
            board, opening = random_opening(rng, args.opening)
            if not board.is_game_over():
                positions, result = play_game(engine, args.depth, opening, args.max_plies)
                for fen, score in positions:
                    write(fen, score, result)
            games += 1

            if games % 10 == 0:
                rate = written / max(1e-9, time.time() - t0)
                eta = (target - written) / max(1e-9, rate)
                print(f'  {written:,}/{target:,} positions ({kept + written:,} in file), '
                      f'{games} games, {rate:.0f} pos/s, eta {eta / 60:.0f} min', flush=True)

        f.seek(offset - 4)
        f.write(struct.pack('<I', kept + written))

    engine.close()
    print(f'wrote {written:,} positions to {args.out} '
          f'({os.path.getsize(args.out) / 1e6:.1f} MB) in {(time.time() - t0) / 60:.1f} min, '
          f'{kept + written:,} total')


if __name__ == '__main__':
    main()
