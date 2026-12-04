#!/usr/bin/env python3
"""Play two networks of one engine against each other at a fixed node count.

The engine binary is shared by both sides, the only thing that changes is
EvalFile, so whatever the result says is a statement about the evaluation and
not about the search. Nodes per move are fixed instead of a clock because a
shared runner has no stable speed: at fixed nodes both sides search to the same
depth no matter how busy the machine is, and a game costs the same everywhere.

Openings come from a book and every opening is played twice with the colours
swapped. That is what makes the *pair* the unit of measurement: the pair shares
one opening, so the book cancels out, and the error bar is computed on pair
scores (pentanomial) instead of on single games, which is roughly twice as tight
for the same number of games.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import chess
import chess.engine
import chess.pgn

MATE = 100000


@dataclass
class Pair:
    index: int
    fen: str


@dataclass
class Game:
    pair: int
    fen: str
    a_is_white: bool
    moves: list
    result: str
    reason: str
    a_points: float
    plies: int


def parse_epd(line: str):
    """Board for one book line, EPD with operations or plain FEN."""
    board = chess.Board()
    try:
        board.set_epd(line)
    except ValueError:
        try:
            board = chess.Board(line.split(";")[0].strip())
        except ValueError:
            return None
    if not board.is_valid() or board.is_game_over():
        return None
    return board.fen()


def sample_book(path: str, count: int, seed: int) -> list:
    """Pick `count` openings without parsing the whole book.

    The UHO book is 2.6 million lines and 175 MB, and building a Board for each
    one costs minutes; only the sampled lines are worth parsing. Two passes:
    count the lines, then take the chosen ones with islice.
    """
    rng = random.Random(seed)
    with open(path, encoding="utf-8", errors="replace") as handle:
        total = sum(1 for _ in handle)
    if total == 0:
        return []

    chosen = sorted(rng.sample(range(total), min(count, total)))
    opens = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        position = 0
        for index in chosen:
            skip = index - position
            if skip:
                next(itertools.islice(handle, skip, skip), None)
                position = index
            line = handle.readline()
            position += 1
            if not line:
                break
            fen = parse_epd(line.strip())
            if fen:
                opens.append(fen)
    return opens


def configure(engine, net: str, args) -> None:
    options = {"Threads": 1, "Hash": args.hash}
    if net:
        options["EvalFile"] = net
    # Older builds default this off, and then the match silently compares two
    # hand-crafted evaluations.
    try:
        engine.configure(dict(options, UseNNUE=True))
    except chess.engine.EngineError:
        engine.configure(options)


def play_one(engine_a, engine_b, a_is_white: bool, pair: Pair, args, tag) -> Game:
    board = chess.Board(pair.fen)
    moves = []
    resign_streak = {chess.WHITE: 0, chess.BLACK: 0}
    quiet_plies = 0
    reason = "rules"

    while not board.is_game_over(claim_draw=True):
        if board.ply() >= args.max_plies:
            reason = "max plies"
            break

        white_to_move = board.turn == chess.WHITE
        engine = engine_a if white_to_move == a_is_white else engine_b
        # `tag` is a fresh object per game: python-chess only sends ucinewgame
        # when the game argument it was given changes, and the engine answers
        # ucinewgame by emptying its hash. Without this the two processes carry a
        # hash filled by different earlier games, which is a measurable bias.
        played = engine.play(
            board,
            chess.engine.Limit(nodes=args.nodes),
            game=tag,
            info=chess.engine.INFO_SCORE,
        )
        move = played.move
        if move is None or move not in board.legal_moves:
            raise RuntimeError(f"illegal move {move} in {board.fen()}")

        # A bare `info string` line (the network description) arrives merged with
        # the search info, and when it lands last the dict has no score left.
        # Adjudication is only a shortcut, so an unreadable ply just does not
        # count towards a streak instead of failing the whole match.
        score = played.info.get("score")
        if score is None:
            resign_streak[board.turn] = 0
            quiet_plies = 0
            board.push(move)
            moves.append(move)
            continue

        white_cp = score.pov(chess.WHITE).score(mate_score=MATE)
        mover_cp = white_cp if white_to_move else -white_cp

        streak = resign_streak[board.turn] + 1 if mover_cp <= -args.resign_cp else 0
        resign_streak[board.turn] = streak
        if streak >= args.resign_plies:
            result = "0-1" if white_to_move else "1-0"
            reason = f"resign {mover_cp:+d}"
            board.push(move)
            moves.append(move)
            return Game(
                pair.index,
                pair.fen,
                a_is_white,
                moves,
                result,
                reason,
                1.0 if (result == "1-0") == a_is_white else 0.0,
                board.ply(),
            )

        if board.fullmove_number >= args.draw_move and abs(white_cp) <= args.draw_cp:
            quiet_plies += 1
        else:
            quiet_plies = 0
        if quiet_plies >= args.draw_plies:
            result = "1/2-1/2"
            reason = f"draw adjudicated at {white_cp:+d}"
            board.push(move)
            moves.append(move)
            return Game(
                pair.index, pair.fen, a_is_white, moves, result, reason, 0.5, board.ply()
            )

        board.push(move)
        moves.append(move)

    if reason != "rules":
        result = "1/2-1/2"
    else:
        outcome = board.outcome(claim_draw=True)
        result = "1/2-1/2"
        if outcome is not None and outcome.winner is not None:
            result = "1-0" if outcome.winner == chess.WHITE else "0-1"
            reason = outcome.termination.name.lower()

    points = 0.5
    if result == "1-0":
        points = 1.0 if a_is_white else 0.0
    elif result == "0-1":
        points = 0.0 if a_is_white else 1.0

    return Game(
        pair.index, pair.fen, a_is_white, moves, result, reason, points, board.ply()
    )


def run_pairs(pairs: list, nets: dict, args) -> list:
    engine_a = chess.engine.SimpleEngine.popen_uci(os.path.abspath(args.engine))
    engine_b = chess.engine.SimpleEngine.popen_uci(
        os.path.abspath(args.engine_b or args.engine)
    )
    games = []
    try:
        configure(engine_a, nets["a"], args)
        configure(engine_b, nets["b"], args)
        for pair in pairs:
            for a_is_white in (True, False):
                games.append(
                    play_one(engine_a, engine_b, a_is_white, pair, args, object())
                )
    finally:
        engine_a.quit()
        engine_b.quit()
    return games


def elo(pair_scores: list):
    """Elo of side A with a pentanomial error bar."""
    count = len(pair_scores)
    mean = sum(pair_scores) / count
    # A clean sweep still has to produce a number, so pretend half a pair went
    # the other way. The error bar already says the result is not resolved.
    bounded = min(max(mean, 0.5 / count), 1.0 - 0.5 / count)
    value = -400.0 * math.log10(1.0 / bounded - 1.0)
    if count > 1:
        var = sum((x - mean) ** 2 for x in pair_scores) / (count - 1)
        spread = math.sqrt(var / count)
    else:
        spread = 0.0
    error = 400.0 / math.log(10.0) * spread / (bounded * (1.0 - bounded))
    return value, error


def side_label(engine: str, net: str, other_engine: str) -> str:
    """Name a side in the PGN. Two binaries need their name, one does not."""
    name = os.path.basename(net) if net else 'default'
    if engine != other_engine:
        return f"{os.path.basename(engine)}({name})"
    return os.path.basename(net) or os.path.basename(engine)


def write_pgn(path: str, games: list, labels: dict, args) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for item in games:
            board = chess.Board(item.fen)
            white, black = labels["a"], labels["b"]
            if not item.a_is_white:
                white, black = black, white
            for move in item.moves:
                board.push(move)
            game = chess.pgn.Game.from_board(board)
            game.headers["Event"] = "Thorns networks"
            game.headers["Site"] = "match.py"
            game.headers["White"] = f"Thorns({white})"
            game.headers["Black"] = f"Thorns({black})"
            game.headers["Nodes"] = str(args.nodes)
            game.headers["Opening"] = args.opening_names[item.pair]
            # from_board() reads the result off the board, and an adjudicated game
            # ends without one, so the PGN would say "*" for every game that was
            # resigned or called a draw and disagree with the JSON beside it.
            game.headers["Result"] = item.result
            game.headers["Termination"] = item.reason
            print(game, file=handle, end="\n\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, help="engine binary")
    parser.add_argument("--engine-b", default=None,
                        help="engine binary for side B (default: the same as A)")
    parser.add_argument("--net-a", default="", help="EvalFile for side A")
    parser.add_argument("--net-b", default="", help="EvalFile for side B")
    parser.add_argument("--book", required=True, help="EPD/FEN file of openings")
    parser.add_argument("--games", type=int, default=2000, help="games, even")
    parser.add_argument("--nodes", type=int, default=20000, help="nodes per move")
    parser.add_argument("--hash", type=int, default=32, help="hash MB per engine")
    parser.add_argument("--concurrency", type=int, default=2, help="pairs at once")
    parser.add_argument("--seed", type=int, default=1, help="book order")
    parser.add_argument("--max-plies", type=int, default=240, help="draw here")
    parser.add_argument("--resign-cp", type=int, default=1200)
    parser.add_argument("--resign-plies", type=int, default=4)
    parser.add_argument("--draw-move", type=int, default=40, help="fullmove to start")
    parser.add_argument("--draw-cp", type=int, default=15)
    parser.add_argument("--draw-plies", type=int, default=8)
    parser.add_argument("--out", required=True, help="output prefix, no extension")
    args = parser.parse_args(argv)
    pairs_wanted = max(1, args.games // 2)
    positions = sample_book(args.book, pairs_wanted, args.seed)
    if len(positions) < pairs_wanted:
        print(
            f"book {args.book} gave {len(positions)} openings, "
            f"{pairs_wanted} needed",
            file=sys.stderr,
        )
        return 1

    pairs = [Pair(i, fen) for i, fen in enumerate(positions)]
    args.opening_names = list(positions)

    nets = {"a": args.net_a, "b": args.net_b}
    engine_b = args.engine_b or args.engine
    # An engine left without --net-* falls back to its built-in EvalFile. That
    # is what a single binary wants by default, but between two binaries it
    # silently turns an engine comparison into a network one.
    if engine_b != args.engine and not (args.net_a and args.net_b):
        print(
            "two engine binaries need --net-a and --net-b: one of the sides "
            "would otherwise play with its default network",
            file=sys.stderr,
        )
        return 2
    labels = {
        "a": side_label(args.engine, args.net_a, engine_b),
        "b": side_label(engine_b, args.net_b, args.engine),
    }
    workers = max(1, min(args.concurrency, len(pairs)))
    chunks = [pairs[i::workers] for i in range(workers)]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(lambda chunk: run_pairs(chunk, nets, args), chunks):
            results.extend(part)

    results.sort(key=lambda game: (game.pair, game.a_is_white))
    pair_scores = [0.0] * len(pairs)
    for game in results:
        pair_scores[game.pair] += game.a_points / 2.0

    wins = sum(1 for game in results if game.a_points == 1.0)
    draws = sum(1 for game in results if game.a_points == 0.5)
    losses = sum(1 for game in results if game.a_points == 0.0)
    value, error = elo(pair_scores)
    score = sum(pair_scores) / len(pair_scores)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_pgn(args.out + ".pgn", results, labels, args)
    summary = {
        "engine": os.path.basename(args.engine),
        "engine_b": os.path.basename(engine_b),
        "net_a": args.net_a,
        "net_b": args.net_b,
        "nodes": args.nodes,
        "games": len(results),
        "pairs": len(pairs),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(score, 4),
        "elo": round(value, 1),
        "elo_error": round(error, 1),
        "pair_scores": pair_scores,
    }
    with open(args.out + ".json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"{labels['a']} vs {labels['b']} "
        f"at {args.nodes} nodes: {len(results)} games "
        f"+{wins} ={draws} -{losses}, score {score:.3f}, "
        f"Elo {value:+.1f} +/- {error:.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
