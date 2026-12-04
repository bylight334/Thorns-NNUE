# Thorns-NNUE

The training half of Thorns, and nothing else: the code that turns self-play
positions or Lichess games into a `.nnue` file. The engine, its history, the
networks and the datasets stay in the engine repository, which is private.

This repository is public so that GitHub Actions on standard runners are free and
unmetered. That is the only reason it exists, so keep it to code: the files here
are a few hundred KB, while `nnue/data` in the working tree is 24 GB of positions
that must never be committed.

## What is here

    nnue/train.py          binarised positions -> .nnue, resumable per epoch
    nnue/gen_data.py        Stockfish self-play -> binarised positions
    nnue/gen_parallel.py    split a gen_data.py run across processes
    nnue/binarize.py        label positions from another engine
    nnue/lichess_to_bin.py  Lichess games -> binarised positions
    nnue/match.py           two networks, one engine -> Elo with an error bar
    nnue/requirements.txt   torch, numpy, python-chess, zstandard

## Rates

- `gen_data.py`, depth 8, one runner core: **731 positions/s**, from a job that
  wrote 250,019 positions in 5.7 min. Twenty shards at once is around 52M
  positions an hour of wall clock, so datagen is no longer what the compute is
  spent on.
- `train.py`, CPU: **6.3k positions/s**, measured on a laptop with two threads
  while eight other threads were busy with an SPRT. That is a floor rather than
  a measurement, and the runner has four cores to itself.

For scale: a 250,000-position shard is six minutes of datagen; the 500 MB of
artifact storage the Free plan gives an account is about 40M positions, i.e. an
hour of those twenty shards.

## Workflows

Both are `workflow_dispatch` only. Do not add `pull_request_target`: it is the one
trigger that hands secrets to a fork, and on a public repository anybody can open
the pull request.

### Datagen

One job per shard, `shards` of them at once, up to the 20 concurrent jobs the
Free plan allows. This is where the free compute is worth having: twenty jobs of
four cores is eighty cores of self-play against the eight threads of one machine.

Each job downloads Stockfish from the release named in `stockfish-url`, plays at
`depth`, and uploads `shard-N.bin` as an artifact. The output is the format
`train.py` reads, so the shards can be fed to it directly.

Artifact storage is the constraint, not the minutes, and not the clock either: a
250,000-position shard is 14.7 MB of positions and 3.1 MB as an artifact, while
the Free plan holds 500 MB for the whole account. That is about 40M positions,
which twenty shards reach in an hour. Lower `retention-days` or move the shards
to a release of this repository if you need more than that at once.

### The position file

A magic and the count, then per position `<len><fen><score int32><result int8>`.
The score is Stockfish's, from the side to move; the result byte is how that game
ended from the same side (1 won, 0 drew, -1 lost, 2 unknown, which is what a game
cut off at `--max-plies` gets rather than a guess). Files written before this
existed start with the count and have no result byte: `train.py` tells the two
apart by the magic, so the Lichess conversions keep working and simply carry no
result.

`train.py --wdl-lambda L`, or the `wdl-lambda` input of the Train workflow, mixes
the result into the target instead of using the raw score: the label becomes a win
probability `sigmoid(cp/410)`, blended with 1/0.5/0 for win/draw/loss, and mapped
back to centipawns so the loss and the evaluator keep working on cp. `L` is 0 by
default, which leaves the targets exactly as they were; the field trains with
0.1-0.3, and 0.5 measured worse. Positions with no result keep their raw score
whatever `L` is.

### Train

`data-urls` takes space-separated URLs of `.bin` files, downloaded into the job.
The job trains on CPU, and the six-hour cap is the limit that bites: `train.py`
writes `out/thorns_last.pt` after every epoch, so a run longer than that is a
chain of jobs, each starting with `init-url` pointing at the previous one's
`_last.pt`. The last job's `.nnue` is the network to test.

### Match

Loss numbers cannot rank networks: the same two here come out opposite ways
depending on which set they are scored on, because the set that is closer to the
training data rewards whatever the training optimised. The only comparable
number is a game score, and this workflow is the cheap way to get one without
occupying the machine at home for hours.

One engine binary plays both sides; only `EvalFile` changes between them. The
engine and the networks are release assets (a tag named by `release-tag` holds
`thorns-match.exe` and the `.nnue` files), since a public repository can download
its own release and the binary does not belong in the history. `challengers` is a
list of asset names, one job each, all measured against `reference`.

Games are played at a fixed node count, not on a clock: a shared runner has no
stable speed, while a fixed node count keeps both sides at the same depth however
busy the machine is. Openings come from the UHO book named in `book-url`, and
every opening is played twice with the colours swapped, so the pair carries one
opening and the error bar is computed over pairs (pentanomial), which is about
twice as tight as the same number of independent games.

Forty games at 20000 nodes took 65 seconds with two games at once on a loaded
laptop, so four at once on a runner puts 2000 games in the half-hour range and
the error bar around +/-10 Elo. The PGN and the JSON of each pairing are kept as
artifacts for a week; the summary job prints the table.

## Refreshing the code

The files are copied from the engine working tree, which is not the source of
truth for them beyond the next copy:

    ./scripts/refresh.sh ../Thorns-Training/nnue

Then commit, and keep the engine repository's copy and this one in step.
