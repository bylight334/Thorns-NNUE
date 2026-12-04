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
    nnue/requirements.txt   torch, numpy, python-chess, zstandard

## Rates

Measured on a laptop with two cores busy and eight threads already in use by an
SPRT, so both numbers are on the low side rather than the high side:

- `train.py`, 2 threads, CPU: **6.3k positions/s** (196,312 positions in 31 s).
  The runner has four cores to itself, so expect a few times that.
- `gen_data.py`, depth 8: **70 positions/s** (150 positions in 2.2 s).

For scale: a 5M-position epoch is minutes, the full 40M dataset is around half
an hour of training, and a 250,000-position datagen shard is about an hour.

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

Artifact storage is the constraint, not the minutes: the Free plan holds 500 MB for
the whole account. A 250,000-position shard is about 15 MB, so twenty of them fit
and a 1M-position shard does not. Lower `retention-days` or move the shards to a
release of this repository if you need more.

### Train

`data-urls` takes space-separated URLs of `.bin` files, downloaded into the job.
The job trains on CPU, and the six-hour cap is the limit that bites: `train.py`
writes `out/thorns_last.pt` after every epoch, so a run longer than that is a
chain of jobs, each starting with `init-url` pointing at the previous one's
`_last.pt`. The last job's `.nnue` is the network to test.

## Refreshing the code

The files are copied from the engine working tree, which is not the source of
truth for them beyond the next copy:

    ./scripts/refresh.sh ../Thorns-Training/nnue

Then commit, and keep the engine repository's copy and this one in step.
