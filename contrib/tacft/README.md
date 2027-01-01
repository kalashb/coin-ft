# Contributions to Yi's TacFT repo

Work meant for [c-y-i/TacFT](https://github.com/c-y-i/TacFT), kept here until each piece is opened as a PR.
Plan (decided 2026-12-31): **three separate PRs**, each a branch pushed straight to Yi's repo (we have push
access, no fork needed) and opened as a normal, ready-for-review PR against his `main`.

| # | PR | State |
|---|---|---|
| 1 | `tacft-coin-check` command | **Opened: https://github.com/c-y-i/TacFT/pull/1** (branch `coin-check` on Yi's repo). Still to do: one live "talking" run on the board. |
| 2 | Per-coin calibration | **On hold** (2026-12-31): accurate force numbers and calibration aren't needed yet; Yi's CFT24 model gives the right directions. If picked up later: the coin on Yi's board is coin A, so `coinA_full` applies. |
| 3 | Surface-tab channel layout, backed by the coin A grid data | **Only if needed.** First check at the board: in Yi's Surface tab, press each edge of the coin; if the spot on screen matches, skip this PR. If mirrored / rotated / swapped, fix his PROVISIONAL layout from `coinA_tweezers.json` (quadrants: 1,2,9 +x-y; 5,6,11 +x+y; 3,4,10 -x+y; 7,8,12 -x-y). |

Not going to Yi: the KitProg bridge and reader, the link check and the load-name detector (the demo uses
Yi's board and Yi's viewer, not the KitProg). The push/pull arrow changes and the Surface-tab channel layout
were considered and not chosen for now.

## PR 1: `tacft-coin-check`

`0001-Add-tacft-coin-check-report-whether-the-CoinFT-on-a-.patch` applies on Yi's commit `caa914d`
("Add CoinFT Surface tab to the viewer"). It adds:

- `host/tacft_host/coincheck.py`: decodes wire v3 frames and reports the CoinFT counters (samples, errors, restarts, powered) with a talking / silent verdict. Finds the board by USB VID `0xCAFE`.
- `main_coin_check` in `host/tacft_host/cli.py` and `tacft-coin-check` in `host/pyproject.toml`. Options: `--serial-port`, `--seconds`, `--replay file.bin`, `--json`. Exit code 0 talking, 1 silent / no CoinFT data, 2 no board.
- `host/tests/test_coin_check.py`: 5 tests (talking, silent with restarts, no trailer, split chunks, CLI exit codes and JSON).
- A "CoinFT Link Check" section in `docs/host-tools.md`.

Tested: the 5 new tests pass. Yi's full suite: 20 passed, 1 failed, and that one
(`test_g474_v1_fixture_presets_match_saved_connector_map`) fails only because it reads his separate
TacFT_PCB repo, which wasn't on the test machine. On hardware: the "no board found" path was checked (exit 2).
The same check logic (visualization/coinft_tacft_check.py) read the coin live on 2026-12-30/31: 3,008 samples
in 15 s, 0 errors. **The packaged command itself still needs one live run with the board plugged in.**

### Open it (from any computer with GitHub access)

```sh
git clone https://github.com/c-y-i/TacFT.git && cd TacFT
git checkout -b coin-check caa914d            # or current main, if the patch still applies
git am /path/to/coin-ft/contrib/tacft/0001-Add-tacft-coin-check-report-whether-the-CoinFT-on-a-.patch
python3 -m venv /tmp/tacft-venv && /tmp/tacft-venv/bin/pip install -e "host[dev]"
cd host && /tmp/tacft-venv/bin/python -m pytest -q tests/test_coin_check.py && cd ..
# at the board:  /tmp/tacft-venv/bin/tacft-coin-check      -> expect "result: COIN TALKING"
git push -u origin coin-check
gh pr create --repo c-y-i/TacFT --base main --head coin-check --fill
```

If Yi's `main` has moved on, rebase the branch onto it (`git rebase origin/main`) before pushing.

## PR 2: per-coin calibration (plan)

Record hand loads through Yi's board (his wire v3 frames, not the KitProg), fit a linear model, save it in
his linear calibration JSON format, and add automatic zero plus drift tracking for linear calibrations (his
`CoinCalibration` has neither; only his CFT24 model does). Our `coinft_sanity.py` / `coinft_sanity_fit.py`
do this for the KitProg and are the starting point.

The coin on Yi's board is **coin A** (the coin we calibrated), and his firmware passes the coin's 24 data bytes
through unchanged (`firmware/src/coin.h`: `latest[] = pending[]`), which his host reads as `<12H`, exactly as
our KitProg reader does. So the channel numbers match, and `hardware_configs/coinA_full_linear.json` (fitted
from `coinA_sanity`) applies to his board as is. `visualization/coinft_tacft_viewer.py --model` already converts
it to his linear JSON format (matrix / bias / baseline). First step: load it in his viewer with `--coin-cal`,
press Tare, and check press / pull / twist / shear read the right way. New hand loads through his board are
then a check of the model, not a requirement.

## PR 3: coin A data (plan)

Candidates: `data/grid_sessions/coinA_tweezers.json` (press spots; the evidence for the Surface-tab channel
layout), `data/grid_sessions/coinA_twist.json`, `data/sanity/coinA_sanity.json` (24 labelled hand loads),
`hardware_configs/coinA_full_linear.json`, and the drift findings (empty drift 0.02 counts/s; zero slid
110 counts in 5 min after hard hand loads), all recorded through the KitProg in our JSON format.

What they hold: each grid press and each sanity load is stored as a **summary** (the 12-channel change, noise
and drift for that load, with its label, grams and position), not as a time trace, so they cannot be replayed
in Yi's viewer. Only the two 5-minute tests in `coinA_sanity.json` (`long.empty`, `long.constant`) have traces
(0.1 s bins, about 2,970 points each). Those could become `.bin` replays with his `encode_frame` (about 7 MB
each) and are real drift data for testing his drift tracking.

Since coin A is the coin on Yi's board, this data is about his coin: the grid presses back up a measured
Surface-tab channel layout (his is marked PROVISIONAL), the sanity loads are labelled reference fingerprints for
the same coin, and the 5-minute traces are real drift data for it. It can go in with PR 2 or on its own.

## Bench state (2026-12-31)

- **Coin A** is wired to the TacFT405 Rev A0 board and streams at about 200 samples/s.
- The board needed a jumper from the **VCN pad to the 3V3 pad** (done with Yi); without it the coin supply stayed at 0.12 V. Full write-up: Notion page "Dec 30, 2026 — CoinFT on Yi's TacFT405 board: bring-up, debugging & fix", under the CoinFT page.
- Coin 3 has a loose joint (not fixed).
- Yi's viewer on the board, from `TacFT/host`:
  `PYTHONPATH=$PWD python -c "import sys; from tacft_host.cli import main_viewer; sys.exit(main_viewer())" --source serial --serial-port /dev/ttyACM0 --port 8090 --open`
