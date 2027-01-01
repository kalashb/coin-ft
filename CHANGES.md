# Changes in this fork

What this fork adds to the original CoinFT repo, and what each piece does.
Most of it is for using **one CoinFT connected directly through a KitProg**
(USB-UART bridge, 1 Mbaud, packets `0x02 + 24 bytes + 0x03`), with no Teensy
and no reference sensor.

## Getting started

| File | What it does |
|---|---|
| `requirements.txt` | pip dependencies, as an alternative to the conda environment files. |
| `run.sh` | Runs any script with the repo's `.venv` Python and serial-port (`dialout`) access, with nothing to activate first. Example: `./run.sh visualization/coinft_scale.py` |

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`

## New scripts (`visualization/`)

Every script lists its options and usage at the top of the file. Most take
`--port` (by default the KitProg is found automatically). Several also have
`--fake`, which makes up data so you can check the window without hardware.

### Checking the hardware

| Script | What it does |
|---|---|
| `coinft_link_check.py` | Prints good packets, junk bytes and OK / GARBLED / SILENT once a second. Keeps running so you can wiggle wires and find a bad connection. |
| `coinft_axis_check.py` | Guided "does the sensor respond?" test: zeros, then prompts a press or push for each axis and reports which raw channels moved above their noise. `--free` gives a live view only. |
| `run_original_visualizer.py` | Runs the repo's `visualize_coinfts.py` on a KitProg. It swaps in only the port settings and the packet reader, and leaves the model, zeroing and plots alone. |

### Live views

| Script | What it does |
|---|---|
| `coinft_surface.py` | Live 3D surface of the 12 raw channels, like the lab's MATLAB "Live View". No calibration needed. `--mount bare` or `finger`. `--map` finds which channel sits where by having you press at known spots. |
| `coinft_arrows.py` | Live 3D arrows for force, shear and twist on a model of the coin. Press `r` to record to CSV and `z` to re-zero. With the default CFT24 model the arrows show direction only (the window says UNCALIBRATED). `--coin coinA` is the demo: that coin's full model, Yi's back end (the default when `~/Desktop/TacFT` exists), the live load name and a panel of the paper's detection modes (press, pull, twist both ways, shear ±x/±y) that lights up the one seen. The total-force arrow points up for a pull and leans the way the coin is slid. `--backend ours` switches to our zeroing. |
| `coinft_modes.py` | Names the load live: PRESS, PULL, TWIST CW/CCW, SHEAR ±x/±y, TILT, or LOAD (unclear). A press anywhere is a mix of a straight press (sanity-check centre presses) and two tilts (a grid session, `--grid`); whatever pressing can't explain is matched against the coin's twist and shear recordings. Press vs pull is the sign of the straight part (channels up or down), so no pull recording is needed. Run it alone to check the labels on saved loads (sanity, grid, twist sessions); `coinft_arrows.py --modes <session> --modes-grid <grid>` shows the label in the window. |
| `coinft_tacft_viewer.py` | Shows the KitProg coin in Yi's TacFT browser viewer, unchanged: packs each coin sample into his wire v3 frame (his own encoder; empty tactile map) on a virtual serial port and starts his viewer on it. His settle, zero and drift tracking run as on his board. `--model coinA_full` gives his viewer our coin's fit (then press Tare All; his linear calibration has no auto zero or drift tracking). `--fake` replays coin A's recorded loads. |
| `coinft_tacft_check.py` | For a coin wired to Yi's TacFT405 board: opens the board's port (turns the coin on), decodes his frames with his decoder, and prints CoinFT samples / errors / starts and COIN IS TALKING or coin silent. Finds the board by its USB ID, so it can't be confused with the KitProg. |
| `coinft_yi.py` | Runs Yi's TacFT CoinFT code (github.com/c-y-i/TacFT, `CoinMLPCalibration`: 1000-sample wait, 100-sample zero, CFT24 model, drift tracking) unchanged on our KitProg stream, imported from a checkout at `~/Desktop/TacFT`. Used by `coinft_arrows.py --backend yi`; alone it prints his numbers. |
| `coinft_demo.py` | Fingertip demo: how hard, where and which way. `--collect` calibrates it with known weights only, and `--fit` refits from saved data. |

### Measuring and calibrating

| Script | What it does |
|---|---|
| `coinft_scale.py` | Uses the coin as a scale. `--collect` records known weights and fits a weight model for this sensor from its raw channels. `--fit` refits without hardware. |
| `coinft_quick_factor.py` | Quick check: one known weight, 5 placements, about 2 minutes. Gives a single push-down factor per unit so units can be compared. Works over a KitProg or the Teensy. |
| `coinft_repeat_test.py` | Repeatability test: place and remove the same weight N times. Draws one candlestick per placement, showing creep while loaded and scatter between placements. |
| `coinft_grid_session.py` | Guided presses at each grid point, repeated: with a known weight (`--grams`), or with tweezers at an unknown force (leave out `--grams`; each press is then compared by its pattern, not its size). Saves after every press, so a session can be stopped and resumed. `--analyze` makes the figures. |
| `coinft_grid_fit.py` | Fits a coin's own model from grid sessions: the push and where it lands (Fz, Mx, My), using the channel groups. Tests each point with a model that never saw it, and compares with the generic CFT24 model. Twist (Mz) is added from a twist session (`--twist-session`). Shear stays uncalibrated. Force is relative unless a known-weight session is given (`--scale-session`). Writes `hardware_configs/<name>_linear.json`, which `coinft_arrows.py --model <name>` loads. |
| `coinft_sanity.py` | Guided full sanity check, then a pass/fail page. Covers: press, pull, twist both ways, shear ±x/±y, magnitude (50/100/150 g, firm > light), 5 min empty (drift, false readings with and without the live views' zero tracking), 5 min constant 100 g (creep, nothing showing elsewhere). Judges raw channel patterns, so it works before pull and shear are calibrated. Redo on drift, resumable, `--only` for single checks, `--quick` for a ~5 min try-out (1 repeat, 1 level, 30 s recordings). The empty recording is judged against its own first 2 s (the offset built up before it is reported separately); the constant load takes empty readings right before and after, so drift is removed before measuring creep. Saves `data/sanity/<session>.json` and `.html`. |
| `coinft_sanity_fit.py` | Sanity check -> arrow view. Fits a full model from a sanity session plus the tweezer grid: push in newtons (from the press weights), press point (grid), shear Fx/Fy (newtons if hung weights, else relative: 1 = firm hand shear), twist (relative). Hand pulls are tested, not fitted; hung-weight pulls are fitted. Prints a held-out table of what every load type reads on Fx, Fy, Fz, Mz. Writes `hardware_configs/<name>_linear.json`; `coinft_arrows.py --model <name>` shows shear on its own scale when it is relative. |
| `coinft_grid_html.py` | Turns a saved grid session into an interactive HTML page: a big coin with a 12-channel bar chart per repeat at every pressed point, channels that move together coloured as groups, plus one map per channel. With `--twist-session` it also shows the held-out tests of the coin's own fit and the twist test. Output: `data/grid_sessions/<session>.html`. |

Every measurement is **empty → load → empty**, and the load is compared with
the average of the two empty readings, so slow drift cancels out.

## New data files (`hardware_configs/`)

| File | What it is |
|---|---|
| `CoinFT_grid_points.json` | The press grid used by `coinft_grid_session.py`: points in mm from the centre of the disc, with +x and +y toward the `x` and `y` marked on the sensor. |
| `CFT24_scale_data.json` | Weight placements recorded by `coinft_scale.py --collect` (raw channel changes for each known weight). |
| `CFT24_scale_raw.json` | The weight model fitted from that data (linear in the 12 raw channels). This is what `coinft_scale.py` and `coinft_repeat_test.py` use by default. |
| `CFT24_scale.json` | Older one-weight correction factor on the generic model's Fz (`--quick-cal`). Used only if `CFT24_scale_raw.json` is missing. |
| `coinA_linear.json` | Coin A's own model from `coinft_grid_fit.py` (tweezer session): press point within 0.7 mm median on held-out points (generic CFT24: 17 mm). Twist (Mz) added from a 10-twist session: 10/10 held-out twists read the right direction, and presses read as almost no twist. Force and twist sizes are relative; shear is not calibrated. |
| `finger_finger_data.json` | Calibration placements from `coinft_demo.py --collect` for the finger setup. |
| `finger_finger_data_old_tilt_format.json` | One placement saved by an earlier version of `coinft_demo.py`. Kept for reference; the current code doesn't use it. |

**Note:** the files named `CFT24_*` came from **our** coin. The generic
`CFT24` model in the original repo was made for the lab's own CFT24 unit, so
its force and torque values are only approximate on ours.

Recordings and figures go to `data/`, which git ignores, except the grid and twist session files in `data/grid_sessions/*.json` (`coinA_tweezers.json`, `coinA_twist.json`). Those are kept so models and pages can be rebuilt anywhere.

## Drift and zeroing (fixed in the shared reader)

Right after it starts streaming, a CoinFT's channels all drift upward together: fast in the first
seconds, then about 0.3 counts/s even with nothing touching it. Taring once at the very start locks
onto a moving baseline, so the views showed a steady "press" across the whole coin with no load.
The original `visualize_coinfts.py` has the same problem (it tares on its first samples and never
updates the zero); it is left unchanged here.

The shared reader in `coinft_axis_check.py` (used by every script in this fork) now:

- waits 1,000 samples (about 5 s) before taring, so the start-up jump is over;
- in the **live views** (`coinft_arrows.py`, `coinft_surface.py`, `coinft_axis_check.py`), lets the zero
  follow slow drift (20 s time constant), but only while the reading is small and steady, so a press
  is not absorbed. A slow drift of 0.3 counts/s then sits about 6 counts per channel above zero;
  press z (hands off) to re-zero exactly.

The **measurement scripts** (grid and twist sessions, scale, repeat test) do not track the zero: they
already cancel drift by averaging the empty readings before and after each press.

## Changes to the original files

These only add operator prompts. Readings and calculations are unchanged.

| File | Change |
|---|---|
| `visualization/visualize_coinfts.py` | Prints **HANDS OFF** while zeroing and **APPLY LOAD NOW** when it's done. |
| `visualization/visualize_coinft_with_reference_sensor.py` | Same prompts, plus a plot title that is red while zeroing and turns green when you can load. The 1500-sample zero count is now a named constant. |
| `calibration/coinft_data_collection.py` | Prompts for each stage: hands off, apply load (with a countdown), stop. It now waits until the zero samples have arrived before asking for load, and warns if too few arrived. |
| `.gitignore` | Also ignores `*.html` (local notes), except the pages in `docs/` listed below. |

## Shared pages (`docs/`)

Open these in a browser; they need no internet.

| File | What it is |
|---|---|
| `docs/arrow_view_plan.html` | The plan for `coinft_arrows.py`. |
| `docs/coinA_tweezers_grid.html` | Coin A results, made by `coinft_grid_html.py coinA_tweezers --twist-session coinA_twist`: the 13-point tweezer session (3 presses each), the press-point test of coin A's own fit (0.74 mm median on unseen points vs 16.7 mm for CFT24), and the twist test (10/10 directions right). |

## Contributions to Yi's TacFT repo (`contrib/tacft/`)

Patches and plans for PRs to github.com/c-y-i/TacFT, with how to open them. See `contrib/tacft/README.md`.
