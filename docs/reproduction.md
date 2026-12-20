# Reproduction guide

## Offline baseline

Run the [quick start](../README.md). The [fixture](../tactiq/demo.py) uses invented locations and a central delivery, two policies and a 3.2 s horizon. The JSON contains the complete persistent-marking graph, both player paths and both ball traces. Contact rings show recorded interactions. The public Studio is a lightweight timeline. The full private broadcast viewer, datasets and exact case inputs are excluded.

## Optional learning experiment

Use the learning extra in pyproject.toml for Torch 2.8.0. CPU is supported. For GPU installation select compatible wheels using the [PyTorch instructions](https://pytorch.org/get-started/locally/). Torch Geometric is only needed for the optional graph export method. It is unnecessary for Motion. The default test suite skips its symmetry test without Torch.

Acquire the licensed tracking and event records separately. The fixed-cohort [movement script](../scripts/movement.py) expects JSON Lines with one record per corner. Required fields are source (literal `Bassek et al. DFL`), match and players. Each player frame contains nodes keyed by persistent anonymous strings with xy (two centre-origin metres) and team (0 or 1). Omit missing nodes. Use at most 24 identities. Window index 25 is the estimated kick at 25 Hz. Retain 25 preceding frames and 100 following frames. [Alignment](../tactiq/setpiece/benchmark12.py) looks for a ball near a flag with a stationary period and sustained departure. This step uses future observations and cannot be claimed as live detection. Alignment and provider parsing require separate preparation. The public example cannot recreate the exact private cohort.

From the repository root with the package installed, run the following on an authorized prepared file.

```sh
python scripts/movement.py corners.jsonl
```

The fixed experiment uses 48 windows in seven match folds. Inputs at indices 16, 20, 24 use backward four-frame velocities. Targets at 34, 44, 54 are displacements from index 24. Require complete observations from 12 through 54 for scoring. This yields 1,049 player windows. Positions and velocities scale by 50 and 6. Fit 12 epochs with AdamW at 0.002, seed 131 plus sorted fold index. Average Euclidean error by player within corner, corner within match and then match. The paired bootstrap draws 3,000 samples of the seven match means. The difference at 1.2 s had a descriptive interval of roughly −3.07 to −0.045 cm. Shorter horizons included zero. This small sample and earlier exploration limit inference.

## Contacts and uncertainty

Use [queue13.py](../tactiq/setpiece/queue13.py) only to propose review intervals. For an authorized queue, run `python scripts/reviewer.py queue.json`. Open outputs/review.html locally. Provide a top-level queue list. Each entry needs match, id, release (frame), source, 126 frames of ID-to-XY dictionaries, parallel ball XY and z arrays and a candidates list (empty allowed). Save blind reviews before revealing suggestions. Candidate data is embedded in the local page, so this is a UI blind only. Two independent concordant reviews plus an observability check are required. No such labels were available.

A training-only median reduced 0.4 s travel error from 1.361 to 1.058 m relative to the launch grid. The seven-match bootstrap interval for the change included zero. Vertical rise error stayed near 0.59 m. On 47 future-selected candidate windows, a fitted response missed the 0.4 s endpoint by 4.827 m versus 4.752 m for staying still. No contact-model deployment followed. See [validation functions](../tactiq/setpiece/validation14.py).

## Simulation boundary

The retrospective grid crosses three target lanes, three heights and three durations with four initial states and nine policies. Initial spacing invalidated 198 attempts. Among 774 remaining trials, 324 had no touch, 378 had defense first and 72 attack first. Ten encounters remained unresolved. Integrated exposure counts uncovered goal-weighted threats and excess distance to zones over each path's duration. Earlier termination can lower this score. Representative exposure was 2.38 vs 1.49 with collective travel of 31.08 vs 40.55 m. The 0.8 m spacing check separately rejected 44 of 47 inferable professional starts. Initializations therefore need more work before transfer. Do not tune the model on the observed goal.

## Optional broadcast stack

The published core does not install broadcast dependencies. See the vision extra and pinned [Roboflow Sports source](https://github.com/roboflow/sports/tree/7ce6a2f7e062f1765e8a074e3efded5eaa39aa9b). Install that exact Sports revision independently after reviewing its requirements. The research environment used Torch 2.8.0 and torchvision 0.23.0, with optional accelerator support. Detector, keypoint and ball checkpoints must be supplied under their own terms. PnLCalib, TransNet and shot-classifier adapters also require separate upstream implementations or local checkpoints. No complete external vision installation or new broadcast evaluation is claimed by public CI.
