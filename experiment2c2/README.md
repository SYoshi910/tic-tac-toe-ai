# Experiment 2C.2 | End-to-end hypernetworks

Run in PowerShell from the repository root. Use the original environment and a fresh directory per run.

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest -v experiment2c2.test_pipeline experiment2c.test_generation
python -m experiment2c2.train smoke runs/2c2-smoke
python -m experiment2c2.results runs/2c2-smoke
```

Smoke uses four batches per generator for one epoch and runs the real evaluations. It does not estimate full training performance. The tests use a few batches to check exact epoch-boundary recovery.

## Launch manually

```powershell
python -m experiment2c2.train full runs/2c2-full --learning-rate 0.03 --epochs 30 --batch-size 50 --seed 42
```

The trainer requires the original local experiment2b4/cache/full.npz, which is excluded from Git. It checks the cache and experiment2b/split.json against runs/2b4-full/settings.json before use. On another machine, copy the original NPZ. A missing or altered file stops the run. There is no generator for new splits or data here.

The trainer publishes epoch_0000 before training. Subsequent directories become visible only after all four models and the run state are written. On interruption, use the same checkout and environment:

```powershell
python -m experiment2c2.train resume runs/2c2-full
```

Resume restores the last completed epoch, including order RNG, weights, elapsed training times and best selections. Work within an unfinished epoch is repeated. No other mutable training randomness or optimizer state is needed. A nonfinite calculation stops the run. Resume keeps the same learning rate, so a deterministic failure may recur. Use a new directory for any deliberately changed settings.

## Read results and export

```powershell
python -m experiment2c2.results runs/2c2-full
python -m experiment2c2.results runs/2c2-full --epoch 5 --mode reverse
python -m experiment2c2.results runs/2c2-full --export C 111111100 player.npz --best
python -I experiment2c/specialist.py player.npz "[0,0,0,0,0,0,0,0,0]"
```

Export selects final by default. Select --best or --epoch N instead if desired. Use a new output filename. Only the four tensors for the 89-parameter player are exported. The portable specialist scores afterstates without the rules, generator, dataset, or checkpoints. As in 2C.1, an external game engine enforces legality and termination.

## Method

- data.py keeps the exact 76,400 training decisions, 19,100 Validation A decisions and 3,000 Validation B decisions. It reuses the archived evaluation tie priorities even if the training seed changes. The final test pool is excluded.
- The 2C.1 initializations for B, C, D and E use the chosen seed. One RNG shuffles 200 board indices per training configuration, chunks them and shuffles the combined list once per epoch. All models consume the same order. Non-divisor batch sizes retain the short last batch of each configuration.
- model.py computes one specialist for the entire batch. For board j with N_j moves in a batch of B boards, each prediction derivative is (prediction - target) / (B * N_j). Sum the weighted contributions to W1, b1, W2 and b2. Flattening in that order yields the derivative of the loss with respect to the hypernetwork's 89 linear outputs. Propagate it back through the hidden ReLUs, then apply plain SGD only to generator parameters.
- evaluation.py generates one frozen player per allowed configuration per architecture and evaluation, reusing it across datasets. The unchanged 2B.4 Decisions.measure computes candidate MSE, board-averaged half-squared loss, optimal and meaningful accuracy percentages, and mean regret. The original 2B correct-rule benchmark also runs with its original fixtures and random opponents. Its training fixtures can overlap supervised inputs as documented in 2B.4.

## Outputs

- metrics.csv contains supervised fixture results by epoch, model, split and mode. original_2b.csv contains correct-rule game and decision benchmarks. If a CSV is locked, the epoch JSON remains authoritative.
- Every epoch contains B.npz through E.npz, state.json with the RNG and batch-order fingerprint, and metrics.json with measurements and diagnostics. Training seconds count per-model update time. Elapsed time and ETA also include joint monitoring and periodic evaluations, excluding initial fixture preparation and the final timing study.
- Diagnostics include gradient L2 norms (weights and biases jointly per layer), parameter distributions, maximum weights, ReLU zero fractions and the fraction of units never activated. Generated distributions cover the 442 allowed configurations. Specialist activity is tracked by hidden slot. Inactive slots need not represent the same feature across rules.
- best/selection.json identifies the earliest highest Validation B meaningful accuracy across both modes, including epoch zero. best/ and final/ store separate models. Validation B is used for model selection, so the best score is selection-biased. Compare final models for a fixed-epoch comparison. The final test remains locked.
- latency.json reports the final generators on four fixed Validation B rules, two per mode. Each timing uses 20 warm-ups and the median of seven blocks of 100 calls. Execution uses the same NumPy kernel and identical candidate boards, in batches of one and 50. The archived epoch-10 supervised B also receives its nine rule inputs. Inputs are prepared before timing. Generation includes rule validation and constructing the player. Break-even calls = ceiling(generation time / time saved per inference call), or null if there is no saving. Multiply by batch size for afterstates. These local measurements depend on hardware and concurrent load.

## Live specialist game

Run `python -m experiment2c2.play` from the project root. The default run is runs/2c2-full. For a different completed run, add `--run runs/your-run`.

The highest Validation B meaningful-accuracy checkpoint opens by default. Select B, C, D or E and Best or Final. You can play either side. Every permitted rule change clears the board, cancels pending moves, and generates a fresh specialist. Restart round keeps the current specialist. Invalid and held-out configurations disable play and generation.

Each grid row shows a hidden unit's nine input weights, bias and output weight. Hover for numeric values. The output bias appears below. More intense shades indicate greater magnitudes up to 1. Generation time is a single live measurement in microseconds. The game uses the standalone specialist for moves without any training or minimax.
