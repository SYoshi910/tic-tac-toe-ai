# Experiment 2B · Milestone 2

Run from the project root in PowerShell. Each new run requires a fresh directory.

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest experiment2b.test_training
python -m experiment2b.train smoke runs/2b-smoke --seed 42
```

The smoke command runs 20 games per model with measurements every five games and checkpoints every ten. It uses the first 20 steps of the full exploration schedule. The values are for checking the pipeline only.

## Full run and recovery

Start a full run only when ready.

```powershell
python -m experiment2b.train full runs/2b-full --seed 42
```

After interruption, use the same environment and source version.

```powershell
python -m experiment2b.train resume runs/2b-full
```

Recovery reads the most recent complete checkpoint, restores the CSV through that step and replays any later work. Checkpoints are published only when both models and run state have been saved. The initial checkpoint follows the baselines. A run interrupted before that point needs a fresh directory.

## Training

Both models get 200,000 games each. One shared schedule samples training configurations uniformly with replacement and shuffles exactly 100,000 assignments per side. The seed reconstructs this schedule on resume. The settings record a checksum of the existing split and the NumPy version. Test configurations are excluded from both pools.

Model A uses 18 → 32 → 16 → 1 and B uses 18 → 64 → 32 → 16 → 1. Independent initializations use He weights and zero biases. The models use Gen 2's ReLU hidden layers, linear output, manual backpropagation and single-state SGD. Each afterstate contains nine board values relative to the acting player followed by the nine actual rule bits.

Exploration follows linear segments through (0, 1), (150000, .5), (180000, .2), (198000, .05), (200000, .05). The game index starts at zero. After each game, update the last agent afterstate first and work backward with targets reward × 0.8^k. The learning rate stays at 0.1. A nonfinite calculation stops the run. The script never adjusts hyperparameters automatically.

## Measuring generalization

Game zero records a uniform random policy and both untrained models. Both trained policies are measured every 5,000 games. Evaluation has independent, deterministic fixtures. It uses greedy inference, fixed random tie priorities, and no network updates.

- Accuracy uses 24 positions per configuration. Sample a random move prefix of length 0 through 7 and reject terminal boards. This samples reachable play histories and can repeat positions. If the first 23 positions have no meaningful choice, resample the last until there is one.
- The cached minimax solver scores every legal move under the true rules. Any best outcome counts as correct. Meaningful positions have at least two distinct move outcomes. The solver has no role in training.
- Compute both accuracy rates per configuration first and then average across configurations. Gaps are training minus validation in percentage points. Rows cover all games, normal only and reverse only.
- Win, draw and loss percentages use eight games per configuration, four per side. Fixed random priorities per game and ply select uniformly among the remaining legal moves for the opponent. Different model choices can lead to different subsequent boards. The separate accuracy benchmark uses exactly identical positions.
- At the final step, each model sees correct inputs, a fixed permutation with no configuration mapped to itself within each dataset, and the lexicographically first training configuration as a constant. Only the final nine network inputs change. All labels and game outcomes still follow the actual rules.

## Files and timing

- settings.json records the run parameters.
- metrics.csv contains one row per model, game count, input condition, dataset and mode. Training loss is the mean half-squared error over updates since the preceding measurement. Loss, training seconds, weight maximum and gaps repeat across related rows. Avoid summing repeated values.
- checkpoint_020000 through checkpoint_200000 contain A.npz, B.npz and state.json. The latter stores RNG states, progress, elapsed times and metrics. Use Network.load from experiment2b.network for either model file.
- training_seconds measures cumulative per-model gameplay and updates. The progress clock includes periodic evaluations, excludes initial fixture preparation and baselines, and excludes downtime. ETA is approximate, especially before the first evaluation and during the extra final comparisons.

## Milestone 3 dashboard

Run this in a second PowerShell window from the project root after settings.json exists.

```powershell
.\.venv\Scripts\python.exe -m experiment2b.dashboard runs/2b-full
```

Open http://127.0.0.1:8765/ locally. Use --port 8766 if needed. Stop a foreground server with Ctrl+C. No extra dependencies are required.

The browser checks the run every three seconds. Curves reflect completed evaluations. Play uses complete checkpoint pairs only. Latest on new round keeps an active round on its selected checkpoint. Switching model or checkpoint manually keeps the board for comparison. Inspect both sides lets you choose any legal move or step through the model's choices. The server rejects held-out configurations before inference.

If another Windows program blocks replacement of metrics.csv, the trainer retries and then saves a timestamped or uniquely named fallback CSV. The dashboard reads the newest published CSV. The next successful write restores the complete history in metrics.csv. Checkpoint recovery still uses state.json.

Run dashboard tests with python -m unittest experiment2b.test_dashboard.
