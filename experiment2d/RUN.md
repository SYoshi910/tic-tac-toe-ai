# Experiment 2D · Milestone 2 run guide

From the project root in PowerShell, use the existing environment. All commands stay local. The original cache must match the archived 2B.4 checksum. No test pool is loaded.

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest -v experiment2d.test_architecture experiment2d.test_training
python -m experiment2d.compare
python -m experiment2d.train smoke runs/2d-smoke
```

The comparison command replays both penalties against the same 56 original fixtures and rewrites penalty_comparison.csv. The smoke trainer performs four updates at epoch 1, then stops. Both penalty coefficients are zero in epoch 1. Use the comparison for late-coefficient probes.

## Launch when ready

```powershell
python -m experiment2d.train full runs/2d-log
```

For a separate squared-penalty control, choose a fresh directory.

```powershell
python -m experiment2d.train full runs/2d-squared --penalty squared
```

The default penalty is log. Add --folded on a fresh run to also evaluate folded survivors. The two primary modes always run. A full run uses the original initialization, seed 42, 30 epochs, SGD 0.03, and 1,528 batches of 50 boards per epoch. Each training rule contributes four shuffled batches. The global order is shuffled before drawing a log-uniform budget for each batch. The two penalty choices use the same RNG sequence. Every batch requires a single generator forward pass. There is no clipping, minimum width, budget repair, or retraining of a compact network.

## Recovery and evaluation

```powershell
python -m experiment2d.train resume runs/2d-log
python -m experiment2d.evaluate runs/2d-log/epoch_015/model.npz runs/2d-eval-15 --folded
python -m experiment2d.evaluate runs/2d-log/epoch_030/model.npz runs/2d-eval-30
python -m experiment2d.demo 111111100 89 --checkpoint runs/2d-log/epoch_030/model.npz --export my-player.npz --summary
python -I experiment2d/specialist.py my-player.npz "[0,0,0,0,0,0,0,0,0]"
```

Evaluation uses a new directory, defaults to comprehensive coverage and includes matched latency measurements. Use --monitor for the fixed subset or --skip-timing to omit timings. Epoch zero is the untrained baseline. A smoke checkpoint can be evaluated with the same command and its outputs are marked as smoke data.

Recovery checks the original settings, dataset hash and NumPy version. A rolling recovery.npz is atomically replaced every 250 updates and after the final batch. It includes pre-shuffle RNG state, cursor, accumulated logs, model arrays and timing. Resume reconstructs the same plan and skips completed updates. An interrupted epoch may repeat up to 250 updates or an evaluation. Published epoch directories include model.npz with the next epoch's RNG. Recovery prefers the newest completed epoch over an older rolling copy. Interrupted writes stay in unpublished .pending- folders. Do not run two writers on the same directory.

## Penalty comparison

The 32 original fixed probes use rule 111111100, eight budgets and four schedule stages. The other 24 probes reproduce the original random rule, budget and board selections. Every probe is an isolated update from seed 42. Raw budget losses have different scales. Compare their weighted gradients, prediction errors and actual architectures together.

| Probe set | Squared collapse | Log collapse | Squared mean gradient norm | Log mean gradient norm |
|---|---:|---:|---:|---:|
| Fixed | 10/32 | 0/32 | 133.7262 | 2.9996 |
| Random | 12/24 | 0/24 | 155.2107 | 1.5131 |

Budget 89 with epoch-30 coefficients and rule 111111100 gives the following results.

| Metric | Squared | Log |
|---|---:|---:|
| Prediction before | 0.379080 | 0.379080 |
| Budget before | 10083.582087 | 4.619241 |
| Total before | 1008.749784 | 0.853500 |
| Weighted prediction gradient | 2.756219 | 2.756219 |
| Weighted budget gradient | 707.123413 | 0.034717 |
| Weighted binary gradient | 0.000084 | 0.000084 |
| Combined gradient | 707.135528 | 2.756522 |
| Widths before | 53/65/68 | 53/65/68 |
| Widths after | 0/0/0 | 51/63/67 |
| Actual count after | 1 | 8142 |
| Prediction after | 0.354767 | 0.372661 |
| Budget after | 0 | 4.618811 |
| Total after | 0.354834 | 0.847038 |

The logarithmic penalty avoided collapse in this probe set but no log probe met its requested budget after one step. These are not curriculum training results.

## Reading reports

- training.csv records epoch means, maximum gradient and weight magnitude, and cumulative training and evaluation seconds. The ETA estimates update and monitoring work. Final exhaustive evaluation, timings and I/O can add time.
- Each epoch's updates.csv records raw losses, coefficients, gradient norms by layer and globally, requested budget, gate diagnostics and rule bits. Diagnostic columns are sampled at batch 1, every 100 batches and the final batch. The root gradients.csv combines these samples. The budget and binary raw norms remain visible even before their schedules activate. Weighted norms include lambda and beta. Norms do not add linearly. The calculation uses the Frobenius norm identity for an outer product, including each bias and all shared layers.
- metrics.csv separates monitoring and comprehensive results. A fixed seed-42 monitor uses eight paired training masks and four paired unseen masks, both modes, with all corresponding cached positions. The final epoch covers all 442 configurations and reports the same monitoring subset separately. Filter by scope before comparing epochs. The default standalone evaluator covers 76,400 training, 19,100 Validation A and 3,000 Validation B positions for each budget.
- per_config.csv records each split, requested budget, configuration and form. Soft predictions use continuous gates. Binary and folded predictions execute physically sliced arrays. MSE weights candidates, decision loss averages half the mean squared error per board, and meaningful accuracy excludes all-tied minimax labels. Regret is best minus chosen outcome. Tie priorities are identical to 2B.4. Accuracy drop is continuous minus converted accuracy in percentage points. Collapsed models stay in every aggregate.
- architectures.csv has one row per generated player. Widths, bytes, actual count, utilization and compliance always describe the physical binary network, including in soft performance rows. Soft compliance is separate. Utilization and relative violation are ratios. Fields ending in pct are percentages. Payload bytes count the eight float64 arrays. The constant score is recorded when a layer is empty.
- gates.npz follows architectures.csv row order. distributions.json includes exact architecture frequencies, width averages, shape counts, violation percentiles and equal-width gate histograms over [0,1] by budget, reverse mode and active line count. budget_response.csv counts adjacent size and accuracy decreases, distinct shapes and endpoint changes for each rule.
- comparison89.csv reports actual counts at most 89, coverage and conditional accuracy alongside the whole Validation B result. Its reference flag requires all 60 Validation B rules to fit, a non-smoke evaluation and meaningful accuracy above the archived 87.10106382978722%. A narrow compliant subset cannot qualify.
- timing.csv covers four fixed unseen rules in both modes and all eight budgets. It measures the physical compact network versus the epoch-10 supervised generalist B on matched afterstates. Inference uses the shared 2C.2 kernel with 20 warmups and seven blocks of 100 calls. Generation, compaction and their measured combination use three warmups and five blocks of five calls. Values are median microseconds per call. Break-even uses the combined cost divided by per-call savings, rounded up. Empty means no positive saving. Timings include no file I/O.

The authoritative files live inside each completed epoch directory. If Windows locks a combined CSV, a new CSV is written and its location printed. Close external editors to allow the standard summaries to refresh at the next checkpoint.
