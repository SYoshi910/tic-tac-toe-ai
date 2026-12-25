# Experiment 2B.4 — Supervised minimax

Run from the project root in PowerShell with the existing environment. No additional packages are required.

```powershell
.\.venv\Scripts\Activate.ps1
python -m experiment2b4.data
python -m unittest -v experiment2b4.test_supervised
python -m experiment2b4.train smoke runs/2b4-smoke
```

Use a new output directory for each run. The smoke command uses 32 training boards, one epoch, and the complete original comparison fixtures. Its results only check the pipeline.

## Full run

```powershell
python -m experiment2b4.train full runs/2b4-full --epochs 10 --learning-rate 0.1
```

Both models run together. The default seed is fixed at 42. An existing run directory is never overwritten. The progress estimate uses observed model update times plus average evaluation time. The last evaluation includes extra comparisons, so its duration can be longer. A nonfinite update stops the run with the model, epoch and board index. There is no automatic rate adjustment.

## Data and leakage controls

The generator reads the existing split through Experiment 2B. Only training and validation pools are used. Each board is relative to the player to move. The depth-first search records a position once per configuration, ends at any completed active line, and stops at seven marks. The two modes have the same terminal boards, so enumeration can be shared. The solver still respects which player wins.

| Set | Configurations | Decisions per configuration | Decision boards | Legal move labels |
|---|---:|---:|---:|---:|
| Training | 382 | 200 | 76,400 | 272,257 |
| Validation A | 382 familiar | 50 | 19,100 | 68,505 |
| Validation B | 60 unseen | 50 | 3,000 | 10,682 |

Before selecting any training boards, reserve Validation A across every familiar configuration. Give each candidate afterstate a base-3 key using its nine cells and nine rule bits. Use the smallest key among the eight simultaneous cell and rule transformations, keeping reverse mode fixed. Reject an entire training board if any move shares a reserved key. Equivalent decision boards are also excluded. Within-set repetitions of candidate inputs are retained so each sampled decision contributes exactly one update. The tests separately compare raw transformed arrays.

Local cache files are under experiment2b4/cache. The full.npz file holds decisions and cached minimax labels. Each decision row contains nine pre-move cells followed by the actual rules. Each corresponding target row contains nine outcomes in row-major order, with -2 at occupied cells. The sentinel never enters the loss. The full.json report includes per-configuration counts, generation seconds and checksums. Running the data command again audits and reuses this cache.

## Learning and measurement

The models use the same initialization seeds as 2B. For each epoch, one permutation determines the order for both models. For each board, all legal afterstates are scored together. Backpropagation starts with (prediction minus target) divided by the legal move count. The inherited manual SGD applies the complete gradient once. Only exact minimax labels supervise training.

Each run records epoch zero and every completed epoch.

- epoch_000/A.npz and B.npz contain the initialized networks. Later directories contain the learned weights and biases. Load with experiment2b4.network.Supervised.load(path).
- settings.json records data counts, hashes, generation time, overlap counts and hyperparameters.
- metrics.csv reports each model on training, validation_a and validation_b, for all, normal and reverse positions. Training seconds accumulate model update time. Online loss averages the pre-update decision losses for the epoch. Decision loss is the fixed-weight mean of half the per-board MSE. MSE weights every legal candidate equally. Accuracy percentages and mean regret weight each decision equally. Meaningful accuracy excludes all-tied positions. A blank means no eligible observations. Regret is 0, 1 or 2 per board. Fixed random priorities resolve network ties.
- original_2b/metrics.csv uses the original Benchmark class, seeds 42 and 43, 24 positions and four pairs of random-opponent games per configuration. Correct inputs are measured every epoch. The final epoch also includes shuffled and constant inputs. Compare correct-input rows with runs/2b-full/metrics.csv. The original benchmark uses its own per-configuration weighting.
- overlap.csv labels the original training fixtures by zero-based index. Candidate flags use E for an exact supervised input, S for a symmetry-only match, a dot for no match, and a dash for unavailable. Equivalent counts include exact matches. Flags refer to the actual rule inputs. The original training benchmark includes 5,434 positions with at least one shared candidate among 9,168 fixtures. Keep these rows for historical comparisons. Use Validation A for disjoint familiar-rule evaluation.

The final test pool remains locked. Dashboard work is deferred.
