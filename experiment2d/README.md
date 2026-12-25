# Experiment 2D — Budget-conditioned specialist generation

Milestone 2 includes the trainer, checkpoint evaluator and timing tools. See [RUN.md](RUN.md) for commands, recovery and report definitions. No dashboard is included. The archived Milestone 1 smoke report used the squared penalty. New runs default to the logarithmic penalty.

## Try the untrained generator

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m experiment2d.demo 111111100 89
python -m experiment2d.demo 111111100 500 --index 3 --epoch 6 --folded --summary
python -m experiment2d.demo 111111100 89 --export untrained-player.npz
python -I experiment2d/specialist.py untrained-player.npz "[0,0,0,0,0,0,0,0,0]"
```

Rule digits select the top, middle and bottom rows, left, middle and right columns, main diagonal, anti-diagonal and reverse mode. Only rules in the checksum-verified local 2B.4 cache are accepted. No split generation, new labels, test fixtures or new sampling assignments are needed. The demo uses one cached decision with labels from its original partition. For a familiar mask this is training data. For an unseen approved mask it is Validation B. Move indices are 0 to 8. The agent is +1.

The first command prints every gate. Use --summary to shorten it. The --epoch option only changes the penalty coefficients. No learning occurs in the demo. The default export uses binary gates; --folded exports the secondary diagnostic. Choose a new filename each time. Only specialist.py, NumPy and the NPZ are needed to score an ongoing board. As with 2C.1, the independent scorer cannot check terminal rules because it has no rule inputs.

## Mathematics

The shared trunk has 10,784 parameters. The linear head has 34,433 x 129 = 4,441,857. The sigmoid head has 384 x 129 = 49,536. Their sum is 4,502,177. The tenth input is ln(B/50)/ln(100). Inputs outside [50, 5000] are rejected rather than clipped.

The shared ReLU layers start with independent normal weights of variance 2/fan-in and zero biases. He initialization approximately preserves the second moment. The binary rule inputs and normalized log budget have a combined second moment near 0.5 for a representative mix of configurations. This is a scaling assumption, not a guarantee for any particular rule.

For a desired generated weight RMS s and trunk output width n, initialize the corresponding head row with standard deviation s/sqrt(0.5 n). Use s = sqrt(2/fan-in) for specialist hidden matrices and sqrt(1/fan-in) for its linear output. The parameter head emits W1, b1, W2, b2, W3, b3, W4, b4 in row-major order. Generated biases start at zero through trainable zero rows. Both head offsets start at zero. There is no compensation for the attenuation from gating. Architecture row scales target logit RMS 0.05, roughly 0.0125 gate standard deviation near 0.5. The stable sigmoid evaluates only nonpositive exponents.

For each afterstate of decision j, the prediction derivative is (prediction - target)/(number of boards times number of legal moves for j). Each layer produces two paths through h = g times ReLU(z). The gate path sums upstream times ReLU(z) across examples. The affine path multiplies upstream by g and the ReLU indicator.

Soft width derivatives of the count are (10+b, a+c+1, b+2). Each gate in a layer contributes one to its width. For P above B, log1p((P-B)/B) equals ln(P/B), so the budget gradient is lambda times the width derivative divided by P. With --penalty squared the multiplier is 2 lambda times relative excess divided by B. Both use zero at and below budget. The binary path contributes beta times (1-2g)/384. Add these to the predictive gate derivative before multiplying by g(1-g). The reshaped specialist weight and bias gradients feed the linear head directly. The two trunk gradients add before propagating through the shared layers. Only the generator can be updated.

Binary export keeps g >= 0.5 and discards the gate magnitudes. Folded export keeps the same neurons and scales their outgoing columns by their original gates. Both copy the reduced matrices and biases. No budget repair, minimum width, top-k selection, retraining or masking at independent inference time. An empty layer severs all input paths. Later biases can still produce a nonzero, board-independent prediction. The reported count includes every stored scalar, even when disconnected.

## Verification and benchmark

```powershell
python -m unittest -v experiment2d.test_architecture
python -m experiment2d.smoke --report my-2d-probes.json
```

The finite-difference check uses a 10 → 5 → 6 → 7 trunk and three width-6 specialist layers, with varied legal move counts, an active budget penalty and preactivations away from zero. It isolates the three partial gradients by solving the coefficient system for epochs 1, 15 and 30. The reference objective independently splits prediction errors by decision.

The saved Milestone 1 smoke_report.json records measurements after two warmups, with 24 timed log-uniform probes on training masks and 32 fixed stress cases. Each probe starts fresh at seed 42 with 50 boards. A disposable SGD update at 0.03 is followed by an untimed second forward pass to diagnose changes. Probes never share learned parameters. No checkpoint is produced. The stress grid applies coefficients from epochs 1, 6, 15 and 30 directly to initial weights. The following historical results used the squared penalty.

The local mean was 17.29 ms per forward/backward pass plus norm logging and SGD. At 45,840 updates, this projects to 13.2 minutes of update work only. Process peak working set was 135.5 MiB. These values exclude full evaluation, checkpoint I/O and the future trainer's data structures. The large dense parameter head dominates memory traffic. If storing epoch zero and 30 full float64 weight snapshots, allow about 1.04 GiB before other outputs.

No NaNs or infinities appeared. On 111111100 and budget 50 the late coefficients caused a global gradient norm near 2,247.5 and a one-parameter constant binary network after one update. At budget 500 the late coefficients also collapsed all three layers even though the post-step soft count exceeded 7,000. A small total loss or an under-budget compact count alone cannot establish useful behavior. Record collapse and gate saturation alongside accuracy. Any changes to learning rate, loss or schedules should be explicit separate experiments.
