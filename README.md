# Tic-tac-toe AI

A learning project exploring random play, pattern rewards, and a neural network built with NumPy and manual backpropagation.

## Set up in PowerShell

The dependencies are pinned for Python 3.9. Run these commands from the repository root.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Play and inspect

| Command | What it does |
| --- | --- |
| `python ui.py` | Play locally or watch random agents |
| `python simulation.py 1000` | Simulate random games without graphics |
| `python pattern_agent.py play` | Play against Gen 1 using patterns.json |
| `python pattern_agent.py inspect` | Inspect the 27 learned patterns |
| `python neural_agent.py play gen2/checkpoint_100000.npz` | Play against Gen 2 |
| `python neural_agent.py inspect gen2/checkpoint_100000.npz` | View first-layer weights |
| `python -m experiment2b.play` | Explore configurable rules with two local players |

The saved Gen 2 checkpoints and metrics are in `gen2/`. To predict a move without training, use a row-major board with X = 1, O = -1, and empty = 0.

```powershell
python neural_agent.py move "[1,0,0,0,-1,0,0,0,0]" --player X
```

## Experiment 2B

Milestone 1 covers the game environment and rule explorer. The saved seed-42 split in `experiment2b/split.json` keeps rotations, reflections, and reverse variants together. It contains 382 training, 60 validation, and 68 held-out test configurations. Test gameplay is locked.

Run the technical tests with `python -m unittest test_neural_agent experiment2b.test_rules`.
