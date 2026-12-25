# Experiment 2C.1 | Generation and independent execution

Open Specialist-Lab.html in a modern browser. It works offline. The initial training configuration is 111111100. All rows, columns and the main diagonal count. The other diagonal is inactive. Seed 42 initializes the generator. No learning has occurred.

## Install alongside earlier experiments

Extract the archive into its own folder. To integrate into your existing project, copy only experiment2c into the project root beside experiment2b. The archive includes the minimal dependencies from SYoshi910/tic-tac-toe-ai at 9b61280 for standalone use. Do not replace your original rules or split. The Python commands need Python 3 and NumPy. Run from the project root.

    python -m experiment2c.generate B 111111100 player.npz
    python experiment2c/specialist.py player.npz "[0,0,0,0,0,0,0,0,0]"
    python -m unittest -v experiment2c.test_generation
    python -m experiment2c.build

Substitute C, D or E for B. Generation prints the four tensors. The build command recreates the offline HTML in the current folder using the local split. The browser evaluates the same generator matrices using JavaScript and can export new NPZ files. Small floating-point differences are expected. Its board numbers are 1–9, whereas Python uses indices 0–8.

## Test the separation

Copy just experiment2c/specialist.py and any one NPZ file into an empty folder. The samples folder includes one model per generator for 111111100. From the new folder run, for example:

    python specialist.py B.npz "[0,0,0,0,0,0,0,0,0]"

Provide boards from the moving player's perspective. +1 means you and -1 means your opponent. Only call the scorer for an ongoing game. It has no rule information to recognize terminal positions. A game engine must enforce the rules. The generator and lab reject test configurations before generation. The split lock is an experimental safeguard, not a security boundary.

## Read the code

Start with generate.py. Its last layer is linear so both positive and negative parameters can be emitted. Hidden weights use He initialization. The final layer uses separate output scales for hidden and output parameters. The randomly initialized scores have no calibrated interpretation. Read specialist.py next. The first 72 numbers are row-major input weights, then eight hidden biases, eight output weights and one output bias. No rule bits or generator weights enter the NPZ.

The tests check the split lock and game integration across all four generators. This milestone stops before optimization or test-set evaluation.
