# Revisiting the manual network

[Stage 2 notes and comparison](../docs/development-log.md) · [Undergraduate version](../original-version/)

The generator and training loop still use the original sampling rule, sigmoid layers and full-batch updates. This stage makes the names easier to follow and removes the machine-specific paths.

## Run from the repository root

With a Python 3 virtual environment active, run these commands in order.

```bash
python -m pip install -r requirements.txt
python edited-version/generate_data.py
python edited-version/neural_network.py
```

The [generator](generate_data.py) creates `edited-version/data/`. Running it again replaces `train.json` and `test.json` with a new random split. The [training script](neural_network.py) reads these files regardless of the working directory.

Each of ten learning rates gets 100 epochs. Close each training plot to continue if Matplotlib waits for input. The final plot shows test accuracy. Initial weights vary across runs and the classes can be highly imbalanced, so use this plot with care.
