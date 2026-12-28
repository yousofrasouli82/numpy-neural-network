# Manual network · Stage 5

[Development log](../docs/development-log.md) · [Undergraduate version](../original-version/)

## Input coordinates

The [training script](neural_network.py) computes the mean and population standard deviation of each coordinate once, using only the training set. It subtracts the mean and divides by the standard deviation for each axis, then builds the same three-row input column for each point. Validation uses those same six numbers. Raw JSON files and labels stay unchanged.

If you already generated the four Stage 3 files, you can run the training script directly.

## Starting weights

Each layer draws standard normal weights and multiplies them by `sqrt(2 / (fan_in + fan_out))`. All biases start at zero. The four weight matrices and four bias vectors are still written out individually.

## Run from the repository root

With a Python 3 virtual environment active, run the following commands. If you used Stage 2, regenerate the data before training. Its old `test.json` file is no longer read.

```bash
python -m pip install -r requirements.txt
python edited-version/generate_data.py
python edited-version/inspect_labels.py edited-version/data/train.json edited-version/data/validation.json
python edited-version/inspect_labels.py edited-version/data/balanced_test.json edited-version/data/natural_test.json
python edited-version/neural_network.py
```

The [generator](generate_data.py) writes four files into `edited-version/data/` and overwrites those files on each run. The [label counter](inspect_labels.py) shows how often a fixed prediction of class 1 would be right.

| File | Points | Seed | Purpose |
| --- | ---: | ---: | --- |
| train.json | 10,000 | 20 | Learn from equal numbers above and below |
| validation.json | 2,000 | 21 | Compare learning rates on a balanced split |
| balanced_test.json | 2,000 | 22 | Reserve equal numbers of both classes for final evaluation |
| natural_test.json | 10,000 | 23 | Reserve a uniform sample of the original cube for final evaluation |

The [training script](neural_network.py) still performs 100 full-batch updates for each of ten rates. Close each training plot to continue if Matplotlib waits for input. The final plot now shows validation accuracy. The initial weights still vary between runs, so the curve cannot isolate the effect of learning rate yet.
