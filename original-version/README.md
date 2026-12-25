# Original undergraduate implementation

[Back to the project](../README.md) · [Technical report](../docs/undergraduate-project.md)

I wrote these two scripts as an undergraduate to see the chain rule at work. I chose a surface whose equation I knew so that I could generate labeled examples myself and check the network's predictions against the geometry.

- [Data generator](nerual%20network%20generate%20data.py) draws points in three dimensions and assigns a label using the surface equation.
- [Training script](nerual%20network%20final.py) processes one point at a time. It accumulates changes over a full epoch before updating the weights and biases.

## What I kept

The filenames still use my original spelling, `nerual`. The generator is unchanged. When revisiting the training script, I corrected two missing transposes and one use of a hidden-layer error signal where the source activation belonged. The [line-by-line notes](../docs/undergraduate-project.md#three-corrections) explain why these mistakes could pass a shape check.

To trace a single connection, start at [line 108](nerual%20network%20final.py#L108). The outer product combines the third hidden layer’s error signal with the second layer’s activations. Follow that matrix to [lines 132 and 137](nerual%20network%20final.py#L130-L138) to see how the average change reaches the weights.

## Run locally

From the repository root, with a Python 3 virtual environment active, run the following commands.

```bash
python -m pip install -r requirements.txt
cd original-version
mkdir data
```

**Set the file paths before running.** The archived scripts retain my original absolute Windows paths. In your working copy, replace the four absolute paths with the relative paths below. Run both scripts from this directory. The generator overwrites the files.

| File path | Generator line | Training line |
| --- | --- | --- |
| `data/data_for_nerual_network_train2.json` | 39 | 11 |
| `data/data_for_nerual_network_test2.json` | 44 | 14 |

```bash
python "nerual network generate data.py"
python "nerual network final.py"
```

The generator draws fresh samples each run. Training makes ten million sample visits across ten runs. Close each Matplotlib plot to continue if your backend blocks. The last figure compares test accuracy across learning rates. See the [interpretation notes](../docs/undergraduate-project.md#reading-the-plots) before drawing conclusions from that curve.
