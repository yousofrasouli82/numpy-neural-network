# A neural network by hand in NumPy

I built this project during my undergraduate studies to understand **how a neural network learns, one weight at a time**. I wanted to follow a prediction error from the output neuron back to a single connection in the first hidden layer, then see how that connection changes after a full pass through the training data.

I wrote the data generator, forward pass, sigmoid derivatives, backpropagation and gradient descent loop myself. NumPy provides array operations and Matplotlib draws the curves. Every layer and every parameter update is explicit in the Python source.

**[Read the training loop](nerual%20network%20final.py#L72-L144)** · [Explore the generator](nerual%20network%20generate%20data.py) · [Read the project report](docs/report.md)

## The problem

Given three coordinates, predict whether the point lies above or below a curved surface.

$$z = 8 - (x-3)^2 - (y-5)^2$$

Only the generator knows the equation. The network receives the raw coordinates and a binary target during training.

```text
Input          Hidden 1       Hidden 2       Hidden 3       Output
(x, y, z)  →  10 sigmoid  →  10 sigmoid  →  10 sigmoid  →  1 sigmoid
              40 params      110 params     110 params     11 params
```

## Where to see the manual work

| In the original script | What to look for |
| --- | --- |
| [Forward pass](nerual%20network%20final.py#L72-L96) | Each point becomes a column vector. Four matrix products produce a prediction. |
| [Backward pass](nerual%20network%20final.py#L98-L104) | The chain rule carries the error back through all three hidden layers. |
| [Weight and bias updates](nerual%20network%20final.py#L106-L120) | Each connection pairs a source activation with a destination error signal. |
| [Full-batch step](nerual%20network%20final.py#L122-L144) | After 10,000 examples, the script averages the accumulated changes and updates all 271 parameters. |

## Returning to the project

After some time away, I am revisiting this work. I wanted to keep the undergraduate code recognizable, including its original filenames, variable names, per-sample loops and plots. The generator is unchanged. The training script has **three corrections** to the backward pass, documented in the [report](docs/report.md#three-corrections).

This is the starting point for future work. I want to keep the learning algorithm visible in the code as I make changes. For now, this repository contains just the manual implementation. One question worth revisiting is how to tell whether the network learned both sides of the surface when almost every point belongs to the same class.

## Run locally

Use Python 3 in a virtual environment from the repository root.

```bash
python -m pip install -r requirements.txt
```

**Set the file paths before running.** The archived scripts retain my original absolute Windows paths. In your working copy, create an empty `data` directory and use these same two paths in both scripts. The generator overwrites the files.

| File path | Generator line | Training line |
| --- | --- | --- |
| `data/data_for_nerual_network_train2.json` | 39 | 11 |
| `data/data_for_nerual_network_test2.json` | 44 | 14 |

```bash
python "nerual network generate data.py"
python "nerual network final.py"
```

The generator draws fresh samples each run. Training makes ten million sample visits across ten runs. Close each Matplotlib plot to continue if your backend blocks. The last figure compares test accuracy across learning rates. See the [interpretation notes](docs/report.md#reading-the-plots) before drawing conclusions from that curve.
