# A neural network by hand in NumPy

I built this project during my undergraduate studies to understand **how a neural network learns, one weight at a time**. I wanted to follow a prediction error from the output neuron back to a single connection in the first hidden layer, then see how that connection changes after a full pass through the training data.

I wrote the data generator, forward pass, sigmoid derivatives, backpropagation and gradient descent loop myself. NumPy provides array operations and Matplotlib draws the curves. Every layer and every parameter update is explicit in the Python source.

**[Read the training loop](original-version/nerual%20network%20final.py#L72-L144)** · [Explore the generator](original-version/nerual%20network%20generate%20data.py) · [Read the project report](docs/undergraduate-project.md)

## 3D decision boundary

[![The true paraboloid in blue, the learned decision boundary in orange, and an overlay of both](docs/decision_boundary.png)](docs/decision_boundary.png)

The blue surface comes from the equation that labels the points. The orange dots show where the network's output crosses 0.5. The overlay on the right lets you compare the two.

*Preview from my local version. The plotting code is planned for Stage 11.*

## Class distribution

![How sampling changes the training problem](docs/output-preview.svg)

The balanced training split (seed 20) and natural test split (seed 23) come from [generate_data.py](edited-version/generate_data.py). These are label counts, not model predictions.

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
| [Forward pass](original-version/nerual%20network%20final.py#L72-L96) | Each point becomes a column vector. Four matrix products produce a prediction. |
| [Backward pass](original-version/nerual%20network%20final.py#L98-L104) | The chain rule carries the error back through all three hidden layers. |
| [Weight and bias updates](original-version/nerual%20network%20final.py#L106-L120) | Each connection pairs a source activation with a destination error signal. |
| [Full-batch step](original-version/nerual%20network%20final.py#L122-L144) | After 10,000 examples, the script averages the accumulated changes and updates all 271 parameters. |

## Version 1 · Undergraduate implementation

[Open the original files and run instructions](original-version/README.md) · [Follow one weight through backpropagation](docs/undergraduate-project.md#following-one-weight-backward)

When I returned to this project, I found that three mistakes in the backward pass had gone unnoticed because all three hidden layers had the same width. I [corrected those expressions](docs/undergraduate-project.md#three-corrections) and kept the original loops, variable names and plots. This directory preserves that starting point for later comparisons.

One result made me want to look closer. In my saved test set, 1,965 of 2,000 points were above the surface. Always predicting “above” would score **98.25%** while missing every point below it. As I revisit the network, I want to measure what it learns on each side of the surface and keep each step of the calculation visible.

## Revisiting the code · Stage 5

[Run the revised scripts](edited-version/README.md) · [Read the development log](docs/development-log.md)

After balancing the training data, I checked what the first hidden layer sees. With the same starting weights, standardizing the coordinates reduced the share of first-layer sigmoid outputs near 0 or 1 from 62.54% to 4.26% in one controlled check. The [training script](edited-version/neural_network.py) now computes the scale of each coordinate from training points alone and reuses it for validation.

I now scale each weight matrix by its input and output widths and start every bias at zero. The [initialization check](docs/development-log.md#05--starting-weights-and-biases) tracks how this affects the first layer before training.
