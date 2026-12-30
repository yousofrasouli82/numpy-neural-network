# Development log

[Project overview](../README.md) · [Undergraduate report](undergraduate-project.md) · [Run the revised scripts](../edited-version/README.md)

## 01 — Preserving the undergraduate project

I kept the two scripts together in [original-version](../original-version/) and marked that starting point with [v1.0.0](https://github.com/yousofrasouli82/numpy-neural-network/tree/v1.0.0). The [three backpropagation corrections](undergraduate-project.md#three-corrections) were already part of that snapshot.

## 02 — Reading my own training loop again

When I came back to the code, I had to look up what `n`, `v` and `A` meant. I had also used `i` for an experiment and then reused it for an entire training example. The hardest name to follow was `z`. It was a coordinate in the forward pass and later held the difference between two losses.

I started with an [exact copy of the two scripts](https://github.com/yousofrasouli82/numpy-neural-network/commit/31c99e6801c0061eda636079262f0b462bd62353). That keeps the starting point available for comparison. In the working copy I changed the filenames, named the values by their roles and removed the unused loss difference.

| Original | Working copy | Meaning |
| --- | --- | --- |
| `n`, `j`, `v` | `learning_rate`, `epoch`, `threshold` | Step size, pass through the training set and decision cutoff |
| `i` | `experiment` or `point, label` | The experiment index or the contents of one record |
| `node_hidden_layer_2` | `hidden_layer_2` | Activations leaving the second hidden layer |
| `delta_node_hidden_layer_3` | `delta_hidden_layer_3` | Error signal arriving at the third hidden layer |
| `delta_layer_weight_3` | `delta_weights_3` | Sum of proposed changes to the third weight matrix |
| `A`, `mse` | `accuracy`, `mse_history` | Test accuracy and the training loss curve |

### One connection I wanted to keep visible

Compare [the original update](../original-version/nerual%20network%20final.py#L108) with [the revised loop](../edited-version/neural_network.py#L64-L99).

```python
delta_weights_3 += learning_rate * delta_hidden_layer_3.dot(hidden_layer_2.T)
```

The source neuron supplies its activation and the destination neuron supplies its error signal. I kept the four outer products separate so I can trace each layer by hand. The script still visits one point at a time and applies the average change only after the full training pass.

### Running outside my original Windows directory

Both scripts resolve the data folder relative to their own file. The generator creates it and writes `train.json` and `test.json`. The training script reads those same files. Each file closes when its `with` block ends.

### Checking the change

For this comparison only, I set the Python and NumPy random seeds to 20 before each corresponding run. I compared the original generator's in-memory split with the new JSON files, then ran the first learning rate (0.01) for one epoch in each script with plotting disabled. The checked-in scripts retain the original ten runs of 100 epochs.

| Check | Result |
| --- | --- |
| Generated samples and order | Identical across 10,000 training and 2,000 test records |
| First training MSE before the update | 0.6562502718103448 in both runs |
| Updated weights and biases | All 271 values matched exactly |
| Correct test predictions after one update | 32 of 2,000 in both runs |

This checks that the edit preserved the calculation for one pass. The low score after one update says little about the final model. The next question is how often each class appears and what a constant prediction would score.

## 03 — Why 98.25% accuracy was misleading

I went back to the two JSON files I had saved during my undergraduate project. Before training anything, I asked what would happen if I answered “above” for every point.

| Saved split | Below (0) | Above (1) | Always predict above |
| --- | ---: | ---: | ---: |
| Training | 186 | 9,814 | 98.14% |
| Test | 35 | 1,965 | 98.25% |

That simple rule misses all 35 points below the surface. The geometry explains the skew. Even at the lowest sampled height, $z=-10$, a point below the surface must fall inside a disk of radius $\sqrt{18}$ around $(3,5)$. That disk shrinks as the height increases and disappears at $z=8$.

I added [a short label counter](../edited-version/inspect_labels.py) to measure this baseline directly. It divides the number of points labeled 1 by the total number of points. The original JSON files are local, and the original generator has no fixed seed. Running it again will produce different counts.

From the repository root, after generating the original data using the [archive instructions](../original-version/README.md), run:

```bash
python edited-version/inspect_labels.py original-version/data/data_for_nerual_network_train2.json original-version/data/data_for_nerual_network_test2.json
```

### Changing the sampling rule

I kept the coordinate bounds and the equation. In the [manual sampling loop](../edited-version/generate_data.py), each accepted point still comes from three uniform draws. For a balanced split, I stop accepting a class once its quota fills and keep drawing points for the other class. For the natural test set, both quotas are disabled.

| New split | Below | Above | Always predict above |
| --- | ---: | ---: | ---: |
| Training | 5,000 | 5,000 | 50.00% |
| Validation | 1,000 | 1,000 | 50.00% |
| Balanced test | 1,000 | 1,000 | 50.00% |
| Natural test | 188 | 9,812 | 98.12% |

I checked every label against the equation and found 24,000 distinct coordinate triples across the four files. The [run instructions](../edited-version/README.md) include commands to inspect each split.

### What changed in training

The learning-rate plot now uses validation data. The training script reads neither test file. I left the per-point forward pass, handwritten deltas and full-batch updates intact. In a one-epoch smoke test at a learning rate of 0.01 with NumPy seeded at 20, the validation loop counted all 2,000 examples. It classified 1,000 correctly. This checks that the new files work with the existing loop. The percentages in the table measure the constant rule, not a trained network.

## 04 — Standardizing the input coordinates

I wanted to see how often the first layer started with very small sigmoid derivatives. For a sigmoid output $a$, the derivative is $a(1-a)$. When the output falls below 0.01 or above 0.99, that derivative is less than 0.0099.

### What changed

In [the training script](../edited-version/neural_network.py), `training_statistics` calculates a mean and population standard deviation for each axis. In `standardize`, I explicitly transform x, y and z before building the input column for each point.

```python
x = (point[0] - mean_x) / std_x
y = (point[1] - mean_y) / std_y
z = (point[2] - mean_z) / std_z
```

I use the training statistics again for validation. This keeps a given point at the same coordinates in both sets and prevents validation data from influencing the training transformation. The three hidden layers, the per-sample backward pass and the full-batch updates are unchanged.

### What I checked

For this comparison only, I set NumPy's random seed to 20 and drew the four weight matrices followed by the first bias vector in the script's original order. Before training, I passed the same 10,000 training points through the same ten first-layer neurons twice.

| Input | Activations below 0.01 or above 0.99 | Share |
| --- | ---: | ---: |
| Raw coordinates | 62,543 of 100,000 | 62.54% |
| Standardized coordinates | 4,260 of 100,000 | 4.26% |

All three training axes had means within 0.000000000001 of zero and standard deviations of one to the same tolerance. I checked the 2,000 validation points against the training transformation and confirmed that all labels were unchanged. A constant training coordinate raises an error before division.

A one-epoch check at learning rate 0.01 classified 1,000 of 2,000 validation points correctly, the same count as in Stage 3. The table measures first-layer saturation at initialization. It does not establish an improvement in classification accuracy.

## 05 — Starting weights and biases

After scaling the coordinates, I checked the next operation in the [training loop](../edited-version/neural_network.py). A first-layer neuron receives three inputs, while an output neuron receives ten. Previously both layers drew weights with a standard deviation of one.

I used Xavier normal initialization for each of the four matrices. For the first layer, the factor is `sqrt(2 / (3 + 10))`. The two middle layers use `sqrt(2 / 20)` and the output uses `sqrt(2 / 11)`. Each neuron already has its own random weights, so I started all 31 biases at zero. The forward pass and handwritten updates are unchanged.

### Initialization check

I repeated the Stage 4 check with NumPy seed 20, the same standardized training points and the same threshold. I counted first-layer sigmoid outputs below 0.01 or above 0.99 before the first update.

| Initialization | Near either endpoint out of 100,000 |
| --- | ---: |
| Standard normal weights and random biases | 4,260 |
| Xavier normal weights and zero biases | 4 |

Both the weight scale and the biases changed, so the count reflects their combined effect. I also checked all four weight matrices against independently scaled draws and all four bias vectors against zero. After one full-batch update at learning rate 0.01, all 271 parameters were finite and the model classified 1,000 of 2,000 validation points correctly. Fewer saturated activations did not improve that first validation score.

### Reproducing the Xavier checks

I moved the four explicit weight draws and four zero bias vectors into [initial_parameters](../edited-version/initialization.py) so I could test them without loading data or starting training. The training loop still uses NumPy's current random stream. The [tests](../edited-version/test_initialization.py) use a separate stream seeded at 20.

From the repository root, run `python -m unittest discover -s edited-version -p test_initialization.py -v`.

The tests compare each matrix with a seeded normal draw at the expected scale, check all four bias vectors and measure the distribution across 1,000 initializations. The distribution check allows a deviation of 5% of the target standard deviation for both the mean and the standard deviation.

| Matrix | Target standard deviation | Measured |
| --- | ---: | ---: |
| W1 | 0.3922 | 0.3940 |
| W2 | 0.3162 | 0.3169 |
| W3 | 0.3162 | 0.3160 |
| W4 | 0.4264 | 0.4310 |

All three tests passed. I also ran the previous and revised training loops for one epoch with seed 20 and learning rate 0.01. All 271 updated parameters matched exactly.
