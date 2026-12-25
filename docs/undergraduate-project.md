# Undergraduate project report | Backpropagation by hand

[Project overview](../README.md) · [Training script](../original-version/nerual%20network%20final.py) · [Generator](../original-version/nerual%20network%20generate%20data.py)

## Why I built it

During my undergraduate studies, I wanted to understand what happens between a prediction and the next set of weights. The most useful exercise for me was writing each layer separately. It forced me to answer three questions for every connection. Which neuron supplied the input? Which neuron received it? How much of the final error should travel back along that connection?

Those questions explain why I have kept the repeated calculations in this version. A reader can follow a single point through all four weight matrices, then read the same connections in reverse order during backpropagation. No automatic differentiation engine computes the derivatives.

## From geometry to labels

The generator draws 12,000 points with each coordinate sampled uniformly between −10 and 20. It evaluates

$$s=(x-3)^2+(y-5)^2+z.$$

A point with $s<8$ receives label 0. A point with $s>8$ receives label 1. The exact equality case is skipped. The boundary is a downward-opening paraboloid with its vertex at $(3,5,8)$.

| Point | Score | Label |
| --- | ---: | ---: |
| (3, 5, 2) | 2 | 0 |
| (3, 5, 10) | 10 | 1 |
| (4, 6, 3) | 5 | 0 |
| (10, 10, 5) | 79 | 1 |

After shuffling, the generator puts the first 2,000 records in the test set and the remaining records in the training set. Each JSON record contains a three-element coordinate list followed by its label. The generator has no fixed seed. The two seed calls at the top of the archived training script are commented out. Fresh runs can start from different weights.

## Reading the variables

| Original name | Meaning |
| --- | --- |
| `node_input_layer` | A single point as a 3 × 1 column |
| `node_hidden_layer_1` through `_3` | Activations after applying sigmoid |
| `node_output_layer`, `target` | Prediction and ground truth |
| `layer_weight_1` through `_4` | Weight matrices with one row per destination neuron |
| `biases_1` through `_4` | One bias per destination neuron |
| `delta_node_*` | Local error signals with the sign used for additive updates |
| `delta_layer_weight_*`, `delta_biases_*` | Proposed changes accumulated over the epoch, including the learning rate |
| `n`, `j`, `v` | Learning rate, epoch index and classification threshold |
| `mse`, `A` | Training loss history and test accuracy for a run |

## Forward pass

Each layer computes $a_l=\sigma(W_l a_{l-1}+b_l)$, starting from the input column $a_0$. The final activation is the prediction $p$. The sigmoid derivative can be computed directly from the stored activation as $a(1-a)$.

| Connection | Weight shape | Bias shape | Parameters |
| --- | --- | --- | ---: |
| Input → hidden 1 | 10 × 3 | 10 × 1 | 40 |
| Hidden 1 → hidden 2 | 10 × 10 | 10 × 1 | 110 |
| Hidden 2 → hidden 3 | 10 × 10 | 10 × 1 | 110 |
| Hidden 3 → output | 1 × 10 | 1 × 1 | 11 |
| **Total** | **240 weights** | **31 biases** | **271** |

## Following one weight backward

Consider the weight connecting neuron 2 in hidden layer 2 to neuron 7 in hidden layer 3. In zero-based Python indexing this is `layer_weight_3[6, 1]`.

1. The output signal is $(t-p)p(1-p)$, where $t$ is the target.
2. Neuron 7 receives that signal multiplied by its connection to the output and by its own sigmoid derivative.
3. Multiply the result by neuron 2's stored activation. This gives the contribution for that particular weight before scaling by the learning rate.
4. Repeat for every training point, average and add the scaled change to the weight. For a bias the input factor is always one.

The matrix form computes all those contributions together.

$$
\delta_4=(t-p)p(1-p)
$$

$$
\delta_l=(W_{l+1}^{T}\delta_{l+1})\odot a_l\odot(1-a_l)
$$

$$
W_l \leftarrow W_l + \frac{\eta}{N}\sum_{i=1}^{N}\delta_l^{(i)}(a_{l-1}^{(i)})^T
$$

The code starts with target minus prediction. This accounts for the plus sign in the update. The plotted quantity is mean squared error, while the updates correspond to minimizing half that quantity.

## Three corrections

When I returned to the undergraduate script, I corrected only these expressions in the [backward pass](../original-version/nerual%20network%20final.py#L98-L112).

| Line | Correction | Reason |
| ---: | --- | --- |
| 102 | Use `layer_weight_3.T` | Carry the third hidden layer's signal back to the second. |
| 104 | Use `layer_weight_2.T` | Carry the second hidden layer's signal back to the first. |
| 108 | Use `node_hidden_layer_2.T` in the outer product | The input to a weight is the source activation. The source error signal serves a different purpose. |

Both middle matrices are square and all hidden vectors have ten entries. This let the original expressions run despite the mistakes. A separate review checked the equivalent corrected equations against central finite differences for all 271 parameters on 64 saved training examples. The largest relative error across the eight parameter groups was below $6\times10^{-9}$. This check concerns the derivatives. It cannot establish classification quality.

## Reading the plots

The training script runs 100 full-batch epochs at each of ten rates from 0.01 to 0.19 in steps of 0.02. Each training curve reports MSE before the corresponding update. The test loop uses a threshold of 0.5. A prediction exactly at the threshold falls outside both strict comparisons.

The final curve needs care. Each run draws fresh initial weights, so changes in accuracy reflect both initialization and learning rate. The test split is also used repeatedly.

A second issue comes from the geometry. Only a small part of the sampled cube lies below the surface. Here are the counts from the saved undergraduate data inspected during review.

| Split | Below (0) | Above (1) |
| --- | ---: | ---: |
| Training | 186 | 9,814 |
| Test | 35 | 1,965 |

On that test split, predicting 1 for every point gives 98.25% accuracy and finds zero of the 35 points below the surface. This is a reference calculation. Freshly generated splits will differ.

## Returning after time away

The reason I am preserving this version is that it shows how I first translated the chain rule into working array operations. It also makes the limitations visible. When I revisit the project, I want each change to remain easy to trace through the handwritten calculations. The next decisions are still open. This version establishes the starting point.
