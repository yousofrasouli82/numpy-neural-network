# When 98% accuracy hides failure · experiment report

## Question

Can a neural network learn a rare class from three coordinates?

## Method

The NumPy network has three hidden layers of ten sigmoid units, full-batch backpropagation and half-squared loss. It trains for 100 epochs on 10,000 generated points. The held-out set has 2,000 points.

## Observations

The network matched the always-positive baseline at 98.45% accuracy and missed all 31 negatives. A weighted logistic control recovered all 31, with 92.95% overall accuracy. Balanced accuracy rose from 50% to 96.42%.

## Why the baseline matters

The positive label is assigned when (x − 3)² + (y − 5)² + z exceeds 8. The training generator makes negative examples rare. The neural network found zero of 31 negatives. The added weighted model found all 31 but marked 141 positives as negative. Which error is more costly determines the better operating point. A useful follow-up is a separate validation set for threshold selection.

## Limits

The added control uses centered squares informed by the generator and inverse class weights. Its advantage combines both changes. It does not isolate the effect of weighting.

## Reproduce

The script prints the training loss every ten epochs, then both classifiers’ results. Data come from the self-contained coursework variant and require no JSON files.

[Setup and test commands](../README.md)
