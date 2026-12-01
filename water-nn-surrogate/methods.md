---
layout: page
title: Models & Methods
permalink: /water-nn-surrogate/methods/
---
# Models & Methods

## Neural networks and Gaussian processes
A one-hidden-layer neural network with random weights becomes a Gaussian process as its hidden layer grows infinitely wide (Neal, 1996). The Gaussian-process surrogate previously built for these data is therefore an infinitely wide network with a hand-chosen kernel, while a finite network learns its own features. The question here is whether learning features helps on 83 expensive data points, or whether the Gaussian process's built-in smoothness wins.

![Infinite width limit]({{ '/water-nn-surrogate/figures/M3_nn_gp_infinite_width.png' | relative_url }})
*Output of 20,000 randomly initialized one-hidden-layer tanh networks at one fixed input. As width grows the distribution becomes Gaussian, the limit in which a network becomes a Gaussian process.*


## Regression: deep-ensemble multilayer perceptron (Keras)
![Regression MLP]({{ '/water-nn-surrogate/figures/M1_regression_mlp_architecture.png' | relative_url }})
*Four scaled inputs, two hidden layers of 16 tanh units, two linear outputs (density, ln D). Ten copies with different random initial weights form a deep ensemble.*


| Choice | Value | Reason |
|---|---|---|
| Inputs | σ<sub>O</sub>, ε<sub>O</sub>, q<sub>H</sub>, T scaled to [0, 1] | identical to the Gaussian process, for a fair comparison |
| Outputs | density and ln *D* from one shared network | both properties arise from the same intermolecular forces |
| Size | 4–16–16–2 (386 weights); width and depth tuned by grouped cross-validation | 83 runs × 2 outputs = 166 targets, so the network must stay small |
| Activation | tanh | the property surfaces are smooth; ReLU gives piecewise-linear kinks |
| Loss | mean-squared error on standardized outputs | replicate noise is tiny relative to the spread of the data |
| Regularization | L2 weight decay; epoch budget chosen by inner cross-validation | too few points to hold out an early-stopping set |
| Optimizer | Adam, full batch | the whole dataset fits in one batch |
| Uncertainty | 10-member deep ensemble; σ²<sub>total</sub> = σ²<sub>ensemble</sub> + σ²<sub>MD</sub> | gives error bars comparable to the Gaussian process |
| Baselines | training mean, linear regression, Gaussian process (Matérn-5/2) | measure the value of nonlinearity and of a finite network |

## Classification: will a setting produce liquid water?
![Classifier MLP]({{ '/water-nn-surrogate/figures/M2_classifier_mlp_architecture.png' | relative_url }})
*Four inputs, eight tanh units, and a sigmoid output giving the probability that a parameter set is liquid.*


The classifier uses class-weighted binary cross-entropy (non-liquid weighted ≈ 12×) so that the rare class is not ignored. It is compared against logistic regression, i.e. the same network without a hidden layer. Metrics: confusion matrix, recall and precision on the non-liquid class, and ROC-AUC.

## Evaluation
![Evaluation design]({{ '/water-nn-surrogate/figures/M4_evaluation_design.png' | relative_url }})
*A prospective round-by-round test, grouped 5-fold cross-validation for regression, and leave-one-group-out cross-validation for the classifier.*

