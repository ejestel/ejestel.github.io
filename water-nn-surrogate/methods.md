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
| Size | 4–16–16–2 (386 weights), chosen by 5-fold CV on the 41 initial runs over width {8, 16, 32} × depth {1, 2} | depth 2 beat depth 1 in every case; width 32 was no better than 16 (z-RMSE 0.051 vs. 0.052), so the smaller network was kept |
| Activation | tanh | the property surfaces are smooth; ReLU gives piecewise-linear kinks |
| Loss | mean-squared error on standardized outputs | replicate noise is tiny relative to the spread of the data |
| Regularization | L2 weight decay 10⁻⁴ (searched 0, 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻²); 8,000 full-batch steps | tuned only on the 41 initial runs, so the adaptive batches remain a true forecast; steps chosen where 50 % more training improved validation error by < 5 % |
| Optimizer | Adam (learning rate 3×10⁻³), full batch | the whole dataset fits in one batch |
| Uncertainty | 10-member deep ensemble; σ²<sub>total</sub> = σ²<sub>ensemble</sub> + σ²<sub>MD</sub> | gives error bars comparable to the Gaussian process |
| Baselines | training mean, linear regression, Gaussian process (Matérn-5/2) | measure the value of nonlinearity and of a finite network |

## Classification: will a setting produce liquid water?
![Classifier MLP]({{ '/water-nn-surrogate/figures/M2_classifier_mlp_architecture.png' | relative_url }})
*Four inputs, eight tanh units, and a sigmoid output giving the probability that a parameter set is liquid.*


The classifier uses class-weighted binary cross-entropy (non-liquid weighted ≈ 12×) so that the rare class is not ignored. It is compared against logistic regression, i.e. the same network without a hidden layer. Hyperparameters were fixed in advance (8 tanh units, weight decay 10⁻³, 3,000 steps, 5-network ensemble) because with only 7 positive examples a hyperparameter search would overfit the validation folds. Metrics: confusion matrix, recall and precision on the non-liquid class, and ROC-AUC.

## Evaluation
![Evaluation design]({{ '/water-nn-surrogate/figures/M4_evaluation_design.png' | relative_url }})
*A prospective round-by-round test, 5-fold cross-validation for regression on the 65 runs the Gaussian process was trained on, and 7 stratified group folds for the classifier (one non-liquid run per fold; replicates kept together). The 18 replicate runs are held out entirely as an extra test set.*


## Implementation note
Training one small network with `model.fit` costs about 30 ms of Keras overhead per epoch. To make ensembles practical on a laptop CPU, the 10 ensemble members are built side by side in one Keras model with no shared weights, and the summed loss leaves each member's gradient unchanged. The full batch is repeated so that many optimizer steps run per call. This is mathematically identical to training 10 separate networks and about 60× faster per network. Code: [nn_water.py]({{ '/water-nn-surrogate/code/nn_water.py' | relative_url }}).
