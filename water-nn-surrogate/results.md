---
layout: page
title: Results
permalink: /water-nn-surrogate/results/
---
# Results

**Summary.** A 10-member ensemble of small Keras networks predicts the diffusion coefficient **3–4× more accurately** than the Gaussian process, at every training-set size and on runs it had never seen. For density the two models are statistically tied, with the Gaussian process slightly ahead. The network's error bars are too narrow, while the Gaussian process's are close to correct. A small neural-network classifier separates liquid from non-liquid settings with ROC-AUC 0.99.

| Output | Test | NN ensemble | Gaussian process | Linear | Replicate noise floor |
|---|---|---|---|---|---|
| Density (kg/m³) | 5-fold CV, 65 runs | 2.10 | **1.60** | 8.08 | 0.38 |
| Density (kg/m³) | Prospective, 24 runs | 1.13 | **0.83** | — | 0.38 |
| Density (kg/m³) | Untouched replicates, 18 runs | 0.67 | 0.61 | — | 0.38 |
| ln *D* | 5-fold CV, 65 runs | **0.035** | 0.142 | 0.373 | 0.010 |
| ln *D* | Prospective, 24 runs | **0.019** | 0.064 | — | 0.010 |
| ln *D* | Untouched replicates, 18 runs | 0.013 | 0.013 | — | 0.010 |

All values are root-mean-square errors on runs the model did not train on. An ln *D* error of 0.035 corresponds to about 3.5 % in *D*. Tables: [regression_metrics_summary.csv]({{ '/water-nn-surrogate/results/regression_metrics_summary.csv' | relative_url }}), [classifier_metrics.csv]({{ '/water-nn-surrogate/results/classifier_metrics.csv' | relative_url }}).

## 1. Learning curves
![Learning curve ln D]({{ '/water-nn-surrogate/figures/R4b_learning_curve_lnD.png' | relative_url }})
*Test error in ln D vs. number of training runs (5 folds × 5 sizes; bands are 95 % bootstrap intervals over test runs). The network beats the Gaussian process at every size and reaches 0.035 with 52 runs, about 3.5× the replicate noise floor.*

![Learning curve density]({{ '/water-nn-surrogate/figures/R4a_learning_curve_density.png' | relative_url }})
*The same for density. The network is ahead with 10–30 training runs; at 40–52 runs the two overlap within their intervals.*


## 2. Cross-validated predictions (each run predicted once by a model that never saw it)
![NN CV parity lnD]({{ '/water-nn-surrogate/figures/R1b_nn_cv_parity_lnD.png' | relative_url }})
*Neural-network ensemble, ln D. Error bars are 95 % (ensemble spread plus replicate noise).*

![GP CV parity lnD]({{ '/water-nn-surrogate/figures/R1d_gp_cv_parity_lnD.png' | relative_url }})
*Gaussian process, ln D, same runs and axes. Its largest errors are in the slow, dense corner of parameter space (ln D below −21), where diffusion changes most steeply.*

![NN CV parity density]({{ '/water-nn-surrogate/figures/R1a_nn_cv_parity_density.png' | relative_url }})
*Neural network, density. Its median error (0.78 kg/m³) is lower than the Gaussian process’s (0.89). The higher RMSE comes from one run, the densest in the data set (1,151 kg/m³ at the edge of the design), which it underpredicts by 13 kg/m³.*

![GP CV parity density]({{ '/water-nn-surrogate/figures/R1c_gp_cv_parity_density.png' | relative_url }})
*Gaussian process, density.*


## 3. Prospective test: predicting each adaptive batch before it was simulated
![NN prospective lnD]({{ '/water-nn-surrogate/figures/R3b_nn_prospective_parity_lnD.png' | relative_url }})
*Neural network, 24 adaptive runs, ln D. RMSE 0.019 vs. 0.064 for the Gaussian process.*

![GP prospective lnD]({{ '/water-nn-surrogate/figures/R3d_gp_prospective_parity_lnD.png' | relative_url }})
*Gaussian process, same runs.*

![NN prospective density]({{ '/water-nn-surrogate/figures/R3a_nn_prospective_parity_density.png' | relative_url }})
*Neural network, density. RMSE 1.13 kg/m³ vs. 0.83 for the Gaussian process.*

![GP prospective density]({{ '/water-nn-surrogate/figures/R3c_gp_prospective_parity_density.png' | relative_url }})
*Gaussian process, same runs.*


## 4. Are the error bars trustworthy?
![Calibration]({{ '/water-nn-surrogate/figures/R5_calibration_cv.png' | relative_url }})
*Fraction of cross-validated runs inside each nominal prediction interval (both outputs pooled). The Gaussian process tracks the diagonal; the 95 % interval of the network ensemble covers only 74 % of runs, i.e. its error bars are too narrow by a factor of about 2.6. Ten networks trained on the same data agree with each other more than they agree with the truth.*


## 5. What the models learned between and beyond the data
![Slice lnD]({{ '/water-nn-surrogate/figures/R9b_slice_eps_lnD.png' | relative_url }})
*Predictions along ε<sub>O</sub> with σ<sub>O</sub> and q<sub>H</sub> fixed at TIP4P/2005 values, 298 K. Both models pass through the TIP4P/2005 simulation and agree inside the training range. Outside it (shaded) the Gaussian process widens its uncertainty while the network members stay confident.*

![Slice density]({{ '/water-nn-surrogate/figures/R9a_slice_eps_density.png' | relative_url }})
*The same slice for density. Beyond the training range the network continues the trend almost linearly, while the Gaussian process bends back toward its mean.*


## 6. Liquid / non-liquid classifier
![Confusion matrix MLP]({{ '/water-nn-surrogate/figures/R6a_confusion_matrix_mlp.png' | relative_url }})
*Confusion matrix for the 4–8–1 network (7 stratified folds; every run predicted once). It catches 5 of 7 non-liquid runs with 1 false alarm. All four fully arrested runs get P(liquid) = 0.000; the two misses are slowed-but-moving runs at the edge of the region.*

![Confusion matrix logistic]({{ '/water-nn-surrogate/figures/R6b_confusion_matrix_logistic.png' | relative_url }})
*Logistic regression (the same network without a hidden layer): 6 of 7 caught, but 5 false alarms. ROC-AUC 0.983 vs. 0.991 for the network.*

![Liquid probability map]({{ '/water-nn-surrogate/figures/R7_liquid_probability_map.png' | relative_url }})
*Predicted probability of a liquid at ε<sub>O</sub> = TIP4P/2005 and 298 K, with all 90 runs overlaid (runs at other ε<sub>O</sub> and T are projected onto this plane). Water stops flowing when oxygen is small and hydrogen charge is large, i.e. when molecules can pack closely and bind strongly.*


## 7. Training diagnostics
![Loss curves]({{ '/water-nn-surrogate/figures/R8_loss_curves.png' | relative_url }})
*Training loss and held-out error vs. training steps for the five cross-validation folds (thin lines) and their mean (bold). Held-out error is still falling slowly at 8,000 steps, so the stopping point is set by diminishing returns rather than overfitting.*


Hyperparameter search: [grid 1]({{ '/water-nn-surrogate/results/hyperparameter_tuning_cv41.csv' | relative_url }}), [grid 2]({{ '/water-nn-surrogate/results/tuning_extended.csv' | relative_url }}), [grid 3]({{ '/water-nn-surrogate/results/tuning_long.csv' | relative_url }}). Code: [nn_water.py]({{ '/water-nn-surrogate/code/nn_water.py' | relative_url }}) (Keras), [gp_baselines.py]({{ '/water-nn-surrogate/code/gp_baselines.py' | relative_url }}).
