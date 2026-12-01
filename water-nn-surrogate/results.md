---
layout: page
title: Results
permalink: /water-nn-surrogate/results/
---
# Results

*Neural-network results are in progress. The Gaussian-process benchmark that the networks will be compared against is shown below.*

## Gaussian-process benchmark (prospective test)
![GP parity density]({{ '/water-nn-surrogate/figures/R0a_gp_prospective_parity_density.png' | relative_url }})
*Gaussian-process predictions vs. simulated density for 24 runs, each predicted before it was simulated. RMSE = 0.83 kg/m³; error bars are 95 %.*

![GP parity lnD]({{ '/water-nn-surrogate/figures/R0b_gp_prospective_parity_lnD.png' | relative_url }})
*The same for ln D. RMSE = 0.065 (about 6.5 % in D).*


## Planned
- Parity plots for the neural-network ensemble (cross-validation and prospective test)
- Learning curve: test error vs. number of training runs for each model, with the replicate noise floor
- Uncertainty calibration for the neural network vs. the Gaussian process
- Confusion matrix for the liquid / non-liquid classifier
- Map of liquid probability across parameter space
