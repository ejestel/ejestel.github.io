---
layout: page
title: Data & Prep
permalink: /water-nn-surrogate/data/
---
# Data & Preparation

**Raw data:** [raw_md_runs.csv]({{ '/water-nn-surrogate/data/raw_md_runs.csv' | relative_url }}) (90 simulations, all recorded quantities)

**Cleaned data:** [nn_dataset_clean.csv]({{ '/water-nn-surrogate/data/nn_dataset_clean.csv' | relative_url }}) (inputs, targets, uncertainties, liquid label, replicate group, scaled inputs)

## Source
90 OpenMM molecular-dynamics simulations of about 1,000 TIP4P-type water molecules, run on GPUs on CU Boulder's Blanca cluster. Each run lasts 7.3 ns: a constant-pressure stage measures density, and a constant-volume stage measures the self-diffusion coefficient *D* from the mean-squared displacement. Block standard errors are recorded for both.

| Subset | Runs | Purpose |
|---|---|---|
| Initial Latin-hypercube design, liquid | 41 | broad coverage of parameter space |
| Initial design, non-liquid (arrested) | 7 | positive class for the classifier; excluded from regression |
| Adaptive runs chosen by a Gaussian process (4 batches of 6) | 24 | concentrated near the experimental target |
| TIP4P/2005 replicates (3 temperatures × 3) | 9 | run-to-run noise |
| GP-optimum replicates (3 temperatures × 3) | 9 | run-to-run noise |
| **Total** | **90** (83 liquid / 7 non-liquid; 78 distinct parameter sets) | |

**Inputs (4):** σ<sub>O</sub> (nm), ε<sub>O</sub> (kJ/mol), q<sub>H</sub> (e), temperature T ∈ {278, 298, 318} K

**Regression targets (2):** density ρ (kg/m³) and ln *D*

**Classification label:** liquid / non-liquid (non-liquid when *D* < 10⁻¹⁰ m²/s)

## Cleaning and preparation
1. **Non-liquid runs are removed from regression.** Their density and diffusion do not lie on the same smooth surface as the liquids, so they become the classifier's positive class instead.
2. **Diffusion is modelled as ln *D*.** *D* spans about 40× across the data and its errors are relative, so the log makes the errors roughly uniform.
3. **Inputs are scaled to [0, 1]** using the design bounds (σ<sub>O</sub> ±5 %, ε<sub>O</sub> ±10 %, q<sub>H</sub> ±5 % around TIP4P/2005; T 278–318 K), the same scaling used for the Gaussian process.
4. **Outputs are standardized** (training-fold mean and SD), so density and ln *D* contribute equally to the loss.
5. **Replicates are grouped.** Repeated runs of one parameter set always go to the same fold, so near-copies of a training point never appear in the test set.

![Pipeline]({{ '/water-nn-surrogate/figures/D3_data_pipeline.png' | relative_url }})
*Data pipeline from simulation to the two learning tasks.*

![Parameter space sigma vs qH]({{ '/water-nn-surrogate/figures/D1a_parameter_space_sigma_qH.png' | relative_url }})
*Sampled parameter sets in the σ<sub>O</sub>–q<sub>H</sub> plane. All 7 non-liquid runs (orange X) have small σ<sub>O</sub>; grey lines mark TIP4P/2005.*

![Parameter space eps vs qH]({{ '/water-nn-surrogate/figures/D1b_parameter_space_eps_qH.png' | relative_url }})
*The same data in the ε<sub>O</sub>–q<sub>H</sub> plane. The adaptive runs trace a diagonal valley in which both properties stay matched to experiment.*

![Output space]({{ '/water-nn-surrogate/figures/D2_output_space.png' | relative_url }})
*The 83 liquid runs in property space, coloured by temperature; stars mark experiment. 95 % error bars are mostly smaller than the markers.*

![Class balance]({{ '/water-nn-surrogate/figures/D4_class_balance.png' | relative_url }})
*Class imbalance: 83 liquid vs. 7 non-liquid runs. Always answering "liquid" would already score 92 % accuracy.*

![Replicate noise density]({{ '/water-nn-surrogate/figures/D5a_replicate_noise_density.png' | relative_url }})
*Run-to-run scatter of density at identical settings. Pooled SD = 0.38 kg/m³, the noise floor no model can beat.*

![Replicate noise D]({{ '/water-nn-surrogate/figures/D5b_replicate_noise_D.png' | relative_url }})
*Run-to-run scatter of diffusion. Pooled SD of ln D = 0.010 (about 1 % in D).*

![Correlations]({{ '/water-nn-surrogate/figures/D6_correlation_heatmap.png' | relative_url }})
*Spearman rank correlations across the 83 liquid runs. σ<sub>O</sub> dominates density; the weak single-variable correlations of ε<sub>O</sub> and q<sub>H</sub> point to nonlinear or interacting effects.*

