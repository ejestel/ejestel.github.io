---
layout: page
title: Introduction
permalink: /water-nn-surrogate/
---
# Can a Neural Network Stand In for a Water Simulation?

Water is the backdrop for almost all of chemistry and biology. Proteins fold in it, drugs dissolve in it, and the salts in batteries and seawater move through it. Scientists increasingly study these processes with molecular simulations, which use a computer to follow how individual molecules move and interact over time. In nearly every such simulation most of the molecules are water, so how well the simulation represents water shapes how much the results can be trusted. Simulations cannot describe water exactly; instead they use a simplified model in which each molecule is a few atoms with set sizes and electric charges. A handful of numbers in this model, such as the size of the oxygen atom, how strongly neighboring molecules attract one another, and how much charge sits on each hydrogen, decide how the simulated water behaves. When these numbers are chosen well, simulated water has the right density and its molecules move at the right speed. When they are chosen poorly, the water can be too dense, too sluggish, or can even freeze at room temperature, and every simulation built on it inherits those errors.

![Simplified water model]({{ '/water-nn-surrogate/figures/I1_water_model_knobs.png' | relative_url }})
*A simplified computer model of a water molecule. A few adjustable numbers set the size of the oxygen, how strongly molecules attract each other, and how much electric charge sits on the hydrogens. Small changes to these numbers change how the simulated water behaves.*


Choosing these numbers is slow, trial-and-error work. Each candidate set has to be tested by running a simulation, which takes about twenty minutes on a graphics card even for a small box of around a thousand molecules. Checking the model at several temperatures multiplies that cost, because each temperature needs its own simulation. The simulated water is then compared with laboratory measurements, the numbers are adjusted, and the cycle repeats. Exploring many combinations this way can take days of computing time, and the cost grows quickly as more numbers are adjusted or more properties are checked. A tool that could predict how a simulation will turn out, without actually running it, would make this search much faster and cheaper. This project asks whether a computer model trained on past simulations can serve as that tool: how accurately it can predict the behavior of simulated water, and how far its predictions can be trusted.

![Design loop]({{ '/water-nn-surrogate/figures/I2_design_loop.png' | relative_url }})
*Tuning a water model is a slow loop, because every guess requires a new simulation. A model that learns from earlier simulations could predict the outcome in a fraction of a second and skip most of the loop.*

