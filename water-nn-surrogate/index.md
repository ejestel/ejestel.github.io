---
layout: page
title: Introduction
permalink: /water-nn-surrogate/
---
# Can a Neural Network Stand In for a Water Simulation?

Water is everywhere in science and engineering, and most of what happens in living cells, batteries, and filtration membranes happens in water. When researchers want to understand these systems at the level of individual molecules, they use computer simulations that track how millions of molecules push and pull on each other. Every one of those simulations rests on a simple cartoon of a water molecule: an oxygen ball, two hydrogen balls, and a few electric charges. That cartoon has a handful of adjustable "knobs," such as how big the oxygen is, how strongly molecules stick together, and how much charge sits on each hydrogen. If the knobs are set well, simulated water behaves like real water; if they are set poorly, it can be too dense, flow too fast, or even freeze when it should be liquid. Drug design, protein research, and the design of new materials all inherit whatever errors are built into the water model they use. Finding good knob settings is therefore an important problem that affects a large part of computational chemistry and biology.

![Water model knobs]({{ '/water-nn-surrogate/figures/I1_water_model_knobs.png' | relative_url }})
*A computer model of a water molecule has a few adjustable knobs. Small changes to them change how the simulated water behaves.*


The difficulty is that testing a single setting is slow. Each guess requires running a simulation on a graphics processor, which takes about twenty minutes even for a small box of roughly a thousand molecules. The result is then compared with laboratory measurements, such as how dense water is and how quickly its molecules wander around, and the settings are adjusted and tried again. Searching carefully through many combinations of knobs can take days of computer time. A shortcut that could predict the outcome of a simulation without running it would make this search far faster and cheaper. This project asks whether a computer model that learns from past simulations can act as that shortcut, and how much it can be trusted.

![Design loop]({{ '/water-nn-surrogate/figures/I2_design_loop.png' | relative_url }})
*Tuning a water model is a slow loop in which every guess needs a simulation. A model that learns from past simulations could predict the outcome almost instantly.*

