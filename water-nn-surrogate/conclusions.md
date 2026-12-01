---
layout: page
title: Conclusions
permalink: /water-nn-surrogate/conclusions/
---
# Conclusions

A small neural network, trained on 65 earlier simulations, turned out to be a capable stand-in for a water simulation. Asked about 24 simulations it had never seen, it predicted how quickly water molecules move to within about 2 % on average, roughly three times closer than the statistical method used before. For density, both approaches came within about one part in a thousand of the simulated value, with the older method slightly ahead. Each prediction takes about four hundredths of a second on a laptop, compared with roughly twenty minutes of graphics-card time for the simulation it replaces. A second network learned which settings make simulated water stop flowing, and it caught five of the seven such cases while raising only one false alarm. The network was, however, more confident than it should have been: its own estimates of its error were too small, so its predictions are best used to narrow a search rather than as a final answer. In practice, a researcher could screen thousands of candidate settings in seconds and spend real simulations only on the few most promising ones. The same approach could make it far more affordable to tune richer models of water, and of the salt solutions that matter for batteries, desalination, and biology.

![Time per answer]({{ '/water-nn-surrogate/figures/C1_time_per_answer.png' | relative_url }})
*One answer from the trained network takes about 0.04 seconds; the simulation it stands in for takes about 22 minutes on a graphics card.*

![Where water flows]({{ '/water-nn-surrogate/figures/C2_where_water_flows.png' | relative_url }})
*The second network’s map of which settings keep simulated water flowing at room temperature. A small oxygen combined with strongly charged hydrogens makes the water stop flowing; the standard water model sits well inside the flowing region.*

