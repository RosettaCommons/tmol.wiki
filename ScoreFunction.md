The ScoreFunction calculates the energies of a [PoseStack](PoseStack) using a weighted sum of [EnergyTerms](EnergyTerm). Many EnergyTerms are provided, some of which represent physical forces like electrostatics and van der Waals' interactions, while others represent statistical terms like the probability of finding the torsion angles in Ramachandran space. New score terms may also be added.

ScoreFunctions are evaluated in a [block](Block)-centric manner. Each EnergyTerm breaks down the work on a per-block or per-block-pair basis, depending on if the EnergyTerm is a 1-body or 2-body term. This per-block and per-block-pair work is all dispatched simultaneously, letting the GPU handle the scheduling of the individual block-based calculations. 

##### Whole-Pose vs Block-Pair scoring

Two varieties of ScoreFunction are provided: whole-pose and block-pair scoring. In whole-pose scoring, energies are provided in sum for the whole of each structure in the PoseStack. In block-pair scoring, energies are provided between every pair of blocks in each of the structures as a NxN tensor. In block-pair scoring, one-body terms still return an NxN tensor with values being placed only on the diagonal.

##### Derivatives

Derivatives in `tmol` are calculated either automatically by `torch` for pure-torch score terms, or by a separate backward pass function for C++ score terms. 
