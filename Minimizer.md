## Minimizer

The `tmol` minimizer uses the derivatives calculated in the ScoreTerms to perform a gradient-decent optimization of the PoseStack's coordinates. 

Currently the minimization happens in Cartesian-space, though it should also support kinematic-based minimization in the near future. 

The minimizer uses the L-BFGS algorithm with Armijo line search, with scaling and parameters taken from Rosetta. Other functions can theoretically be used, including `torch`'s built in minimization algorithms. A replication of the Rosetta minimization was included because XXX, YYY, and ZZZ.