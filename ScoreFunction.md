The ScoreFunction calculates the energies of a [PoseStack](PoseStack) using a weighted sum of [EnergyTerms](EnergyTerm). Many EnergyTerms are provided, some of which represent physical forces like electrostatics and van der Waals' interactions, while others represent statistical terms like the probability of finding the torsion angles in Ramachandran space. New score terms may also be added.

When a ScoreFunction evaluates a PoseStack, each EnergyTerm breaks down the work on a per-block or per-block-pair basis, depending on if the EnergyTerm is a 1-body or 2-body term. This per-block and per-block-pair work is all dispatched simultaneously, letting the GPU handle the scheduling of the individual block-based calculations. 

##### Torch vs C++

EnergyTerms may be coded entirely in pure `torch` (such as the RefEnergyTerm), or may be coded in C++ to enhance performance (HBondEnergyTerm). 

For C++ EnergyTerms, both a CPU and a CUDA version are compiled. This compilation is done Just-In-Time (JIT) by `Ninja` when used. Every EnergyTerm is set up with boilerplate code such that the implementation code is shared between both the CPU and CUDA versions. Note that this means implementation code may only use functions that are available both in C++17 and CUDA (critically, things like `std::cout` are missing). 

>[!WARNING]
>There is currently a bug in the CUDA compilation where the JIT compiling may fail to recognize updates to the code. If you notice a difference between the behavior of your C++ and CUDA implementations, you may need to delete the local cached object files to force a recompile. 

C++ functions are exported to Python by `pybind`. The arguments for the exported functions must all be passed as Tensors or Ints. On the C++ side, the arguments will be unpacked and any tensors will be assigned their associated dimensionality and datatypes by the `TCAST` function. This function infers the tensor's dimensionality and datatypes based on the argument type of the function it is being sent to. 

>[!WARNING]
>It is critical that the order, dimensionality and type of the tensor arguments match in both the calling Python code and the C++ function which consumes them. Any mistakes here may cause very hard to read errors. 

##### Whole-Pose vs Block-Pair scoring

Two varieties of ScoreFunction are provided: whole-pose and block-pair scoring. In whole-pose scoring, energies are provided in sum for the whole of each structure in the PoseStack. In block-pair scoring, energies are provided between every pair of blocks in each of the structures as a NxN tensor. In block-pair scoring, one-body terms still return an NxN tensor with values being placed only on the diagonal.

##### Derivatives

Derivatives in `tmol` are calculated either automatically by `torch` for pure-torch score terms, or by a separate backward pass function for C++ score terms. 
