## Overview

The central focus `tmol` is the [PoseStack](PoseStack) - a batch of structures. At its heart, `tmol` is a library for creating, evaluating, manipulating, and exporting PoseStacks.

### Creating PoseStacks

PoseStacks are created from an intermediate structure batch representation, the [CanonicalForm](CanonicalForm). The CanonicalForm allows `tmol` to have a common representation of structure data from a variety of sources, and is paired with a [PackedBlockTypes](Block#packedblocktypes) object and a [CanonicalOrdering]() object that are specific to that data source.

Because `tmol` represents structures with a higher chemical granularity than most other ML packages, it has to resolve the chemical structure of the molecules coming into it from other sources. Even the process of reading in a PDB file requires this chemical type resolution.
 
The chemical type resolution step for creating a PoseStack requires 3 objects:



## Database

The `tmol` database defines chemical block types, patches, and score term data. 

`tmol` comes bundled with a default database that includes the base amino acids and cterm and nterm variant patches.

#### Extending the Database

## Python, C++, and CUDA

`tmol` is primarily written in Python, with C++/CUDA being used to write optimized low level code for specific operations (most [EnergyTerms](EnergyTerm), for example). C++ functions are exported to Python by `pybind`.

When C++/CUDA is used, both a CPU and a CUDA version are compiled. This compilation is done Just-In-Time (JIT) by `Ninja` when used. `tmol` makes use of a 'diamond' structure to share the implementation code between C++/CUDA. Note that this means implementation code may only use functions that are available both in C++17 and CUDA (critically, things like `std::cout` are missing). 

>[!WARNING]
>There is currently a bug in the CUDA compilation where the JIT compiling may fail to recognize updates to the code. If you notice a difference between the behavior of your C++ and CUDA implementations, you may need to delete the local cached object files to force a recompile. 






#### TODO
* The [ScoreFunction](ScoreFunction) - A function that will evaluate a PoseStack with one or more ScoreTerms.
* The [Minimizer](Minimizer) - A gradient-descent algorithm that modifies degrees-of-freedom of a PoseStack to minimize the value of a ScoreFunction.