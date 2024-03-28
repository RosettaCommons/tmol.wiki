# Architecture

`tmol` breaks molecules down into sub-structures called 'blocks' (a generalization of the concept of 'residue' from Rosetta). Each residue is one of several "block types". Block types comprise a set of atoms, the properties of those atoms, the chemical bonds between those atoms, and the inter-block chemical bonds that will join blocks together. The molecular system records the block type for each block, the coordinates of each atom, and how each block is connected (or not connected) to other blocks.

Scoring is computed on a block-single and block-pair basis. Scores can be reported either for entire structures or broken down on a per-block-pair basis. 

# Using `tmol`

## Standalone

#### Create a PoseStack from a PDB file
```
import tmol
pose_stack_from_pdb('1ubq.pdb')
```

#### Create a ScoreFunction and score a PoseStack
```
    sfxn = tmol.beta2016_score_function(pose_stack.device)

    scorer = sfxn.render_whole_pose_scoring_module(pose_stack)

    print(scorer(pose_stack.coords))
```

#### Create a Minimizer and run it on a PoseStack with our ScoreFunction
```
    start_coords = pose_stack.coords.clone()
    pose_stack.coords[:] = start_coords

    cart_sfxn_network = tmol.cart_sfxn_network(sfxn, pose_stack)
    optimizer = tmol.lbfgs_armijo(cart_sfxn_network.parameters())

    cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)


    def closure():
        optimizer.zero_grad()
        E = cart_sfxn_network().sum()
        E.backward()
        return E

    optimizer.step(closure)

    cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)
```


## RosettaFold2

To use `tmol` within RosettaFold2, first install `tmol` into the RF2 conda environment:

```
    # Activate your RF2 conda environment
    conda install cuda -c nvidia
    cd <your local tmol repository root directory>
    pip install -e .
```
>[!NOTE]
>This has been tested on Ubuntu 20.04 - other platforms should work but are currently untested.

Example usage from within RosettaFold2:

#### Create a PoseStack
```
    seq, xyz, chainlens = rosettafold2_model.infer(sequence)

    pose_stack = tmol.pose_stack_from_rosettafold2(seq[0], xyz[0], chainlens[0])
```





>[!WARNING]
>You must call `torch.set_grad_enabled(True)` if you wish to use the `tmol` minimizer, as by default RF2 has grad disabled during inference. 

>[!NOTE]
>Hydrogens and OXT coordinates from the terminal residues in RosettaFold are not preserved across the RF2<->tmol interface.

## OpenFold


## Development Workflow

`tmol` uses Test-Driven Development. If you are writing `tmol` code, [you should start by writing test cases for your code](Testing#writing-tests).

### Committing
tmol uses pre-commit hooks to ensure uniform code formatting. These pre-commit hooks run `clang-format` and `black`. If your code needed reformatting, the initial commit will fail, and clang/black will reformat your code. You can see these changes via `git diff`, and you can `git add` the files to accept the new formatting before committing again.

### Submitting changes to master
All changes to master should be performed via pull request flow, with a PR serving as a core point of development, discussion, testing and review. We close pull requests via squash or rebase, so that master contains a tidy, linear project history.

A pull request should land as an "atomic" unit of work, representing a single set of related changes. A larger feature may span multiple pull requests, however each pull request should stand alone. If a request appears to be growing "too large" to review, utilize a stacked pull to partition the work.

### Automated Testing
We maintain an automated test suite executed via buildkite. The test suite must always be passing for master, and is available for any open branch via pull request. By default, the test suit will run on any PR




