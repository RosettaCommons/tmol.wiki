# Overview

`tmol,` like Rosetta before it, is residue-centric*. Molecules are represented as collections of residues (TODO: Do we want to use the word residue, or should we use block?). Each residue is one of several "residue types." Residue types comprise a set of atoms, the properties of those atoms, the chemical bonds between those atoms, and the inter-residue chemical bonds that will join residues together. The molecular system records the residue type for each residue, the coordinates of each atom, and how each residue is connected (or not connected) to other residues.

Scoring is computed on a residue-single- and residue-pair basis. Scores can be reported either for entire structures or broken down on a per-residue-pair basis. 


*`tmol` generalizes "residue," which denotes certain molecules (e.g. glucose), into "blocks," which may be whole residues or may be smaller parts of those residues. This future-proofing will allow us to eventually optimize separately the several, essentially independent hydroxyl groups on a single glucose residue. For now, "block" and "residue" are interchangeable.

## Development Workflow

`tmol` uses Test-Driven Development. If you are writing `tmol` code, you should start by writing test cases for your code. [Testing](Testing)

# Committing
tmol uses pre-commit hooks to ensure uniform code formatting. These pre-commit hooks run 'clang-format' and 'black'. If your code needed reformatting, the initial commit will fail, and clang/black will reformat your code. You can see these changes via git diff, and you can re-add the files to accept the new formatting before committing again.

# Submitting changes to master
All changes to master should be performed via pull request flow, with a PR serving as a core point of development, discussion, testing and review. We close pull requests via squash or rebase, so that master contains a tidy, linear project history.

A pull request should land as an "atomic" unit of work, representing a single set of related changes. A larger feature may span multiple pull requests, however each pull request should stand alone. If a request appears to be growing "too large" to review, utilize a stacked pull to partition the work.

# Automated Testing
We maintain an automated test suite executed via buildkite. The test suite must always be passing for master, and is available for any open branch via pull request. By default, the test suit will run on any PR
