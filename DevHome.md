# Overview

`tmol,` like Rosetta before it, is residue-centric*. Molecules are represented as collections of residues (TODO: Do we want to use the word residue, or should we use block?). Each residue is one of several "residue types." Residue types comprise a set of atoms, the properties of those atoms, the chemical bonds between those atoms, and the inter-residue chemical bonds that will join residues together. The molecular system records the residue type for each residue, the coordinates of each atom, and how each residue is connected (or not connected) to other residues.

Scoring is computed on a residue-single- and residue-pair basis. Scores can be reported either for entire structures or broken down on a per-residue-pair basis. 


*`tmol` generalizes "residue," which denotes certain molecules (e.g. glucose), into "blocks," which may be whole residues or may be smaller parts of those residues. This future-proofing will allow us to eventually optimize separately the several, essentially independent hydroxyl groups on a single glucose residue. For now, "block" and "residue" are interchangeable.