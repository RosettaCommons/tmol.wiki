#### Blocks
`tmol` breaks poses down into sub-structures called 'blocks' (a generalization of the concept of 'residue' from Rosetta). Each block is one of several "block types". Block types comprise a set of atoms, the properties of those atoms, the chemical bonds between those atoms, and the inter-block chemical bonds that will join blocks together. The molecular system records the block type for each block, the coordinates of each atom, and how each block is connected (or not connected) to other blocks.

Each "Pose" in the stack can hold as many residues as desired

>[!NOTE] 
>`tmol` will be more efficient in computing scores for systems that are approximately the same size than for systems that have very different sizes) and these blocks can be bonded together into one or more chains. 

`PoseStack` contains a class that holds the residue-type data for its residues. Most users will not interact directly with this class, but it is good to be aware that it is there. This class, `PackedBlockTypes`, is built from a collection of `RefinedResidueType` objects that are constructed either from `tmol`'s default set of residue types, described in a `.yaml` file, or that are created programmatically by enterprising developers. Most users will be content to interact with the `PackedBlockTypes` object returned by `tmol.default_packed_block_types()` if they want to think about this class at all. The `PackedBlockTypes` object will be used to cache energy-term-specific data that is needed during energy evaluation, and the creation of this data can be somewhat slow; thus, it is most efficient to share a single `PackedBlockTypes` object between multiple `PoseStacks`.

The coordinates of a `PoseStack` can be modified after construction; however, all other data members must be left unaltered. If you want to modify the residue type information for an existing PoseStack, you should construct a new `PoseStack` object instead.