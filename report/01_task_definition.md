# 1. Task definition

Two plants in the same genus can look very similar. Can a classifier distinguish them from a single photograph, even when the photograph shows only a leaf or a flower?

We study this question for 20 plant species. The input is a field photograph of a flower, leaf, fruit, bark or whole plant. The model ranks the 20 species by predicted probability. We evaluate both its first choice and its five most likely suggestions, since a user could compare several candidates with the plant in front of them. The model always selects from these 20 species, even if the photograph shows a different one.

Section 2 describes how the 20 species were chosen and how we evaluate the model.
