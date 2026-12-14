# 1. Task definition

Two plants in the same genus can look very similar. Can a classifier tell them apart from a single photograph, even when the photograph shows only a leaf or a flower? Accurate identification between look-alike species matters for citizen-science biodiversity monitoring and field safety, where misreading a close relative (such as wild versus garden *Papaver* or *Calendula*) leads to wrong records or unsafe foraging.

We study this question for 20 plant species. The input is a single field photograph of a flower, leaf, fruit, bark or whole plant. The model ranks the 20 species by predicted probability. We evaluate both its first choice and its top five suggestions, because a user in the field can compare a short list with the plant in front of them. The classifier always picks from these 20 species, even if a photograph shows a different plant.

Section 2 describes how the 20 species were chosen and how we evaluate the model.
