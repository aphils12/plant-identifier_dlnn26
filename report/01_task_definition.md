# 1. Task definition

Two plants in the same genus can look very similar. Can a classifier tell them apart from a single photograph, even when the photograph shows only a leaf or a flower? Accurate identification between look-alike species matters for citizen-science biodiversity monitoring and field safety, where misreading a close relative (such as wild versus garden *Papaver* or *Calendula*) leads to wrong records or unsafe foraging.

We study this question for 20 plant species. The input is a single field photograph of a flower, leaf, fruit, bark or whole plant. The model ranks the 20 species by predicted probability. We evaluate both its first choice and its top five suggestions, because a user in the field can compare a short list with the plant in front of them. The classifier always picks from these 20 species, even if a photograph shows a different plant.

## Data and scope

Pl@ntNet-300K (Garcin et al., 2021, version 2) contains 306,087 photographs of 1,000 species, with a median of only 28 photographs per species. To avoid cherry-picking, we fixed a four-step selection rule before any modelling: (1) exclude genus-only labels (`spp.`), duplicate names and non-plant organs (`other`, `branch`, `scan`); (2) keep species with at least 100 validation and 100 test photographs; (3) for every genus with at least two eligible species, pick the two with the most training images; and (4) cap training at 1,000 photographs per species (seed 42).

This rule gave ten same-genus pairs (*Calendula*, *Cirsium*, *Cucurbita*, *Hypericum*, *Lamium*, *Papaver*, *Petrosedum*, *Sedum*, *Tradescantia*, *Trifolium*), allowing us to measure how often a model confuses close relatives. Background clutter is common: in 33 of 100 photographs we inspected, the background covered more than half the frame. Keeping the official split yields a 4.7 GB subset that fits in Google Colab: 19,885 training (1,000 per species except *Cucurbita maxima* with 885), 7,243 validation and 7,250 test photographs (111 to 766 per species in test).
