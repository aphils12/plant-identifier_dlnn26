# 1. Task definition

Two plants in the same genus can look very similar. Can a classifier distinguish them from a single photograph, even when the photograph shows only a leaf or a flower?

We study this question for 20 plant species. The input is a field photograph of a flower, leaf, fruit, bark or whole plant. The model ranks the 20 species by predicted probability. We evaluate both its first choice and its five most likely suggestions, since a user could compare several candidates with the plant in front of them. The model always selects from these 20 species, even if the photograph shows a different one.

## Data and scope

Pl@ntNet-300K (Garcin et al., 2021, version 2) contains 306,087 photographs of 1,000 species. The median is only 28 photographs per species. To compare performance across species, we required at least 100 photographs of each species in each of the validation and test sets. This limits our conclusions to species with relatively many photographs.

For each genus with at least two eligible species, we selected the two with the most training photographs. This gave us ten pairs, including *Papaver rhoeas* and *Papaver somniferum*. We can therefore measure how often the classifier confuses a species with the other member of its pair. The photographs also vary in composition. In 33 of the 100 photographs we inspected, the background occupied more than half the frame.

We kept the original split and limited the training set to 1,000 photographs per species. The resulting 4.7 GB subset fits in a Google Colab session and contains 19,885 training, 7,243 validation and 7,250 test photographs. The test set contains between 111 and 766 photographs per species. We use macro-F1 as our main measure because it gives each species equal weight.
