"""Species selection and train/val/test lists, from the Pl@ntNet-300K metadata.

Run it from the repo root to rebuild and check the selection:
    python -m src.data data/raw
(the folder must have plantnet300K_metadata.csv and species_metadata.csv from Zenodo)
"""
import sys

import pandas as pd

ORGANS = ['flower', 'leaf', 'fruit', 'habit', 'bark']
MIN_EVAL = 100   # min images per species in val and in test, so per-species F1 is reliable
TRAIN_CAP = 1000
SEED = 42


def candidate_species(meta, species, organs=ORGANS, min_eval=MIN_EVAL):
    # Step 1: remove 'spp.' classes, repeated names and the genera that have a 'spp.' class
    # (e.g. Lavandula spp. overlaps with the other Lavandula species)
    spp = species[species['species'].str.endswith('spp.')]
    repeated = species[species['species'].duplicated(keep=False)]
    ok = species[~species['species_id'].isin(spp['species_id'])
                 & ~species['species_id'].isin(repeated['species_id'])
                 & ~species['genus'].isin(spp['genus'])]

    # Step 2: count images per species and split, only for our organs
    df = meta[meta['organ'].isin(organs) & meta['species_id'].isin(ok['species_id'])]
    counts = df.pivot_table(index='species_id', columns='split', values='PN_hash',
                            aggfunc='count', fill_value=0)
    counts = counts.join(ok.set_index('species_id')[['species', 'genus', 'family']])

    # Step 3: keep species with at least min_eval images in val and in test
    return counts[(counts['val'] >= min_eval) & (counts['test'] >= min_eval)]


def select_species(meta, species, organs=ORGANS, min_eval=MIN_EVAL):
    """The 2 species with more train images in each genus that has 2 or more candidates.

    Returns the species_ids in pairs: [A1, B1, A2, B2, ...], so the pair of label i is i ^ 1.
    Pairs are sorted by the train images of their smaller species (largest first).
    """
    cand = candidate_species(meta, species, organs, min_eval)
    cand = cand.sort_values('train', ascending=False)
    pairs = [g.index[:2].tolist() for _, g in cand.groupby('genus') if len(g) >= 2]
    pairs.sort(key=lambda p: cand.loc[p[1], 'train'], reverse=True)
    return [s for p in pairs for s in p]


def build_selection(meta, species, species_ids, organs=ORGANS, train_cap=TRAIN_CAP, seed=SEED):
    """One row per image: max train_cap train images per species, all val and test images."""
    df = meta[meta['species_id'].isin(species_ids) & meta['organ'].isin(organs)]

    train = df[df['split'] == 'train'].sample(frac=1, random_state=seed)
    train = train[train.groupby('species_id').cumcount() < train_cap]

    sel = pd.concat([train, df[df['split'] != 'train']])
    sel = sel.sort_values(['split', 'species_id', 'PN_hash'])
    sel['path'] = ('images/' + sel['split'] + '/' + sel['species_id'].map('{:04d}'.format)
                   + '/' + sel['PN_hash'] + '.jpg')
    sel = sel.merge(species[['species_id', 'species', 'genus']], on='species_id')
    return sel.reset_index(drop=True)


def check_selection(sel):
    """Raise an error if the same image or the same observation is in two splits."""
    assert not sel['PN_hash'].duplicated().any(), 'repeated images'
    n_splits = sel.groupby('PN_observation_id')['split'].nunique()
    leaks = n_splits[n_splits > 1]
    assert leaks.empty, f'{len(leaks)} observations in more than one split'


def split_counts(sel, species_ids):
    """Images per species and split, in the order of species_ids."""
    counts = sel.pivot_table(index='species_id', columns='split', values='PN_hash', aggfunc='count')
    counts = counts.loc[species_ids, ['train', 'val', 'test']]
    names = sel.drop_duplicates('species_id').set_index('species_id')['species']
    counts.index = [names[s] for s in species_ids]
    return counts


if __name__ == '__main__':
    raw = sys.argv[1] if len(sys.argv) > 1 else 'data/raw'
    meta = pd.read_csv(raw + '/plantnet300K_metadata.csv')
    species = pd.read_csv(raw + '/species_metadata.csv')

    species_ids = select_species(meta, species)
    print('species_ids =', species_ids)

    sel = build_selection(meta, species, species_ids)
    check_selection(sel)
    print(sel['split'].value_counts().to_dict())
    print(split_counts(sel, species_ids))

    # Same as data/selection.csv (the split used by all the models)?
    saved = pd.read_csv('data/selection.csv')
    print('same as data/selection.csv:', saved.equals(sel))
