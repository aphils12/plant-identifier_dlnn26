"""Select species and prepare the image datasets.
Run python -m src.data from the repository root to check the saved selection."""
import sys

import pandas as pd

from src import config

ORGANS = config.ORGANS
MIN_EVAL = 100   # minimum per species in each of the validation and test sets
TRAIN_CAP = config.TRAIN_CAP
SEED = config.SEED


def candidate_species(meta, species, organs=ORGANS, min_eval=MIN_EVAL):
    # Exclude duplicate names and genera with overlapping labels such as 'Lavandula spp.'
    spp = species[species['species'].str.endswith('spp.')]
    repeated = species[species['species'].duplicated(keep=False)]
    ok = species[~species['species_id'].isin(spp['species_id'])
                 & ~species['species_id'].isin(repeated['species_id'])
                 & ~species['genus'].isin(spp['genus'])]

    # Count selected plant organs separately in each split.
    df = meta[meta['organ'].isin(organs) & meta['species_id'].isin(ok['species_id'])]
    counts = df.pivot_table(index='species_id', columns='split', values='PN_hash',
                            aggfunc='count', fill_value=0)
    counts = counts.join(ok.set_index('species_id')[['species', 'genus', 'family']])

    # Both evaluation sets must meet the minimum for each species.
    return counts[(counts['val'] >= min_eval) & (counts['test'] >= min_eval)]


def select_species(meta, species, organs=ORGANS, min_eval=MIN_EVAL):
    """Choose the two eligible species with the most training images in each genus.
    Keep each pair together so their labels are consecutive."""
    cand = candidate_species(meta, species, organs, min_eval)
    cand = cand.sort_values('train', ascending=False)
    pairs = [g.index[:2].tolist() for _, g in cand.groupby('genus') if len(g) >= 2]
    pairs.sort(key=lambda p: cand.loc[p[1], 'train'], reverse=True)
    return [s for p in pairs for s in p]


def build_selection(meta, species, species_ids, organs=ORGANS, train_cap=TRAIN_CAP, seed=SEED):
    """Limit training images per species and keep all eligible validation and test images."""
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


# Keep pixel values between 0 and 255. Each model scales its own inputs.

def load_selection(selection_csv=None, data_root=None, species_ids=None):
    """Add the image path and numeric label to each row of selection.csv.
    The position in species_ids determines the label used by the model."""
    species_ids = list(config.SPECIES if species_ids is None else species_ids)
    sel = pd.read_csv(config.SELECTION_CSV if selection_csv is None else selection_csv)
    root = str(config.DATA_ROOT if data_root is None else data_root)
    sel['file'] = root + '/' + sel['path']
    sel['label'] = sel['species_id'].map({s: i for i, s in enumerate(species_ids)})
    return sel


def class_names(sel, species_ids=None):
    """Species names in label order (0-19)."""
    species_ids = list(config.SPECIES if species_ids is None else species_ids)
    names = sel.drop_duplicates('species_id').set_index('species_id')['species']
    return [names[s] for s in species_ids]


def seen_photographer(sel, frame):
    """Flag photographs whose author has training images of the same species.
    A false value can still refer to an author who photographed other species.

    Source: D1.5 ("Evaluation": the partial photographer leak).
    """
    train = sel[sel['split'] == 'train']
    pairs = set(zip(train['species_id'], train['author']))
    return pd.Series([(s, a) in pairs for s, a in zip(frame['species_id'], frame['author'])],
                     index=frame.index, name='seen_photographer')


def make_datasets(img_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE, splits=('train', 'val'),
                  sel=None, seed=config.SEED, cache=True, allow_test=False):
    """Build a dataset for each requested split. The test set requires allow_test=True.
    Only training images are shuffled. Validation and test predictions therefore
    match the row order in the corresponding metadata table.

    Source: DECISIONS D2.1 (official split; the test set is used once, task 3.6).
    """
    if 'test' in splits and not allow_test:
        raise ValueError("The test set is used only once, for the final model (task 3.6). "
                         "Pass allow_test=True only for that final evaluation.")
    import tensorflow as tf

    sel = load_selection() if sel is None else sel

    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (img_size, img_size))
        img = tf.cast(tf.round(img), tf.uint8)   # uint8 so the cache fits in memory
        return img, label

    out = DatasetDict()
    for split in splits:
        df = sel[sel['split'] == split].reset_index(drop=True)
        ds = tf.data.Dataset.from_tensor_slices((df['file'].values, df['label'].values))
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        # Cache before shuffling so training can use a different order each epoch.
        if cache:
            ds = ds.cache()
        if split == 'train':
            ds = ds.shuffle(len(df), seed=seed)
        out[split] = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        out.frames[split] = df
    return out


class DatasetDict(dict):
    """Store each dataset alongside its image metadata in .frames."""

    def __init__(self):
        super().__init__()
        self.frames = {}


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
