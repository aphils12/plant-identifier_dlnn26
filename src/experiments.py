"""Experiment log: one row per training run."""
import os
from datetime import datetime

import pandas as pd


def log_experiment(log_path, **row):
    # Keep earlier runs so repeated experiments can be compared.
    row = {'date': datetime.now().strftime('%Y-%m-%d %H:%M'), **row}
    df = pd.DataFrame([row])
    if os.path.exists(log_path):
        df = pd.concat([pd.read_csv(log_path), df], ignore_index=True)
    df.to_csv(log_path, index=False)
    return df
