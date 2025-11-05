# download_imdb_hf.py
# Downloads the Hugging Face 'imdb' dataset and writes a combined CSV to data/imdb_50k.csv
from datasets import load_dataset
import pandas as pd
from pathlib import Path

out_dir = Path('data')
out_dir.mkdir(exist_ok=True)
print('Downloading IMDb dataset (this may take a minute)...')
ds = load_dataset('imdb')
# ds has 'train' and 'test' splits; combine
train = ds['train'].to_pandas()
test = ds['test'].to_pandas()
full = pd.concat([train, test], ignore_index=True)
# Hugging Face columns: 'text' and 'label' (0 negative, 1 positive)
full = full.rename(columns={'text': 'review', 'label': 'sentiment'})
# Map sentiment to readable strings
full['sentiment'] = full['sentiment'].map({0: 'negative', 1: 'positive'})
out_path = out_dir / 'imdb_50k.csv'
full.to_csv(out_path, index=False)
print('Saved CSV to', out_path)
print('Rows:', len(full))
