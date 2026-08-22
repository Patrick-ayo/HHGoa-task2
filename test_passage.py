
from datasets import load_dataset
ds = load_dataset('parquet', data_files={'validation': 'https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/validation/hinval.parquet'}, split='validation', streaming=True)
sample = next(iter(ds))
p = sample['passages']
print('Type of p:', type(p))
print('Keys of p:', p.keys())
pt = p['passage_text']
print('Type of pt:', type(pt))
print('Length of pt:', len(pt) if hasattr(pt, '__len__') else 'No len')

