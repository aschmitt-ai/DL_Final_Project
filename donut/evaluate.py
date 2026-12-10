"""Run a fine-tuned Donut on a split and score it with the shared metrics.

    python donut/evaluate.py --run donut_full_896 --split validation test

Writes results/donut/<name>_<split>.jsonl (file_name, output, answer: the same row format as
qwen_evaluation.py, plus the raw tag sequence) and results/donut/<name>_<split>_metrics.json.
"""
import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import time

from torch.utils.data import DataLoader
from tqdm import tqdm

import common as C


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', help='evaluate runs/donut/<run>/checkpoints/final')
    p.add_argument('--checkpoint', help='or: a directory saved by train.py')
    p.add_argument('--name', help='name used for the output files (default: the run name)')
    p.add_argument('--split', nargs='+', default=['validation', 'test'], choices=['train', 'validation', 'test'])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, help='only the first N rows (smoke tests); output files get a suffix')
    p.add_argument('--device')
    args = p.parse_args()
    if bool(args.run) == bool(args.checkpoint):
        p.error('give exactly one of --run and --checkpoint')
    checkpoint = args.checkpoint or C.RUNS / args.run / 'checkpoints' / 'final'
    name = args.name or args.run
    if name is None:
        p.error('--name is required with --checkpoint')
    if args.limit:
        name += f'_first{args.limit}'

    device = C.pick_device(args.device)
    model, tokenizer = C.load_finetuned(checkpoint)
    model.to(device).eval()
    image_size = model.config.encoder.image_size[0]

    for split in args.split:
        indices = list(range(args.limit)) if args.limit else None
        dataset = C.LabelDataset(split, tokenizer, image_size, indices)
        loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=C.collate, num_workers=2)
        rows, start = [], time.perf_counter()
        for batch in tqdm(loader, desc=f'{name} {split}'):
            pixels = C.normalize_pixels(batch['pixel_values'], device)
            for i, sequence in zip(batch['index'], C.generate_sequences(model, tokenizer, pixels)):
                row = dataset.rows[i]
                rows.append({'file_name': row['file_name'], 'output': C.sequence_to_output(sequence),
                             'answer': row['targets'], 'sequence': sequence})
        C.save_results(name, split, rows, time.perf_counter() - start, image_size=image_size, device=str(device))


if __name__ == '__main__':
    main()
