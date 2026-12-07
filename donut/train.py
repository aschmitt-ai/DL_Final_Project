"""Fine-tune Donut end to end on the medication-label dataset.

One epoch on all training images, 8 images per weight update:
    python donut/train.py --run donut_full_896 --lr 3e-5 --epochs 1

Writes runs/donut/<run>/train.log, metrics.jsonl and config.json, and keeps weights under
runs/donut/<run>/checkpoints/ (not committed). An interrupted run continues with --resume.
"""
import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import json
import math
import random
import re
import shutil
import signal
import sys
import time

import torch
from torch.utils.data import DataLoader

import common as C
from scoring import headline_metrics

VAL_SEED = 0  # the validation subset is the same for every run, whatever --seed is


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='run name; outputs go to runs/donut/<run>')
    p.add_argument('--image-size', type=int, default=C.NATIVE_SIZE)
    p.add_argument('--lr', type=float, default=3e-5, help='peak learning rate')
    p.add_argument('--epochs', type=float, default=1.0, help='passes over the (sub)set; ignored if --updates is set')
    p.add_argument('--updates', type=int, help='length of the schedule in weight updates')
    p.add_argument('--stop-after', type=int, help='stop early after this many updates, schedule unchanged')
    p.add_argument('--batch-size', type=int, default=1, help='images per forward pass')
    p.add_argument('--accum', type=int, default=8, help='forward passes per weight update')
    p.add_argument('--warmup', type=int, default=130, help='warmup length in weight updates')
    p.add_argument('--min-lr-ratio', type=float, default=0.05, help='floor of the schedule as a share of --lr')
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--clip', type=float, default=1.0, help='gradient norm clip')
    p.add_argument('--train-fraction', type=float, default=1.0, help='random share of the training set')
    p.add_argument('--train-limit', type=int, help='use only the first N training rows (smoke tests)')
    p.add_argument('--subset-seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--init-from', help='start from fine-tuned weights saved by an earlier run')
    p.add_argument('--resume', action='store_true', help='continue this run from its last checkpoint')
    p.add_argument('--val-images', type=int, default=200, help='validation images used for the loss curve')
    p.add_argument('--val-every', type=int, default=100, help='updates between validation losses, 0 = off')
    p.add_argument('--gen-images', type=int, default=100, help='validation images decoded for accuracy')
    p.add_argument('--gen-every', type=int, default=500, help='updates between decoded validations, 0 = off')
    p.add_argument('--report-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--min-free-gb', type=float, default=5, help='stop cleanly when the disk has less than this left')
    p.add_argument('--device')
    return p.parse_args(argv)


def lr_at(update, peak, total, warmup, min_ratio):
    """Linear warmup from the floor to the peak, then cosine decay back to the floor.

    `update` counts the weight updates already applied.
    """
    floor = peak * min_ratio
    if update < warmup:
        return floor + (peak - floor) * update / warmup
    progress = min((update - warmup) / max(total - warmup, 1), 1.0)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def training_order(n, total_images, seed):
    """Sample order for a whole run: a fresh permutation of the training set per epoch.

    It depends only on (n, seed), so a resumed run sees exactly the images it would have seen.
    """
    order, epoch = [], 0
    while len(order) < total_images:
        perm = list(range(n))
        random.Random(seed * 100_003 + epoch).shuffle(perm)
        order += perm
        epoch += 1
    return order[:total_images]


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        skip = p.ndim < 2 or 'relative_position_bias_table' in name  # biases, norms, position biases
        (no_decay if skip else decay).append(p)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]


@torch.no_grad()
def validation_loss(model, loader, device):
    """Teacher-forced cross-entropy per label token."""
    model.eval()
    total, tokens = 0.0, 0
    for batch in loader:
        labels = batch['labels'].to(device)
        loss = model(pixel_values=C.normalize_pixels(batch['pixel_values'], device), labels=labels).loss
        count = int((labels != -100).sum())
        total += loss.item() * count
        tokens += count
    model.train()
    return total / tokens


@torch.no_grad()
def validation_generation(model, tokenizer, dataset, loader, device):
    """Greedy decoding scored with the shared metrics."""
    model.eval()
    rows = []
    for batch in loader:
        pixels = C.normalize_pixels(batch['pixel_values'], device)
        for i, sequence in zip(batch['index'], C.generate_sequences(model, tokenizer, pixels, max_new_tokens=128)):
            row = dataset.rows[i]
            rows.append({'file_name': row['file_name'], 'output': C.sequence_to_output(sequence),
                         'answer': row['targets']})
    model.train()
    return headline_metrics(rows)


def truncate_logs(run_dir, update, images_per_update):
    """Drop log entries written after the checkpoint being resumed, so curves have no duplicates."""
    metrics = run_dir / 'metrics.jsonl'
    if metrics.exists():
        kept = [line for line in metrics.read_text().splitlines() if json.loads(line)['update'] <= update]
        metrics.write_text(''.join(line + '\n' for line in kept))
    log = run_dir / 'train.log'
    if log.exists():
        kept = []
        for line in log.read_text().splitlines():
            m = re.match(r'Iter (\d+):', line)
            if m is None or int(m.group(1)) <= update * images_per_update:
                kept.append(line)
        log.write_text(''.join(line + '\n' for line in kept))


def memory_gb(device):
    if device.type == 'mps':
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated() / 2**30
    return 0.0


def main():
    args = parse_args()
    run_dir = C.RUNS / args.run
    ckpt_dir = run_dir / 'checkpoints'
    last_path = ckpt_dir / 'last.pt'
    if (run_dir / 'train.log').exists() and not args.resume:
        sys.exit(f'{run_dir} already has a train.log; use --resume or pick another --run name')
    if args.resume and not last_path.exists():
        sys.exit(f'nothing to resume: {last_path} does not exist')
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = C.pick_device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.init_from:
        model, tokenizer = C.load_finetuned(args.init_from)
        if list(model.config.encoder.image_size) != [args.image_size, args.image_size]:
            sys.exit(f'--init-from was trained at {model.config.encoder.image_size}, not {args.image_size}')
    else:
        model, tokenizer = C.build_model(args.image_size)
    model.to(device).train()

    n_train_all = len(C.read_split('train'))
    if args.train_limit:
        train_indices = list(range(args.train_limit))
    elif args.train_fraction < 1:
        train_indices = C.subset_indices(n_train_all, args.train_fraction, args.subset_seed)
    else:
        train_indices = None
    train_set = C.LabelDataset('train', tokenizer, args.image_size, train_indices)

    val_indices = random.Random(VAL_SEED).sample(range(len(C.read_split('validation'))), args.val_images)
    val_set = C.LabelDataset('validation', tokenizer, args.image_size, val_indices)
    gen_set = C.LabelDataset('validation', tokenizer, args.image_size, val_indices[:args.gen_images])
    eval_loader = lambda ds: DataLoader(ds, batch_size=4, collate_fn=C.collate)

    images_per_update = args.batch_size * args.accum
    total_updates = args.updates or math.ceil(args.epochs * len(train_set) / images_per_update)
    stop_at = min(args.stop_after or total_updates, total_updates)
    order = training_order(len(train_set), total_updates * images_per_update, args.seed)

    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    state = {'update': 0, 'seconds': 0.0, 'peak_memory_gb': 0.0}
    if args.resume:
        ckpt = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        state = ckpt['state']
        truncate_logs(run_dir, state['update'], images_per_update)

    def log(line):
        print(line, flush=True)
        with open(run_dir / 'train.log', 'a') as f:
            f.write(line + '\n')

    def record(**values):
        with open(run_dir / 'metrics.jsonl', 'a') as f:
            f.write(json.dumps({'update': state['update'], 'images': state['update'] * images_per_update, **values}) + '\n')

    def save_last():
        tmp = last_path.with_suffix('.tmp')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'state': state}, tmp)
        tmp.replace(last_path)

    import transformers
    config = {**vars(args), 'total_updates': total_updates, 'images_per_update': images_per_update,
              'train_images': len(train_set), 'device': str(device), 'pretrained': C.PRETRAINED,
              'parameters': sum(p.numel() for p in model.parameters()),
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'vocab_size': len(tokenizer), 'torch': torch.__version__, 'transformers': transformers.__version__}
    (run_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    stop = {'requested': False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(requested=True))

    def validate(loss=True, generation=True):
        iters = state['update'] * images_per_update
        if loss and args.val_every:
            t = time.time()
            value = validation_loss(model, eval_loader(val_set), device)
            log(f'Iter {iters}: Val loss {value:.4f}, Val took {time.time() - t:.3f}s')
            record(val_loss=value)
        if generation and args.gen_every:
            t = time.time()
            m = validation_generation(model, tokenizer, gen_set, eval_loader(gen_set), device)
            log(f"Iter {iters}: Val decoded field accuracy {m['field_accuracy']:.4f}, whole-label accuracy "
                f"{m['whole_label_accuracy']:.4f}, parse failures {m['parse_failures']}/{m['n']}, "
                f"took {time.time() - t:.3f}s")
            record(val_field_accuracy=m['field_accuracy'], val_whole_label_accuracy=m['whole_label_accuracy'],
                   val_parse_failures=m['parse_failures'])
        if device.type == 'mps':
            torch.mps.empty_cache()

    if state['update'] == 0:
        log(f'Starting training..., iterations: {total_updates * images_per_update}')
        validate()  # the untrained starting point
    else:
        log(f"Resuming at iteration {state['update'] * images_per_update}")

    loader = DataLoader(train_set, batch_size=args.batch_size, sampler=order[state['update'] * images_per_update:],
                        num_workers=args.workers, collate_fn=C.collate, drop_last=True)
    batches = iter(loader)
    window_loss, window_updates, window_seconds = 0.0, 0, 0.0
    while state['update'] < stop_at and not stop['requested']:
        tick = time.time()
        lr = lr_at(state['update'], args.lr, total_updates, args.warmup, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        update_loss = 0.0
        for _ in range(args.accum):
            batch = next(batches)
            pixels = C.normalize_pixels(batch['pixel_values'], device)
            loss = model(pixel_values=pixels, labels=batch['labels'].to(device)).loss
            (loss / args.accum).backward()
            update_loss += loss.item() / args.accum
        if not math.isfinite(update_loss):
            log(f"Iter {(state['update'] + 1) * images_per_update}: loss is not finite, stopping")
            sys.exit(2)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        state['update'] += 1
        window_loss += update_loss
        window_updates += 1
        window_seconds += time.time() - tick
        done = state['update'] == stop_at
        if state['update'] % args.report_every == 0 or done:
            state['peak_memory_gb'] = max(state['peak_memory_gb'], memory_gb(device))
            speed = window_updates * images_per_update / window_seconds  # validation and saving excluded
            log(f"Iter {state['update'] * images_per_update}: Train loss {window_loss / window_updates:.8f}, "
                f"Learning Rate {lr:.3e}, It/sec {speed:.3f}, Peak mem {state['peak_memory_gb']:.3f} GB")
            record(train_loss=window_loss / window_updates, lr=lr, images_per_second=speed)
            window_loss, window_updates, window_seconds = 0.0, 0, 0.0
            if shutil.disk_usage(run_dir).free < args.min_free_gb * 2**30:
                log(f'Less than {args.min_free_gb:g} GB of disk left, stopping; continue with --resume')
                save_last()
                sys.exit(4)
        due = lambda every: bool(every) and (state['update'] % every == 0 or done)
        if due(args.val_every) or due(args.gen_every):
            validate(loss=due(args.val_every), generation=due(args.gen_every))
        state['seconds'] += time.time() - tick
        if state['update'] % args.save_every == 0 or done or stop['requested']:
            save_last()

    if stop['requested'] and state['update'] < stop_at:
        log(f"Interrupted at iteration {state['update'] * images_per_update}; continue with --resume")
        sys.exit(3)
    if state['update'] == total_updates:
        C.save_finetuned(model, tokenizer, ckpt_dir / 'final')
        last_path.unlink(missing_ok=True)
        log(f"Saved final weights to {(ckpt_dir / 'final').relative_to(C.REPO)}")
    else:
        log(f"Stopped after {state['update']} of {total_updates} updates as requested")
    summary = {'updates': state['update'], 'total_updates': total_updates, 'train_seconds': state['seconds'],
               'peak_memory_gb': state['peak_memory_gb'], 'finished': state['update'] == total_updates}
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
