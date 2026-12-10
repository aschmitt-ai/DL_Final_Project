"""Shared pieces of the Donut baseline: target sequence format, strict parser, data, model setup."""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from scoring import FIELDS, score

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'data' / 'dataset_tight'
RUNS = REPO / 'runs' / 'donut'
RESULTS = REPO / 'results' / 'donut'

PRETRAINED = 'naver-clova-ix/donut-base'
NATIVE_SIZE = 896  # every image in data/dataset_tight is 896x896
MAX_NEW_TOKENS = 256  # same generation budget as qwen_evaluation.py

# Donut emits a tag sequence instead of JSON text. Each tag below is one new decoder token.
TASK_START = '<s_medlabel>'
NULL = '<null/>'  # abstention: the field is occluded or unreadable
# Donut's vocabulary has "▁1" and pieces like "10" or "1%", but no bare "1". Text such as "0.1 MG"
# would become "0.<unk> MG" (97 of the 24,000 targets). This token stands in for that "1".
ONE = '<1/>'
NEW_TOKENS = [TASK_START, NULL, ONE] + [f'<s_{f}>' for f in FIELDS] + [f'</s_{f}>' for f in FIELDS]

# Strict schema: the six fields exactly once, in dataset order, nothing else. A value is either
# the null token or plain text without angle brackets (no target contains one).
_SEQUENCE_RE = re.compile(
    r'^\s*' + r'\s*'.join(rf'<s_{f}>\s*({re.escape(NULL)}|[^<>]*?)\s*</s_{f}>' for f in FIELDS) + r'\s*$',
    re.S)


def targets_to_sequence(targets):
    return ''.join(f'<s_{f}>{NULL if targets[f] is None else targets[f]}</s_{f}>' for f in FIELDS)


def sequence_to_targets(sequence):
    """Inverse of targets_to_sequence. Returns None when the sequence breaks the schema."""
    m = _SEQUENCE_RE.match(sequence)
    if m is None:
        return None
    return {f: (None if v == NULL else v) for f, v in zip(FIELDS, m.groups())}


def sequence_to_output(sequence):
    """Model text in the form the scoring expects: a JSON object with real nulls.

    A sequence that breaks the schema is passed through unchanged, so it is scored as a parse
    failure rather than being repaired.
    """
    targets = sequence_to_targets(sequence)
    return sequence if targets is None else json.dumps(targets)


def encode_sequence(tokenizer, sequence):
    """Token ids of a tag sequence (no start token, no end token).

    A "1" the vocabulary cannot express is encoded as the ONE token. Any other unknown text is an
    error, so a lossy target can never be trained on unnoticed.
    """
    enc = tokenizer(sequence, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc['input_ids'])
    for k, (start, end) in enumerate(enc['offset_mapping']):
        if ids[k] == tokenizer.unk_token_id:
            if sequence[start:end] != '1':
                raise ValueError(f'tokenizer cannot represent {sequence[start:end]!r} in {sequence!r}')
            ids[k] = tokenizer.convert_tokens_to_ids(ONE)
    return ids


def read_split(split):
    """Rows of annotations/<split>.jsonl: file_name, targets, template, occluded, ..."""
    with open(DATA / 'annotations' / f'{split}.jsonl') as f:
        return [json.loads(line) for line in f]


def subset_indices(n, fraction, seed=0):
    """Random subset of range(n). Subsets are nested: a smaller fraction is contained in a larger one."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return sorted(order[:round(n * fraction)])


def load_image(path, image_size=NATIVE_SIZE):
    """uint8 CHW tensor. Only resizes when image_size differs from the file (resolution ablation)."""
    img = Image.open(path).convert('RGB')
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


def normalize_pixels(pixels, device):
    """uint8 [0, 255] -> float [-1, 1], the mean 0.5 / std 0.5 scaling Donut was pretrained with."""
    return pixels.to(device).float().div_(255).sub_(0.5).div_(0.5)


class LabelDataset(Dataset):
    def __init__(self, split, tokenizer, image_size=NATIVE_SIZE, indices=None):
        rows = read_split(split)
        self.rows = rows if indices is None else [rows[i] for i in indices]
        self.split, self.tokenizer, self.image_size = split, tokenizer, image_size

    def __len__(self):
        return len(self.rows)

    def label_ids(self, i):
        sequence = targets_to_sequence(self.rows[i]['targets'])
        return encode_sequence(self.tokenizer, sequence) + [self.tokenizer.eos_token_id]

    def __getitem__(self, i):
        return {'pixel_values': load_image(DATA / self.split / self.rows[i]['file_name'], self.image_size),
                'labels': torch.tensor(self.label_ids(i)), 'index': i}


def collate(batch):
    """Pads labels with -100 so padding is ignored by the loss."""
    labels = torch.full((len(batch), max(len(b['labels']) for b in batch)), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, :len(b['labels'])] = b['labels']
    return {'pixel_values': torch.stack([b['pixel_values'] for b in batch]), 'labels': labels,
            'index': [b['index'] for b in batch]}


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _configure(model, tokenizer):
    # Labels do not contain the task start token: the model builds decoder inputs by shifting the
    # labels right and putting decoder_start_token_id first, which is also how generation starts.
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.decoder_start_token_id = tokenizer.convert_tokens_to_ids(TASK_START)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id
    model.generation_config.max_length = None
    model.generation_config.max_new_tokens = MAX_NEW_TOKENS


def build_model(image_size=NATIVE_SIZE, pretrained=PRETRAINED):
    """Pretrained Donut with the task tokens added. Returns (model, tokenizer)."""
    from transformers import AutoTokenizer, VisionEncoderDecoderConfig, VisionEncoderDecoderModel
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    tokenizer.add_tokens(NEW_TOKENS, special_tokens=True)
    config = VisionEncoderDecoderConfig.from_pretrained(pretrained)
    config.encoder.image_size = [image_size, image_size]
    model = VisionEncoderDecoderModel.from_pretrained(pretrained, config=config)
    model.decoder.resize_token_embeddings(len(tokenizer))
    _configure(model, tokenizer)
    return model, tokenizer


def load_finetuned(path):
    """Model and tokenizer saved by train.py. Returns (model, tokenizer)."""
    from transformers import AutoTokenizer, VisionEncoderDecoderModel
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = VisionEncoderDecoderModel.from_pretrained(path)
    _configure(model, tokenizer)
    return model, tokenizer


def save_finetuned(model, tokenizer, path):
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def decode_ids(tokenizer, ids, start_id):
    """Generated ids -> tag sequence text, without the start token, the end token and padding."""
    if ids and ids[0] == start_id:
        ids = ids[1:]
    if tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.eos_token_id)]
    ids = [i for i in ids if i != tokenizer.pad_token_id]
    return tokenizer.decode(ids, skip_special_tokens=False).replace(ONE, '1')


@torch.no_grad()
def generate_sequences(model, tokenizer, pixel_values, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy decoding. pixel_values are already normalized and on the model's device."""
    start_id = model.config.decoder_start_token_id
    start = torch.full((pixel_values.shape[0], 1), start_id, dtype=torch.long, device=pixel_values.device)
    out = model.generate(pixel_values=pixel_values, decoder_input_ids=start, max_new_tokens=max_new_tokens,
                         do_sample=False, num_beams=1, use_cache=True,
                         bad_words_ids=[[tokenizer.unk_token_id]])
    return [decode_ids(tokenizer, ids, start_id) for ids in out.tolist()]


def save_results(name, split, rows, seconds, **extra):
    """Writes results/donut/<name>_<split>.jsonl and _metrics.json, prints the usual summary.

    Rows are {file_name, output, answer}, the row format of qwen_evaluation.py.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f'{name}_{split}.jsonl', 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)
    m = {'run': name, 'split': split, **score(rows), 'seconds': seconds,
         'images_per_second': len(rows) / seconds, **extra}
    (RESULTS / f'{name}_{split}_metrics.json').write_text(json.dumps(m, indent=2) + '\n')
    print(f'run: {name}  split: {split}')
    print(f"total time: {seconds:.3f}s")
    print(f"n={m['n']} parse failures: {m['parse_failures']}")
    print(f"field accuracy: {m['field_accuracy']:.3f}")
    print(f"whole-label accuracy: {m['whole_label_accuracy']:.3f}")
    print(f"abstention recall: {m['abstention_recall']:.3f}")
    print(f"abstention precision: {m['abstention_precision']:.3f}")
    print(f"clinical error rate: {m['clinical_error_rate']:.3f}")
    return m
