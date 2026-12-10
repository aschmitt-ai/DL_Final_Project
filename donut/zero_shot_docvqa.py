"""Zero-shot baseline: Donut fine-tuned on DocVQA, asked one question per field.

    python donut/zero_shot_docvqa.py --pilot 100                # choose input size and wording
    python donut/zero_shot_docvqa.py --split validation test    # run the chosen configuration

Nothing is trained on our data. Each image is encoded once and the questions are decoded
against that encoding. An empty answer becomes null; the model has no other way to abstain.

The input size and the question wording were chosen with --pilot on the first 100 validation
images (results/donut/donut_docvqa_pilot.json): the size with the best mean accuracy over
fields, then for each field the best wording at that size. The test split was not used.
"""
import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import json
import time

import torch
from PIL import Image
from tqdm import tqdm

import common as C
from scoring import FIELDS, normalize_answers

MODEL = 'naver-clova-ix/donut-base-finetuned-docvqa'
NAME = 'donut_docvqa_zero_shot'
MAX_ANSWER_TOKENS = 96  # the DocVQA decoder has 128 positions, the prompts use under 25

# Pilot candidates. 'default' is the checkpoint's own preprocessing (short side scaled to 1920,
# padded to 2560x1920); a number feeds the image at that size with no padding.
CANDIDATE_SIZES = ['default', 896, 1280]
CANDIDATE_QUESTIONS = {
    'patient_name': ["What is the patient's name?", 'What is the name of the patient?',
                     'Who is this prescription for?'],
    'medication_name': ['What is the name of the medication?', 'What is the name of the drug?',
                        'Which medication is this?'],
    'strength': ['What is the strength of the medication?', 'What is the dosage strength?',
                 'What is the dose?'],
    'sig': ['What are the directions for use?', 'What are the instructions?',
            'How should this medication be taken?'],
    'quantity': ['What is the quantity?', 'What is the QTY?', 'How many were dispensed?'],
    'refills_remaining': ['How many refills are remaining?', 'How many refills are left?',
                          'What is the number of refills?'],
}

# Chosen by the pilot.
IMAGE_SIZE = 'default'
QUESTIONS = {
    'patient_name': "What is the patient's name?",
    'medication_name': 'What is the name of the medication?',
    'strength': 'What is the dosage strength?',
    'sig': 'What are the instructions?',
    'quantity': 'How many were dispensed?',
    'refills_remaining': 'How many refills are left?',
}


class DocVQA:
    def __init__(self, device):
        from transformers import DonutProcessor, VisionEncoderDecoderModel
        self.device = device
        self.processor = DonutProcessor.from_pretrained(MODEL)
        self.tokenizer = self.processor.tokenizer
        self.model = VisionEncoderDecoderModel.from_pretrained(MODEL).to(device).eval()
        self.model.generation_config.max_length = None
        self.stop_ids = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids('</s_answer>')}

    def encode(self, paths, image_size):
        if image_size == 'default':
            images = [Image.open(p).convert('RGB') for p in paths]
            pixels = self.processor.image_processor(images, return_tensors='pt').pixel_values.to(self.device)
        else:
            pixels = C.normalize_pixels(torch.stack([C.load_image(p, image_size) for p in paths]), self.device)
        return self.model.encoder(pixel_values=pixels), list(pixels.shape[-2:])

    def ask(self, encoded, question, batch):
        """One answer (or None) per image in the batch."""
        prompt = self.tokenizer(f'<s_docvqa><s_question>{question}</s_question><s_answer>',
                                add_special_tokens=False).input_ids
        out = self.model.generate(encoder_outputs=encoded,
                                  decoder_input_ids=torch.tensor([prompt] * batch, device=self.device),
                                  max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False, num_beams=1,
                                  pad_token_id=self.tokenizer.pad_token_id,
                                  eos_token_id=self.tokenizer.eos_token_id,
                                  bad_words_ids=[[self.tokenizer.unk_token_id]])
        answers = []
        for ids in out.tolist():
            ids = ids[len(prompt):]
            stops = [k for k, token in enumerate(ids) if token in self.stop_ids]
            text = self.tokenizer.decode(ids[:stops[0]] if stops else ids, skip_special_tokens=True).strip()
            answers.append(text or None)
        return answers


def batches(rows, size, desc):
    for k in tqdm(range(0, len(rows), size), desc=desc):
        yield rows[k:k + size]


@torch.no_grad()
def pilot(docvqa, n, batch_size):
    rows = C.read_split('validation')[:n]
    correct = {str(s): {f: [0] * len(qs) for f, qs in CANDIDATE_QUESTIONS.items()} for s in CANDIDATE_SIZES}
    for size in CANDIDATE_SIZES:
        for chunk in batches(rows, batch_size, f'pilot size={size}'):
            encoded, _ = docvqa.encode([C.DATA / 'validation' / r['file_name'] for r in chunk], size)
            for f, questions in CANDIDATE_QUESTIONS.items():
                for k, question in enumerate(questions):
                    for r, a in zip(chunk, docvqa.ask(encoded, question, len(chunk))):
                        correct[str(size)][f][k] += normalize_answers(a, f) == normalize_answers(r['targets'][f], f)
    accuracy = {s: {f: [c / len(rows) for c in counts] for f, counts in by_field.items()}
                for s, by_field in correct.items()}
    mean_best = {s: sum(max(accuracy[s][f]) for f in FIELDS) / len(FIELDS) for s in accuracy}
    best_size = max(mean_best, key=mean_best.get)  # ties go to the first candidate
    chosen = {f: CANDIDATE_QUESTIONS[f][accuracy[best_size][f].index(max(accuracy[best_size][f]))] for f in FIELDS}
    result = {'model': MODEL, 'split': 'validation', 'n': len(rows), 'candidate_questions': CANDIDATE_QUESTIONS,
              'accuracy': accuracy, 'mean_of_best_per_field': mean_best,
              'chosen_image_size': best_size, 'chosen_questions': chosen}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'donut_docvqa_pilot.json').write_text(json.dumps(result, indent=2) + '\n')
    for s in accuracy:
        print(f'size={s}: mean of best per field {mean_best[s]:.3f}')
        for f in FIELDS:
            print(f'   {f:18s} ' + '  '.join(f'{a:.2f}' for a in accuracy[s][f]))
    print('chosen size:', best_size)
    print('chosen questions:', json.dumps(chosen, indent=2))


@torch.no_grad()
def evaluate(docvqa, split, limit, batch_size, name):
    rows_in = C.read_split(split)[:limit]
    rows, start = [], time.perf_counter()
    for chunk in batches(rows_in, batch_size, f'{name} {split}'):
        encoded, shape = docvqa.encode([C.DATA / split / r['file_name'] for r in chunk], IMAGE_SIZE)
        answers = {f: docvqa.ask(encoded, QUESTIONS[f], len(chunk)) for f in FIELDS}
        for k, r in enumerate(chunk):
            rows.append({'file_name': r['file_name'], 'output': json.dumps({f: answers[f][k] for f in FIELDS}),
                         'answer': r['targets']})
    C.save_results(name, split, rows, time.perf_counter() - start, model=MODEL, questions=QUESTIONS,
                   image_size=shape, batch_size=batch_size, device=str(docvqa.device))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pilot', type=int, help='compare sizes and wordings on the first N validation images')
    p.add_argument('--split', nargs='+', default=['validation', 'test'], choices=['train', 'validation', 'test'])
    p.add_argument('--batch-size', type=int, default=1,
                   help='images per batch; the default preprocessing makes each one 2560x1920, which is heavy on GPU memory')
    p.add_argument('--limit', type=int, help='only the first N rows (smoke tests); output files get a suffix')
    p.add_argument('--device')
    args = p.parse_args()
    docvqa = DocVQA(C.pick_device(args.device))
    if args.pilot:
        pilot(docvqa, args.pilot, args.batch_size)
        return
    for split in args.split:
        evaluate(docvqa, split, args.limit, args.batch_size, NAME + (f'_first{args.limit}' if args.limit else ''))


if __name__ == '__main__':
    main()
