"""Tests for the Donut baseline. Run from the repo root:  pytest donut"""
import ast
import copy
import json
import random
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import scoring as S  # noqa: E402
import train as T  # noqa: E402

REFERENCE = HERE.parent / 'qwen_evaluation.py'
SPLITS = ['train', 'validation', 'test']
EXAMPLE = {'patient_name': 'Paige Ortiz III', 'medication_name': 'AMLODIPINE AND VALSARTAN',
           'strength': '5 MG/160 MG', 'sig': None, 'quantity': '90', 'refills_remaining': '5'}


@pytest.fixture(scope='module')
def targets():
    return [row['targets'] for split in SPLITS for row in C.read_split(split)]


# ---- scoring is the same as qwen_evaluation.py -------------------------------------------------

class Reference:
    """Runs the scoring code of qwen_evaluation.py itself, lifted out of the script with ast.

    Importing that script would load an MLX model, so the pieces are picked by name: the
    normalizer, the counters, the per-example scoring loop and the final `metrics` dict.
    """
    SETUP = {'units', 'fields', 'clinical_fields', 'fields_correct', 'whole_correct', 'parse_fail',
             'true_null', 'pred_null', 'both_null', 'clinical_errors'}

    def __init__(self):
        tree = ast.parse(REFERENCE.read_text())
        self.setup, self.loop, self.metrics = [], None, None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'normalize_answers':
                self.setup.append(node)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in self.SETUP:
                    self.setup.append(node)
                elif node.targets[0].id == 'metrics':
                    self.metrics = node
            for inner in ast.walk(node):
                if (isinstance(inner, ast.For) and isinstance(inner.target, ast.Tuple)
                        and [e.id for e in inner.target.elts] == ['q', 'answer', 'out']):
                    self.loop = inner
        assert self.loop is not None and self.metrics is not None, 'qwen_evaluation.py changed shape'
        assert len(self.setup) == len(self.SETUP) + 1, 'qwen_evaluation.py changed shape'

    def _namespace(self):
        ns = {'re': re, 'json': json, 'run_name': 'reference', 'split': 'none',
              'out_file': type('Sink', (), {'write': staticmethod(lambda text: None)})}
        exec(compile(ast.Module(body=self.setup, type_ignores=[]), str(REFERENCE), 'exec'), ns)
        return ns

    def normalize(self):
        return self._namespace()['normalize_answers']

    def score(self, rows):
        ns = self._namespace()
        ns['triples'] = [({'file_name': r['file_name']}, r['answer'], r['output']) for r in rows]
        loop = copy.deepcopy(self.loop)
        loop.iter = ast.copy_location(ast.Name(id='triples', ctx=ast.Load()), loop.iter)
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(REFERENCE), 'exec'), ns)
        ns['n'] = len(rows)
        exec(compile(ast.Module(body=[self.metrics], type_ignores=[]), str(REFERENCE), 'exec'), ns)
        return ns['metrics']


@pytest.fixture(scope='module')
def reference():
    return Reference()


def test_normalizer_matches_qwen_evaluation(reference, targets):
    ref = reference.normalize()
    checked = 0
    for t in targets:
        for f in S.FIELDS:
            v = t[f]
            variants = [v] if v is None else [v, v.lower(), f'  {v}  ', v.replace(' ', ''), v + '.0',
                                              v + ' TABLETS', v.replace('/', ' / '), v.replace(',', ''), v + '.']
            if v is not None and v.isdigit():
                variants += [int(v), float(v), v + '.50', 'QTY ' + v]
            for x in variants:
                assert S.normalize_answers(x, f) == ref(x, f), (f, x)
                checked += 1
    assert checked > 1_000_000


def _noisy_rows(targets, n, seed):
    """Predictions with the kinds of deviation a model produces, as raw output text."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        answer = rng.choice(targets)
        pred = dict(answer)
        for f in S.FIELDS:
            r, v = rng.random(), pred[f]
            if r < 0.08:
                pred[f] = None
            elif r < 0.11:
                del pred[f]
            elif r < 0.14:
                pred[f] = rng.choice(['null', '', 'N/A'])
            elif r < 0.17:
                pred[f] = rng.choice(targets)[f]
            elif v is not None and r < 0.24:
                k = rng.randrange(len(v))
                pred[f] = v[:k] + rng.choice('0123456789ABCXYZ ') + v[k + 1:]
            elif v is not None and r < 0.34:
                pred[f] = rng.choice([v.lower(), v + '.0', v + ' TABLETS', ' '.join(reversed(v.split())),
                                      v.replace(' ', ''), v.replace('/', ' / '), v.replace(',', ' ')])
            elif v is not None and v.isdigit() and r < 0.37:
                pred[f] = int(v)
        out = json.dumps(pred)
        r = rng.random()
        if r < 0.05:
            out = 'Here is the label:\n```json\n' + out + '\n```'
        elif r < 0.08:
            out = out[:-4]
        elif r < 0.10:
            out = rng.choice(['', 'I cannot read this label.', '<s_patient_name> X</s_patient_name>'])
        rows.append({'file_name': f'{i:06d}.jpg', 'output': out, 'answer': answer})
    return rows


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_headline_metrics_match_qwen_evaluation(reference, targets, seed):
    rows = _noisy_rows(targets, 3000, seed)
    expected = reference.score(rows)
    ours = S.headline_metrics(rows)
    assert 0 < ours['parse_failures'] < len(rows) and 0 < ours['clinical_error_rate'] < 1
    for key in ['n', 'parse_failures', 'field_accuracy', 'whole_label_accuracy', 'abstention_recall',
                'abstention_precision', 'clinical_error_rate']:
        assert ours[key] == expected[key], key


def test_metrics_on_a_hand_checked_example():
    answer = dict(EXAMPLE)  # sig is occluded
    rows = [
        {'file_name': 'a', 'answer': answer, 'output': json.dumps(answer)},
        # wrong strength (clinical error), sig guessed instead of abstaining, refills abstained wrongly
        {'file_name': 'b', 'answer': answer, 'output': json.dumps(
            {**answer, 'strength': '50 MG/160 MG', 'sig': 'TAKE 1 TAB', 'refills_remaining': None})},
        {'file_name': 'c', 'answer': answer, 'output': 'not json'},
    ]
    m = S.score(rows)
    assert m['n'] == 3 and m['parse_failures'] == 1
    assert m['field_accuracy'] == pytest.approx(9 / 18)
    assert m['whole_label_accuracy'] == pytest.approx(1 / 3)
    assert m['abstention_recall'] == pytest.approx(1 / 2)     # sig abstained in 1 of 2 parsed rows
    assert m['abstention_precision'] == pytest.approx(1 / 2)  # 2 nulls predicted, 1 of them right
    assert m['clinical_error_rate'] == pytest.approx(1 / 9)
    d = m['detail']
    assert d['schema_valid_rate'] == pytest.approx(2 / 3)
    assert d['field_precision'] == pytest.approx(8 / 10) and d['field_recall'] == pytest.approx(8 / 15)
    assert d['visible_field_accuracy'] == pytest.approx(8 / 15)
    assert d['occluded_field_accuracy'] == pytest.approx(1 / 3)
    assert d['per_field']['strength']['n_wrong_value'] == 1
    assert d['per_field']['sig']['n_missed_abstention'] == 1
    assert d['per_field']['strength']['edit_similarity'] == pytest.approx((1 + 11 / 12 + 0) / 3)


# ---- target sequence format ---------------------------------------------------------------------

def test_sequence_round_trip_on_every_target(targets):
    for t in targets:
        assert C.sequence_to_targets(C.targets_to_sequence(t)) == t


def test_sequence_to_output_gives_json_with_real_nulls():
    out = C.sequence_to_output(C.targets_to_sequence(EXAMPLE))
    assert json.loads(out) == EXAMPLE and '"sig": null' in out


GOOD = C.targets_to_sequence(EXAMPLE)


@pytest.mark.parametrize('broken', [
    '',
    GOOD.replace('<s_quantity>90</s_quantity>', ''),                              # missing field
    GOOD + '<s_quantity>90</s_quantity>',                                          # repeated field
    GOOD.replace('</s_refills_remaining>', ''),                                    # unclosed field
    GOOD + ' trailing text',
    GOOD.replace('<s_sig><null/></s_sig>', '<s_sig>TAKE <null/></s_sig>'),         # null mixed with text
    GOOD.replace('AMLODIPINE', '<s_strength>AMLODIPINE'),                          # tag inside a value
    '<s_medication_name>X</s_medication_name>' + GOOD.replace('<s_medication_name>AMLODIPINE AND VALSARTAN</s_medication_name>', ''),  # wrong order
])
def test_schema_violations_are_parse_failures(broken):
    assert C.sequence_to_targets(broken) is None
    assert S.parse_output(C.sequence_to_output(broken)) is None


def test_subsets_are_nested_and_sized():
    small, large = C.subset_indices(20880, 0.10), C.subset_indices(20880, 0.25)
    assert (len(small), len(large)) == (2088, 5220)
    assert set(small) < set(large)


# ---- tokenizer ----------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.PRETRAINED)
    except Exception as e:  # no network and no cached checkpoint
        pytest.skip(f'{C.PRETRAINED} tokenizer not available: {e}')
    tok.add_tokens(C.NEW_TOKENS, special_tokens=True)
    return tok


def test_every_target_survives_tokenization(tokenizer, targets):
    start = tokenizer.convert_tokens_to_ids(C.TASK_START)
    used_fallback = 0
    for t in targets:
        ids = C.encode_sequence(tokenizer, C.targets_to_sequence(t))
        assert tokenizer.unk_token_id not in ids
        used_fallback += tokenizer.convert_tokens_to_ids(C.ONE) in ids
        generated = [start] + ids + [tokenizer.eos_token_id, tokenizer.pad_token_id]
        assert C.sequence_to_targets(C.decode_ids(tokenizer, generated, start)) == t
    assert used_fallback == 97  # the "0.1 MG"-style strengths the stock vocabulary cannot express


def test_untokenizable_text_is_an_error(tokenizer):
    with pytest.raises(ValueError):
        C.encode_sequence(tokenizer, '<s_sig>ПРИНИМАТЬ</s_sig>')


def test_collate_ignores_padding_in_the_loss():
    import torch
    batch = C.collate([{'pixel_values': torch.zeros(3, 4, 4, dtype=torch.uint8), 'labels': torch.tensor([5, 6, 2]), 'index': 0},
                       {'pixel_values': torch.zeros(3, 4, 4, dtype=torch.uint8), 'labels': torch.tensor([7, 2]), 'index': 1}])
    assert batch['labels'].tolist() == [[5, 6, 2], [7, 2, -100]]
    assert batch['pixel_values'].shape == (2, 3, 4, 4)


# ---- training schedule --------------------------------------------------------------------------

def test_learning_rate_schedule():
    lr = lambda u: T.lr_at(u, peak=1e-4, total=2610, warmup=130, min_ratio=0.05)
    assert lr(0) == pytest.approx(5e-6) and lr(130) == pytest.approx(1e-4) and lr(2610) == pytest.approx(5e-6)
    assert lr(65) == pytest.approx((5e-6 + 1e-4) / 2)
    assert lr(1370) == pytest.approx((5e-6 + 1e-4) / 2)  # halfway down the cosine
    assert all(lr(u) > lr(u + 1) for u in range(130, 2610))


def test_training_order_is_reproducible_and_covers_each_epoch():
    order = T.training_order(100, 250, seed=0)
    assert order == T.training_order(100, 250, seed=0) != T.training_order(100, 250, seed=1)
    assert sorted(order[:100]) == sorted(order[100:200]) == list(range(100))
    assert order[:100] != order[100:200] and len(order) == 250
