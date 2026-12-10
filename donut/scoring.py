"""Scoring for the medication-label extraction task.

`units`, `normalize_answers` and the headline metrics are copied from `qwen_evaluation.py`
so that Donut is scored exactly like the Qwen runs. That script loads an MLX model at import
time, so it cannot be imported here; `test_donut.py` checks this copy against the original.

Input rows have the same shape as the JSONL written by `qwen_evaluation.py`:
    {"file_name": ..., "output": <raw model text>, "answer": {field: str | None}}
"""
import json
import re

FIELDS = ['patient_name', 'medication_name', 'strength', 'sig', 'quantity', 'refills_remaining']
CLINICAL_FIELDS = ['medication_name', 'strength', 'quantity']

units = r'(mg|mcg|meq|ml|gm|g|units?|%|hr|spray|vial)'
def normalize_answers(s, field):
    if s is None:
        return None
    s = ' '.join(str(s).lower().split())
    if field in ('quantity', 'refills_remaining'):
        m = re.match(r'(\d+)(?:\.0+)?(?![\d.])', s)
        if m:
            return m.group(1)
    if field == 'strength':
        s = re.sub(r'(\d)\s*'+units, r'\1 \2', s)
        s = re.sub(r'\s*/\s*', '/', s)
        s = s.replace(' %', '%')
    if field == 'medication_name':
        s = re.sub(r'\s+\d[\d.]*\s*'+units + r'.*$', '', s)
    if field == 'patient_name':
        s = ' '.join(sorted(re.sub(r'[.,]',' ', s).split()))
    return s


def parse_output(out):
    """Same extraction as qwen_evaluation.py: everything between the first '{' and the last '}'.

    Returns None on a parse failure. A JSON value that is not an object also counts as a failure
    (the original script would crash on it).
    """
    try:
        prediction = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
    except Exception:
        return None
    return prediction if isinstance(prediction, dict) else None


def headline_metrics(rows):
    """The metrics of qwen_evaluation.py, with the same counters, formulas and key names."""
    n = len(rows)
    fields_correct = whole_correct = parse_fail = 0
    true_null = pred_null = both_null = clinical_errors = 0
    for row in rows:
        prediction, answer = parse_output(row['output']), row['answer']
        if prediction is None:
            parse_fail += 1
            continue
        hits = [normalize_answers(prediction.get(f), f) == normalize_answers(answer[f], f) for f in FIELDS]
        fields_correct += sum(hits)
        whole_correct += all(hits)
        for f in FIELDS:
            true_null += (answer[f] is None)
            pred_null += (prediction.get(f) is None)
            both_null += ((answer[f] is None) and (prediction.get(f) is None))
        for f in CLINICAL_FIELDS:
            clinical_errors += (prediction.get(f) is not None) and normalize_answers(prediction.get(f), f) != normalize_answers(answer[f], f)
    return {
        'n': n,
        'parse_failures': parse_fail,
        'field_accuracy': fields_correct / max(n * len(FIELDS), 1),
        'whole_label_accuracy': whole_correct / max(n, 1),
        'abstention_recall': both_null / max(true_null, 1),
        'abstention_precision': both_null / max(pred_null, 1),
        'clinical_error_rate': clinical_errors / max(n * len(CLINICAL_FIELDS), 1),
    }


def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def detailed_metrics(rows):
    """Supplementary metrics that qwen_evaluation.py does not report.

    Conventions: values are compared after `normalize_answers`; a field is "visible" when its
    target is non-null and "occluded" when its target is null; an unparseable output counts as
    wrong on all six fields and as predicting nothing.
    """
    n = len(rows)
    per_field = {f: dict(correct=0, visible=0, visible_correct=0, occluded=0, occluded_correct=0,
                         pred_null=0, wrong_value=0, missed_abstention=0, similarity_sum=0.0) for f in FIELDS}
    tp = n_pred = n_gold = 0
    for row in rows:
        prediction, answer = parse_output(row['output']), row['answer']
        for f in FIELDS:
            s = per_field[f]
            gold = normalize_answers(answer[f], f)
            pred = None if prediction is None else normalize_answers(prediction.get(f), f)
            correct = prediction is not None and pred == gold
            s['correct'] += correct
            s['pred_null'] += prediction is not None and pred is None
            if gold is None:
                s['occluded'] += 1
                s['occluded_correct'] += correct
                s['missed_abstention'] += prediction is not None and pred is not None
            else:
                s['visible'] += 1
                s['visible_correct'] += correct
                s['wrong_value'] += prediction is not None and pred is not None and not correct
                if pred is not None:
                    s['similarity_sum'] += 1 - levenshtein(pred, gold) / max(len(pred), len(gold), 1)
            n_gold += gold is not None
            n_pred += pred is not None
            tp += pred is not None and gold is not None and pred == gold

    total = lambda key: sum(per_field[f][key] for f in FIELDS)
    precision, recall = tp / max(n_pred, 1), tp / max(n_gold, 1)
    out = {
        'schema_valid_rate': 1 - sum(parse_output(r['output']) is None for r in rows) / max(n, 1),
        'field_precision': precision,
        'field_recall': recall,
        'field_f1': 2 * precision * recall / max(precision + recall, 1e-12),
        'edit_similarity': total('similarity_sum') / max(total('visible'), 1),
        'visible_field_accuracy': total('visible_correct') / max(total('visible'), 1),
        'occluded_field_accuracy': total('occluded_correct') / max(total('occluded'), 1),
        'per_field': {},
    }
    for f in FIELDS:
        s = per_field[f]
        out['per_field'][f] = {
            'accuracy': s['correct'] / max(n, 1),
            'visible_accuracy': s['visible_correct'] / max(s['visible'], 1),
            'occluded_accuracy': s['occluded_correct'] / max(s['occluded'], 1),
            'edit_similarity': s['similarity_sum'] / max(s['visible'], 1),
            'n_visible': s['visible'],
            'n_occluded': s['occluded'],
            'n_pred_null': s['pred_null'],
            'n_wrong_value': s['wrong_value'],
            'n_missed_abstention': s['missed_abstention'],
        }
    return out


def score(rows):
    """Headline metrics (qwen_evaluation.py) plus the supplementary ones under 'detail'."""
    metrics = headline_metrics(rows)
    metrics['detail'] = detailed_metrics(rows)
    return metrics
