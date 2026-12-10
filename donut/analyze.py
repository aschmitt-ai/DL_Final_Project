"""Tables and plots for the Donut write-up, built from results/donut and runs/donut.

    python donut/analyze.py

Writes results/donut/summary.md and the curve images under runs/donut/, and refreshes the
generated blocks in donut/README.md (between <!-- BEGIN name --> and <!-- END name -->), so
every number in the write-up comes straight from a result file.
"""
import json
import re
import statistics
from collections import Counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common as C
from scoring import CLINICAL_FIELDS, FIELDS, headline_metrics, levenshtein, normalize_answers, parse_output

BASELINE, EXTENDED = 'donut_docvqa_zero_shot', 'donut_full_896_ext'
ONE_EPOCH = ['donut_full_896', 'donut_full_896_runner_up']  # the probe's best rate and its second best
NAMES = {
    BASELINE: 'Donut DocVQA, zero-shot',
    EXTENDED: 'Donut fine-tuned, 3 epochs',
    'donut_full_640': 'Donut fine-tuned, 1 epoch, 640 px input',
    'donut_frac25_896': 'Donut fine-tuned, 1 epoch budget, 25% of train',
    'donut_frac10_896': 'Donut fine-tuned, 1 epoch budget, 10% of train',
}
ABLATIONS = ['donut_full_640', 'donut_frac25_896', 'donut_frac10_896']
PROBES = ['lrprobe_lr1e-5', 'lrprobe_lr3e-5', 'lrprobe_lr1e-4']
SPLITS = ['validation', 'test']
SHORT = {'patient_name': 'Patient', 'medication_name': 'Medication', 'strength': 'Strength', 'sig': 'Sig',
         'quantity': 'Quantity', 'refills_remaining': 'Refills'}
NOT_RUN = '_Not run yet._'


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def metrics(run, split):
    return read_json(C.RESULTS / f'{run}_{split}_metrics.json')


def predictions(run, split):
    path = C.RESULTS / f'{run}_{split}.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None


def records(run):
    path = C.RUNS / run / 'metrics.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def curve(run, key):
    points = [(r['update'], r[key]) for r in records(run) if key in r]
    return [p[0] for p in points], [p[1] for p in points]


def finished(run):
    summary = read_json(C.RUNS / run / 'summary.json')
    return bool(summary and summary['finished'])


def rate(x):
    """Learning rate as 1e-4, 3e-5, 1.5e-5."""
    mantissa, exponent = f'{x:e}'.split('e')
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}%'


def table(header, rows):
    if not rows:
        return NOT_RUN
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    return '\n'.join(lines + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def label(run):
    if run in ONE_EPOCH:
        return f"Donut fine-tuned, 1 epoch, LR {rate(read_json(C.RUNS / run / 'config.json')['lr'])}"
    return NAMES[run]


def best_on_validation(runs):
    scored = [(metrics(run, 'validation')['field_accuracy'], -k, run) for k, run in enumerate(runs)
              if metrics(run, 'validation')]
    return max(scored)[2] if scored else runs[0]


def reference_run():
    """The one-epoch recipe that extended training and the ablations build on."""
    return best_on_validation(ONE_EPOCH)


def reported_model():
    """Whichever full-data, full-resolution model is best on validation. Test is never consulted."""
    return best_on_validation(ONE_EPOCH + [EXTENDED])


def headline_block(runs):
    rows = []
    for run in runs:
        for split in SPLITS:
            m = metrics(run, split)
            if m:
                rows.append([label(run), split, m['n'], m['parse_failures'], pct(m['field_accuracy']),
                             pct(m['whole_label_accuracy']), pct(m['abstention_recall']),
                             pct(m['abstention_precision']), pct(m['clinical_error_rate'], 2)])
    return table(['System', 'Split', 'n', 'Parse failures', 'Field accuracy', 'Whole-label accuracy',
                  'Abstention recall', 'Abstention precision', 'Clinical error rate'], rows)


def per_field_block(runs):
    rows = []
    for run in runs:
        for split in SPLITS:
            m = metrics(run, split)
            if m:
                rows.append([label(run), split] + [pct(m['detail']['per_field'][f]['accuracy']) for f in FIELDS])
    return table(['System', 'Split'] + [SHORT[f] for f in FIELDS], rows)


def supplementary_block(runs):
    rows = []
    for run in runs:
        for split in SPLITS:
            m = metrics(run, split)
            if m:
                d = m['detail']
                rows.append([label(run), split, pct(d['schema_valid_rate']), pct(d['field_f1']),
                             pct(d['edit_similarity']), pct(d['visible_field_accuracy']),
                             pct(d['occluded_field_accuracy'])])
    return table(['System', 'Split', 'Schema-valid outputs', 'Field F1', 'Edit similarity',
                  'Accuracy on visible fields', 'Accuracy on occluded fields'], rows)


def template_block(run):
    rows = []
    for split in SPLITS:
        preds = predictions(run, split)
        if preds is None:
            continue
        template = {r['file_name']: r['template'] for r in C.read_split(split)}
        for name in sorted(set(template.values())):
            m = headline_metrics([p for p in preds if template[p['file_name']] == name])
            rows.append([name, split, m['n'], pct(m['field_accuracy']), pct(m['whole_label_accuracy']),
                         pct(m['clinical_error_rate'], 2)])
    return table(['Label template', 'Split', 'n', 'Field accuracy', 'Whole-label accuracy', 'Clinical error rate'], rows)


def occlusion_block(run):
    rows = []
    for split in SPLITS:
        preds = predictions(run, split)
        if preds is None:
            continue
        occluded = {r['file_name']: bool(r['occluded']) for r in C.read_split(split)}
        for flag, name in [(False, 'no field occluded'), (True, 'one or more fields occluded')]:
            m = headline_metrics([p for p in preds if occluded[p['file_name']] == flag])
            rows.append([split, name, m['n'], pct(m['field_accuracy']), pct(m['whole_label_accuracy'])])
    return table(['Split', 'Images with', 'n', 'Field accuracy', 'Whole-label accuracy'], rows)


def abstention_block(run):
    rows = []
    for split in SPLITS:
        preds = predictions(run, split)
        if preds is None:
            continue
        c = Counter()
        for p in preds:
            prediction = parse_output(p['output'])
            for f in FIELDS:
                target = 'occluded' if p['answer'][f] is None else 'visible'
                if prediction is None:
                    c[target, 'unparseable'] += 1
                else:
                    c[target, 'null' if prediction.get(f) is None else 'value'] += 1
        rows.append([split, c['occluded', 'null'], c['occluded', 'value'], c['occluded', 'unparseable'],
                     c['visible', 'null'], c['visible', 'value'], c['visible', 'unparseable']])
    return table(['Split', 'Occluded, abstained', 'Occluded, value given', 'Occluded, output unparseable',
                  'Visible, abstained', 'Visible, value given', 'Visible, output unparseable'], rows)


def clinical_errors(run, split):
    """Wrong non-null predictions on the clinical fields, each put into one category."""
    errors = []
    for p in predictions(run, split) or []:
        prediction = parse_output(p['output'])
        if prediction is None:
            continue
        for f in CLINICAL_FIELDS:
            pred, gold = normalize_answers(prediction.get(f), f), normalize_answers(p['answer'][f], f)
            if pred is None or pred == gold:
                continue
            if gold is None:
                kind = 'value where the field is occluded'
            elif re.sub(r'\d', '', pred) == re.sub(r'\d', '', gold):
                kind = 'only digits differ'
            elif levenshtein(pred, gold) <= 2:
                kind = 'within 2 character edits'
            else:
                kind = 'other'
            errors.append({'file_name': p['file_name'], 'field': f, 'kind': kind, 'target': p['answer'][f],
                           'prediction': prediction.get(f)})
    return errors


KINDS = ['only digits differ', 'within 2 character edits', 'other', 'value where the field is occluded']


def error_block(run):
    rows = []
    for split in SPLITS:
        if predictions(run, split) is None:
            continue
        errors = clinical_errors(run, split)
        for f in CLINICAL_FIELDS:
            kinds = Counter(e['kind'] for e in errors if e['field'] == f)
            rows.append([split, SHORT[f], sum(kinds.values())] + [kinds[k] for k in KINDS])
    return table(['Split', 'Field', 'Clinical errors'] + [k.capitalize() for k in KINDS], rows)


def show(value):
    return 'null' if value is None else value


def error_examples_block(run, per_kind=3):
    lines = []
    for split in SPLITS:
        errors = clinical_errors(run, split)
        for kind in KINDS:
            for e in [e for e in errors if e['kind'] == kind][:per_kind]:
                lines.append(f"| {split} | `{e['file_name']}` | {SHORT[e['field']]} | {kind} | "
                             f"`{show(e['target'])}` | `{show(e['prediction'])}` |")
    if not lines:
        return NOT_RUN if predictions(run, 'validation') is None else '_No clinical errors._'
    return '\n'.join(['| Split | Image | Field | Kind | Target | Prediction |', '|---|---|---|---|---|---|'] + lines)


_SEEN = {}


def seen_values():
    """Per field, the normalized target values that occur in the training set."""
    if not _SEEN:
        _SEEN.update({f: {normalize_answers(r['targets'][f], f) for r in C.read_split('train')} - {None}
                      for f in FIELDS})
    return _SEEN


def seen_counts(run, split):
    """Visible fields counted by (field, whether the target value occurs in training), and the wrong
    non-null predictions per field. A parse failure counts as wrong on every field."""
    seen, count, wrong = seen_values(), Counter(), {f: [] for f in FIELDS}
    for p in predictions(run, split):
        prediction = parse_output(p['output'])
        for f in FIELDS:
            gold = normalize_answers(p['answer'][f], f)
            if gold is None:
                continue
            pred = None if prediction is None else normalize_answers(prediction.get(f), f)
            count[f, gold in seen[f], 'n'] += 1
            count[f, gold in seen[f], 'correct'] += pred == gold
            if pred is not None and pred != gold:
                wrong[f].append(pred)
    return count, wrong


def seen_block(run):
    """Accuracy on visible fields, by whether the exact target value also occurs in the training set."""
    seen = seen_values()
    rows, notes = [], {'medication_name': [], 'quantity': []}
    for split in SPLITS:
        if predictions(run, split) is None:
            continue
        count, wrong = seen_counts(run, split)
        for f in FIELDS:
            rows.append([split, SHORT[f]] + [f"{pct(count[f, known, 'correct'] / count[f, known, 'n'])} of {count[f, known, 'n']:,}"
                                             if count[f, known, 'n'] else 'none' for known in (True, False)])
        for f in notes:
            notes[f].append(f'{sum(value in seen[f] for value in wrong[f])} of {len(wrong[f])} on {split}')
    if not rows:
        return NOT_RUN
    return (table(['Split', 'Field', 'Value also occurs in training', 'Value does not occur in training'], rows)
            + f"\n\n- Wrong medication names that are the name of a medication in training: "
              f"{', '.join(notes['medication_name'])}."
            + f"\n- Quantity takes {len(seen['quantity'])} distinct values in training. Wrong quantities that are "
              f"one of those values: {', '.join(notes['quantity'])}.")


def epochs_block():
    """The reference one-epoch run against the run that trains it for two more epochs."""
    if not (finished(EXTENDED) and metrics(EXTENDED, 'test')):
        return NOT_RUN
    rows, losses = [], []
    for run in [reference_run(), EXTENDED]:
        for split in SPLITS:
            m, (count, _) = metrics(run, split), seen_counts(run, split)
            names = [pct(count['medication_name', known, 'correct'] / count['medication_name', known, 'n'])
                     for known in (True, False)]
            rows.append([label(run), split, pct(m['field_accuracy']), pct(m['whole_label_accuracy']),
                         pct(m['clinical_error_rate'], 2)] + names)
        losses.append(f"{label(run)}: training loss {statistics.mean(curve(run, 'train_loss')[1][-10:]):.4f} "
                      f"(mean of the last 100 updates), validation loss {curve(run, 'val_loss')[1][-1]:.4f}.")
    return (table(['Run', 'Split', 'Field accuracy', 'Whole-label accuracy', 'Clinical error rate',
                   'Medication names that occur in training', 'Medication names that do not'], rows)
            + '\n\n- ' + '\n- '.join(losses))


def text_size_block():
    """Median character size per field, from the annotation boxes: sqrt(box area / number of characters)."""
    sizes = {f: [] for f in FIELDS}
    for split in ['train'] + SPLITS:
        for r in C.read_split(split):
            for f in FIELDS:
                box, text = r['boxes'].get(f), r['targets'][f]
                if box and text:
                    sizes[f].append(((box[2] - box[0]) * (box[3] - box[1]) / len(text)) ** 0.5)
    return table(['Field'] + [SHORT[f] for f in FIELDS],
                 [['Median character size'] + [f'{statistics.median(sizes[f]):.0f} px' for f in FIELDS]])


def fallback_block(run):
    """Strengths that need the stand-in token for a "1" the Donut vocabulary lacks."""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(C.PRETRAINED)
    except Exception:
        return '_Needs the Donut tokenizer, which is not available here._'
    tokenizer.add_tokens(C.NEW_TOKENS, special_tokens=True)
    one = tokenizer.convert_tokens_to_ids(C.ONE)
    rows = []
    for split in SPLITS:
        preds = predictions(run, split)
        if preds is None:
            continue
        hits = total = 0
        for p in preds:
            gold = p['answer']['strength']
            if gold is None or one not in C.encode_sequence(tokenizer, gold):
                continue
            prediction = parse_output(p['output'])
            total += 1
            hits += (prediction is not None
                     and normalize_answers(prediction.get('strength'), 'strength') == normalize_answers(gold, 'strength'))
        rows.append([split, total, hits])
    return table(['Split', 'Strengths needing the stand-in token', 'Of those correct'], rows)


def probe_block():
    probe = read_json(C.RUNS / 'lr_probe.json')
    if probe is None:
        return NOT_RUN
    steps = sorted({int(u) for p in probe['probes'] for u in p['val_loss']})
    rows = []
    for p in probe['probes']:
        accuracy = p['final_decoded_field_accuracy']
        rows.append([rate(p['lr'])] + [f"{p['val_loss'][str(u)]:.3f}" if str(u) in p['val_loss'] else '' for u in steps]
                    + ['' if accuracy is None else pct(accuracy), 'chosen' if p['lr'] == probe['chosen_lr'] else ''])
    return table(['Peak learning rate'] + [f'Val loss @{u}' for u in steps]
                 + [f'Decoded field accuracy @{steps[-1]}', ''], rows)


def ablation_block():
    rows = []
    for run in [reference_run()] + ABLATIONS:
        config, val, test = read_json(C.RUNS / run / 'config.json'), metrics(run, 'validation'), metrics(run, 'test')
        if not (config and val and test):
            continue
        rows.append([label(run), f"{config['train_images']:,}", f"{config['image_size']} px", config['total_updates'],
                     pct(val['field_accuracy']), pct(val['whole_label_accuracy']), pct(val['clinical_error_rate'], 2),
                     pct(test['field_accuracy']), pct(test['whole_label_accuracy']), pct(test['clinical_error_rate'], 2)])
    return table(['Run', 'Training images', 'Input', 'Updates', 'Val field acc.', 'Val whole-label acc.',
                  'Val clinical error', 'Test field acc.', 'Test whole-label acc.', 'Test clinical error'], rows)


def training_block():
    rows = []
    for run in ONE_EPOCH + [EXTENDED] + ABLATIONS:
        if not finished(run):
            continue
        config, summary = read_json(C.RUNS / run / 'config.json'), read_json(C.RUNS / run / 'summary.json')
        updates, losses = curve(run, 'val_loss')
        best = min(range(len(losses)), key=losses.__getitem__)
        rows.append([label(run), rate(config['lr']), summary['updates'],
                     f"{summary['updates'] * config['images_per_update']:,}",
                     f"{summary['train_seconds'] / 3600:.1f} h", f"{summary['peak_memory_gb']:.1f} GB",
                     f"{statistics.mean(curve(run, 'train_loss')[1][-10:]):.4f}", f'{losses[-1]:.4f}',
                     f'{losses[best]:.4f} (update {updates[best]})'])
    return table(['Run', 'Peak LR', 'Updates', 'Images processed', 'Wall time', 'GPU memory', 'Train loss at end',
                  'Val loss at end', 'Lowest val loss'], rows)


def pilot_block():
    pilot = read_json(C.RESULTS / 'donut_docvqa_pilot.json')
    if pilot is None:
        return NOT_RUN
    sizes = {'default': "checkpoint's own preprocessing (1920 px short side, padded to 2560x1920)",
             '896': '896x896 as stored', '1280': 'resized to 1280x1280'}
    rows = [[sizes[s], pct(pilot['mean_of_best_per_field'][s])]
            + [pct(max(pilot['accuracy'][s][f]), 0) for f in FIELDS]
            + ['chosen' if s == pilot['chosen_image_size'] else ''] for s in pilot['accuracy']]
    return table(['Input', 'Mean over fields'] + [SHORT[f] for f in FIELDS] + [''], rows)


def plot_curves():
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    epoch = (read_json(C.RUNS / reference_run() / 'config.json') or {}).get('total_updates', 0)
    for run, offset in [(run, 0) for run in ONE_EPOCH] + [(EXTENDED, epoch)]:
        if not finished(run):  # a run still in progress is left out of the plots
            continue
        x, y = curve(run, 'train_loss')
        line, = axis.plot([u + offset for u in x], y, alpha=0.5, label=f'{label(run)}: train')
        x, y = curve(run, 'val_loss')
        axis.plot([u + offset for u in x[1:]], y[1:], marker='o', markersize=3, color=line.get_color(),
                  label=f'{label(run)}: validation')
    axis.set(title='Donut fine-tuning loss', xlabel='weight update (8 images each)', ylabel='cross-entropy per token',
             yscale='log')
    save(figure, axis, 'loss_curve.png')

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for run in PROBES:
        x, y = curve(run, 'val_loss')
        if x:
            axis.plot(x, y, marker='o', markersize=3, label=f"peak LR {rate(read_json(C.RUNS / run / 'config.json')['lr'])}")
    axis.set(title='Learning-rate probe', xlabel='weight update (8 images each)', ylabel='validation cross-entropy',
             yscale='log')
    save(figure, axis, 'lr_probe.png')

    for key, name, title, ylabel, log in [
            ('val_loss', 'ablation_val_loss.png', 'Validation loss by run', 'validation cross-entropy', True),
            ('val_field_accuracy', 'val_accuracy_curve.png', 'Decoded validation accuracy (100 images)',
             'field accuracy', False)]:
        figure, axis = plt.subplots(figsize=(6.5, 4.5))
        for run in [reference_run()] + ABLATIONS:
            x, y = curve(run, key)
            if finished(run):
                axis.plot(x[1:] if log else x, y[1:] if log else y, marker='o', markersize=3, label=label(run))
        axis.set(title=title, xlabel='weight update (8 images each)', ylabel=ylabel, yscale='log' if log else 'linear')
        save(figure, axis, name)


def save(figure, axis, name):
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(C.RUNS / name, dpi=150)
    plt.close(figure)


def main():
    reported = reported_model()
    core = [BASELINE] + ONE_EPOCH + [EXTENDED]
    blocks = {
        'headline': headline_block(core),
        'per_field': per_field_block(core),
        'supplementary': supplementary_block(core),
        'templates': template_block(reported),
        'occlusion': occlusion_block(reported),
        'abstention': abstention_block(reported),
        'errors': error_block(reported),
        'error_examples': error_examples_block(reported),
        'seen': seen_block(reported),
        'text_size': text_size_block(),
        'fallback': fallback_block(reported),
        'lr_probe': probe_block(),
        'training': training_block(),
        'epochs': epochs_block(),
        'ablations': ablation_block(),
        'ablation_fields': per_field_block([reference_run()] + ABLATIONS),
        'pilot': pilot_block(),
    }
    summary = [f'# Donut results\n\nGenerated by `donut/analyze.py`. Breakdowns are for: {label(reported)}.\n']
    summary += [f'## {name}\n\n{body}\n' for name, body in blocks.items()]
    (C.RESULTS / 'summary.md').write_text('\n'.join(summary))

    readme = C.REPO / 'donut' / 'README.md'
    if readme.exists():
        text = readme.read_text()
        for name, body in blocks.items():
            text = re.sub(rf'(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)',
                          lambda m: m.group(1) + body + '\n' + m.group(2), text, flags=re.S)
        readme.write_text(text)
    plot_curves()
    print(f'reported model: {reported}')
    print(f"wrote {C.RESULTS / 'summary.md'}")


if __name__ == '__main__':
    main()
