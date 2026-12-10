"""Pick the learning rate from the probe runs.

    python donut/lr_probe.py lrprobe_lr1e-5 lrprobe_lr3e-5 lrprobe_lr1e-4

Each probe is the first part of the one-epoch schedule (same seed, so the same images in the
same order) run with a different peak learning rate. The rule was fixed before the runs: take
the run with the lowest validation loss at the last probe step. A run that is not finite, or
whose validation loss did not fall below half of its starting value, is discarded.

Writes runs/donut/lr_probe.json.
"""
import json
import math
import sys

import common as C


def summarize(run):
    config = json.loads((C.RUNS / run / 'config.json').read_text())
    records = [json.loads(line) for line in (C.RUNS / run / 'metrics.jsonl').read_text().splitlines()]
    val = {r['update']: r['val_loss'] for r in records if 'val_loss' in r}
    decoded = {r['update']: r['val_field_accuracy'] for r in records if 'val_field_accuracy' in r}
    last = max(val)
    ok = last == config['stop_after'] and math.isfinite(val[last]) and val[last] < 0.5 * val[0]
    return {'run': run, 'lr': config['lr'], 'updates': last, 'val_loss': val, 'final_val_loss': val[last],
            'final_decoded_field_accuracy': decoded.get(last), 'usable': ok}


def main():
    probes = [summarize(run) for run in sys.argv[1:]]
    usable = [p for p in probes if p['usable']]
    if not usable:
        sys.exit('no usable probe run: ' + json.dumps(probes, indent=2))
    chosen = min(usable, key=lambda p: (p['final_val_loss'], p['lr']))
    result = {'rule': 'lowest validation loss at the last probe step', 'chosen_lr': chosen['lr'],
              'chosen_run': chosen['run'], 'probes': probes}
    (C.RUNS / 'lr_probe.json').write_text(json.dumps(result, indent=2) + '\n')
    for p in probes:
        curve = '  '.join(f'{u}:{v:.3f}' for u, v in sorted(p['val_loss'].items()))
        print(f"lr {p['lr']:g}  usable={p['usable']}  decoded field accuracy={p['final_decoded_field_accuracy']}"
              f"  val loss by update  {curve}")
    print(f"chosen learning rate: {chosen['lr']:g}")


if __name__ == '__main__':
    main()
