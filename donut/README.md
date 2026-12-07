# Donut baseline

Fine-tuned Donut for the medication-label task (baseline 3 in the proposal), plus a zero-shot
Donut for reference. Both are scored with the normalization and metrics of `qwen_evaluation.py`.
Everything ran on one MacBook Pro (M4 Pro, 24 GB) on the Apple GPU.

<!-- REFRESH: remove this status note once every run has finished -->
**Status, Dec 6.** Finished and scored on both splits: the zero-shot baseline and the two
one-epoch fine-tunes (learning rates 1e-4 and 3e-5). Still running: a three-epoch run, then the
input-resolution and training-set-size ablations. The sections that wait on them say so.
Their rows will be added to the tables, and the model reported as fine-tuned Donut will be
whichever full-data run does best on validation. For now that is the one-epoch run at 1e-4.

## Results

<!-- REFRESH: re-check every number in this list against the tables -->
- **Fine-tuned Donut** gets 89.3% of fields and 60.1% of whole labels right on validation, and
  85.4% and 45.0% on the held-out layout. That is after one epoch: 2,610 updates, 3.5 hours on
  the laptop GPU.
- **Zero-shot Donut** is not a usable system for this task: 9.3% and 10.9% field accuracy and no
  label fully right. It never abstains.
- **Against the targets the proposal sets for the main model**, the fine-tuned model meets three
  of four on both splits: schema-valid output 99.7% and 99.6% (target above 99%), abstention
  recall 96.1% and 95.2% (above 95%), abstention precision 94.0% and 87.2% (above 80%). It
  misses the fourth by a wide margin: clinical error rate 13.3% and 16.8% (target under 1%).
- **The weak fields** are medication name (75.1% on validation) and patient name (83.3%), text
  the model has to spell out, and quantity (88.9%), the smallest text on the label. Sig is right
  98.9% of the time. See [Where it goes wrong](#where-it-goes-wrong).

<!-- BEGIN headline -->
| System | Split | n | Parse failures | Field accuracy | Whole-label accuracy | Abstention recall | Abstention precision | Clinical error rate |
|---|---|---|---|---|---|---|---|---|
| Donut DocVQA, zero-shot | validation | 2040 | 0 | 9.3% | 0.0% | 0.0% | 0.0% | 94.87% |
| Donut DocVQA, zero-shot | test | 1080 | 0 | 10.9% | 0.0% | 0.0% | 0.0% | 94.69% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 2040 | 6 | 89.3% | 60.1% | 96.1% | 94.0% | 13.28% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 1080 | 4 | 85.4% | 45.0% | 95.2% | 87.2% | 16.79% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | validation | 2040 | 20 | 86.7% | 55.4% | 91.7% | 94.4% | 15.85% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | test | 1080 | 9 | 85.5% | 49.4% | 90.5% | 80.3% | 16.94% |
<!-- END headline -->

How to read the table:

- **validation**: 2,040 images of drug products never seen in training, on the five label layouts used in training.
- **test**: 1,080 images of unseen drug products on the held-out `boxed` layout.
- **zero-shot**: `donut-base-finetuned-docvqa` asked one question per field. Nothing was trained on our data.
- The metrics are the ones `qwen_evaluation.py` prints. Clinical error rate is the share of
  medication-name, strength and quantity fields where the model gave a wrong non-null value.
- The zero-shot model never returns null, so its abstention precision is 0 of 0, which the
  scorer prints as 0%.
- Every choice (learning rate, which run to report) was made on validation. Test was only scored.

### Per-field accuracy

<!-- BEGIN per_field -->
| System | Split | Patient | Medication | Strength | Sig | Quantity | Refills |
|---|---|---|---|---|---|---|---|
| Donut DocVQA, zero-shot | validation | 14.9% | 2.3% | 6.0% | 3.7% | 7.1% | 22.0% |
| Donut DocVQA, zero-shot | test | 14.7% | 4.1% | 6.4% | 11.9% | 5.5% | 22.8% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 83.3% | 75.1% | 94.8% | 98.9% | 88.9% | 94.8% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 76.7% | 70.9% | 95.0% | 98.4% | 82.1% | 89.0% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | validation | 81.9% | 69.4% | 93.9% | 97.3% | 85.7% | 92.2% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | test | 82.3% | 72.6% | 93.8% | 97.7% | 79.7% | 86.9% |
<!-- END per_field -->

### Other metrics

<!-- BEGIN supplementary -->
| System | Split | Schema-valid outputs | Field F1 | Edit similarity | Accuracy on visible fields | Accuracy on occluded fields |
|---|---|---|---|---|---|---|
| Donut DocVQA, zero-shot | validation | 100.0% | 9.5% | 25.9% | 9.6% | 0.0% |
| Donut DocVQA, zero-shot | test | 100.0% | 11.0% | 28.4% | 11.2% | 0.0% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 99.7% | 89.3% | 96.2% | 89.1% | 95.3% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 99.6% | 85.4% | 94.3% | 85.2% | 92.4% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | validation | 99.0% | 87.0% | 94.8% | 86.7% | 88.6% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | test | 99.2% | 86.0% | 93.5% | 85.5% | 84.1% |
<!-- END supplementary -->

- **Schema-valid outputs**: outputs that contain the six fields exactly once.
- **Field F1**: precision and recall over non-null fields, as in the Donut paper. A field counts
  when the predicted value matches the target after normalization.
- **Edit similarity**: 1 minus normalized edit distance, averaged over visible fields. A missing
  prediction scores 0.
- **Visible / occluded**: a field is occluded when its target is null. Accuracy on occluded
  fields is the share the model abstained on.

## How it was done

### Model and output format

- `naver-clova-ix/donut-base` (MIT licence): Swin encoder (74M parameters) and a 4-layer mBART
  decoder (128M). All 202M parameters are trained; nothing is frozen.
- Images go in at their stored 896x896, scaled to [-1, 1]. No augmentation is added: the dataset
  already contains the blur, glare, tilt and occlusion.
- Donut writes a tag sequence instead of JSON text. The target for one label is
  `<s_patient_name>…</s_patient_name><s_medication_name>…</s_medication_name>…`, six fields in
  dataset order.
- **Abstention** is a single token, `<null/>`, in place of the value.
- **A gap in Donut's vocabulary**: it has no token for a lone "1" inside a word (it has "10",
  "1%" and so on, but not the bare digit), so "0.1 MG" would silently become "0.`<unk>` MG".
  That affects 97 of the 24,000 strengths. A stand-in token `<1/>` covers it and is turned back
  into "1" after decoding. With it, all 24,000 targets survive tokenization exactly (there is a
  test for this).
- The sequence is converted to JSON strictly. An output that does not have the six fields
  exactly once, in order, is passed on unrepaired and scored as a parse failure.

### Training

- Cross-entropy on the target tokens with teacher forcing. The whole target is the answer, so
  there is no prompt to mask; padding is ignored.
- AdamW, weight decay 0.01, gradient norm clipped at 1.0.
- 8 images per weight update (batch 1, 8 accumulation steps), as in the LoRA run. One epoch is
  2,610 updates.
- Linear warmup over 130 updates, then cosine decay to 5% of the peak rate.
- Validation loss on a fixed 200-image subset of validation every 100 updates, and decoded
  accuracy on 100 of those images every 500.
- Greedy decoding, at most 256 new tokens.

<!-- BEGIN training -->
| Run | Peak LR | Updates | Images seen | Wall time | GPU memory | Val loss at start | Val loss at end | Lowest val loss |
|---|---|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | 1e-4 | 2610 | 20,880 | 3.5 h | 11.8 GB | 9.154 | 0.0763 | 0.0763 (update 2610) |
| Donut fine-tuned, 1 epoch, LR 3e-5 | 3e-5 | 2610 | 20,880 | 3.4 h | 11.6 GB | 9.154 | 0.0869 | 0.0869 (update 2610) |
<!-- END training -->

### Learning rate

The peak rate was chosen with a short probe: the first 300 updates of the one-epoch schedule at
three rates, with the same seed and so the same images in the same order. The rule was fixed
before the runs: take the rate with the lowest validation loss at update 300, discarding any
run whose loss is not finite or has not halved.

1e-4 won with 0.290, against 0.349 for 3e-5. At 1e-5 the model was far behind (1.463) and none
of its 100 decoded outputs could be parsed yet.

A probe this short favours high rates. Over its last 50 updates the loss at 3e-5 was still
falling by 31%, against 9% at 1e-4, so the gap was closing. For that reason 3e-5 got a full
epoch too, and the better of the two full runs on validation is the one the longer run and the
ablations build on.

<!-- REFRESH: re-check these numbers against the headline table -->
Over the full epoch the order held. 1e-4 reached 89.3% field accuracy on validation and 3e-5
reached 86.7%, with more malformed outputs (20 against 6), so 1e-4 is the reference. On the
test split the two are level, 85.4% and 85.5%; test was not used for the choice.

<!-- BEGIN lr_probe -->
| Peak learning rate | Val loss @0 | Val loss @50 | Val loss @100 | Val loss @150 | Val loss @200 | Val loss @250 | Val loss @300 | Decoded field accuracy @300 |  |
|---|---|---|---|---|---|---|---|---|---|
| 1e-5 | 9.154 | 5.889 | 4.244 | 3.628 | 3.223 | 2.735 | 1.463 | 0.0% |  |
| 3e-5 | 9.154 | 4.511 | 3.393 | 1.762 | 0.808 | 0.506 | 0.349 | 57.3% |  |
| 1e-4 | 9.154 | 3.646 | 1.106 | 0.479 | 0.375 | 0.319 | 0.290 | 59.7% | chosen |
<!-- END lr_probe -->

![Learning-rate probe](../runs/donut/lr_probe.png)

### Curves

![Loss](../runs/donut/loss_curve.png)

Field accuracy of decoded outputs on 100 validation images, checked every 500 updates:

![Decoded validation accuracy](../runs/donut/val_accuracy_curve.png)

## Where it goes wrong

<!-- REFRESH: this section describes the one-epoch run at 1e-4; re-check every number if the reported model changes -->
The breakdowns in this section are for one model, the fine-tuned one-epoch run at 1e-4.

**Known text is read better than new text.** Validation and test hold out drug products, yet
about a third of validation's medication names and a quarter of test's still occur in training
on another product's label. On validation the model gets those right 87.8% of the time and
names it has never seen 67.5% (test: 84.8% and 64.9%). Strength shows the same gap. Patient
names are all new. Sig, the most accurate field, is mostly sentences that occur word for word
in training.

Accuracy on visible fields, by whether the exact target value also occurs in training:

<!-- BEGIN seen -->
| Split | Field | Value also occurs in training | Value does not occur in training |
|---|---|---|---|
| validation | Patient | none | 82.9% of 1,995 |
| validation | Medication | 87.8% of 689 | 67.5% of 1,299 |
| validation | Strength | 96.6% of 1,649 | 85.9% of 340 |
| validation | Sig | 99.2% of 1,848 | 97.0% of 133 |
| validation | Quantity | 88.6% of 1,964 | none |
| validation | Refills | 94.8% of 1,963 | none |
| test | Patient | none | 76.4% of 1,066 |
| test | Medication | 84.8% of 282 | 64.9% of 769 |
| test | Strength | 96.8% of 945 | 80.4% of 102 |
| test | Sig | 99.0% of 1,002 | 93.3% of 60 |
| test | Quantity | 81.8% of 1,047 | none |
| test | Refills | 88.8% of 1,037 | none |

- Wrong medication names that are the name of a medication in training: 1 of 497 on validation, 2 of 307 on test.
- Quantity takes 19 distinct values in training. Wrong quantities that are one of those values: 214 of 214 on validation, 188 of 188 on test.
<!-- END seen -->

**Wrong drug names are misspellings, not other drugs.** On validation 337 of the 497 misread
names are within two character edits of the target ("PREMPRO" read as "PREDIPRO"), and almost
none is the name of another medication in the training set.

**Quantity is guessed more than read.** Quantity and refills are the smallest text on the label.
Quantity takes only 19 values in the data, and every wrong quantity is another of those values.

Median character size per field in the 896x896 image (square root of the field's box area per
character):

<!-- BEGIN text_size -->
| Field | Patient | Medication | Strength | Sig | Quantity | Refills |
|---|---|---|---|---|---|---|
| Median character size | 19 px | 17 px | 17 px | 23 px | 12 px | 13 px |
<!-- END text_size -->

**The layout matters more than occlusion.** Field accuracy on validation runs from 95.3% on
`wide` to 82.0% on `compact`. The held-out `boxed` layout scores 85.4%, inside that range, so
the drop from validation to test is no bigger than the differences among layouts the model was
trained on. Images with an occluded field score within about three points of the others, in
either direction.

By label layout:

<!-- BEGIN templates -->
| Label template | Split | n | Field accuracy | Whole-label accuracy | Clinical error rate |
|---|---|---|---|---|---|
| banner | validation | 386 | 93.5% | 71.5% | 6.91% |
| classic | validation | 447 | 90.9% | 63.1% | 12.75% |
| compact | validation | 386 | 82.0% | 39.6% | 23.49% |
| mono | validation | 403 | 84.3% | 45.7% | 19.11% |
| wide | validation | 418 | 95.3% | 79.4% | 4.70% |
| boxed | test | 1080 | 85.4% | 45.0% | 16.79% |
<!-- END templates -->

By occlusion:

<!-- BEGIN occlusion -->
| Split | Images with | n | Field accuracy | Whole-label accuracy |
|---|---|---|---|---|
| validation | no field occluded | 1866 | 89.1% | 60.0% |
| validation | one or more fields occluded | 174 | 91.0% | 61.5% |
| test | no field occluded | 1004 | 85.6% | 45.4% |
| test | one or more fields occluded | 76 | 82.5% | 39.5% |
<!-- END occlusion -->

**Abstention holds up.** On validation the model abstained on 343 of the 357 occluded fields in
parseable outputs and wrongly abstained on 22 of 11,847 visible ones. On the unseen layout it
still caught 157 of 165, with 23 false abstentions.

Abstention, counted per field:

<!-- BEGIN abstention -->
| Split | Occluded, abstained | Occluded, value given | Occluded, output unparseable | Visible, abstained | Visible, value given | Visible, output unparseable |
|---|---|---|---|---|---|---|
| validation | 343 | 14 | 3 | 22 | 11825 | 33 |
| test | 157 | 8 | 5 | 23 | 6268 | 19 |
<!-- END abstention -->

**Clinical errors are far above the proposal's target.** The rate is 13.3% on validation and
16.8% on test against a target under 1%. On validation, drug names are 61% of those errors and
quantities 27%.

Clinical errors by kind:

<!-- BEGIN errors -->
| Split | Field | Clinical errors | Only digits differ | Within 2 character edits | Other | Value where the field is occluded |
|---|---|---|---|---|---|---|
| validation | Medication | 498 | 0 | 337 | 160 | 1 |
| validation | Strength | 97 | 65 | 17 | 14 | 1 |
| validation | Quantity | 218 | 214 | 0 | 0 | 4 |
| test | Medication | 307 | 0 | 244 | 63 | 0 |
| test | Strength | 48 | 27 | 14 | 4 | 3 |
| test | Quantity | 189 | 188 | 0 | 0 | 1 |
<!-- END errors -->

The first three errors of each kind, in file order:

<!-- BEGIN error_examples -->
| Split | Image | Field | Kind | Target | Prediction |
|---|---|---|---|---|---|
| validation | `000018.jpg` | Quantity | only digits differ | `50` | `30` |
| validation | `000030.jpg` | Quantity | only digits differ | `20` | `21` |
| validation | `000040.jpg` | Quantity | only digits differ | `60` | `10` |
| validation | `000003.jpg` | Medication | within 2 character edits | `LARIN 1/20` | `LARIN 1/2D` |
| validation | `000005.jpg` | Medication | within 2 character edits | `PREMPRO` | `PREDIPRO` |
| validation | `000011.jpg` | Medication | within 2 character edits | `LAMICTAL XR` | `LAMOTAL XR` |
| validation | `000030.jpg` | Strength | other | `250 MG` | `2.75 MG` |
| validation | `000033.jpg` | Medication | other | `LAMOTRIGINE` | `LAMTRICIDINE` |
| validation | `000038.jpg` | Medication | other | `SAXAGLIPTIN` | `GUANLIPTIN` |
| validation | `000403.jpg` | Quantity | value where the field is occluded | `null` | `90` |
| validation | `000406.jpg` | Quantity | value where the field is occluded | `null` | `60` |
| validation | `000517.jpg` | Quantity | value where the field is occluded | `null` | `21` |
| test | `000008.jpg` | Quantity | only digits differ | `12` | `270` |
| test | `000009.jpg` | Quantity | only digits differ | `60` | `90` |
| test | `000023.jpg` | Quantity | only digits differ | `90` | `60` |
| test | `000008.jpg` | Medication | within 2 character edits | `GADOBUTROL` | `GADOBITRIOL` |
| test | `000014.jpg` | Medication | within 2 character edits | `HALOPERIDOL` | `HALOPEZIDIL` |
| test | `000021.jpg` | Medication | within 2 character edits | `GADOBUTROL` | `GADOBUTRIOL` |
| test | `000008.jpg` | Strength | other | `39.3068 GM/65 ML` | `3%/86 GM/66 ML` |
| test | `000023.jpg` | Medication | other | `CATAPRES-TTS-3` | `CATAPRESITS-O` |
| test | `000033.jpg` | Medication | other | `LIVMARLI` | `LIVMIPRIL` |
| test | `000428.jpg` | Strength | value where the field is occluded | `null` | `250 MG` |
| test | `000574.jpg` | Quantity | value where the field is occluded | `null` | `28` |
| test | `000637.jpg` | Strength | value where the field is occluded | `null` | `200 MG` |
<!-- END error_examples -->

**Malformed outputs are rare**: 6 of 2,040 on validation and 4 of 1,080 on test. In all ten a
field is closed with another field's tag, after which the model repeats the field or skips ahead.

Strengths that need the `<1/>` stand-in token:

<!-- BEGIN fallback -->
| Split | Strengths needing the stand-in token | Of those correct |
|---|---|---|
| validation | 9 | 8 |
| test | 3 | 3 |
<!-- END fallback -->

## Ablations

<!-- REFRESH: write up the three-epoch run and the two ablations -->
Four more runs are planned and not finished:

- two further epochs on top of the one-epoch run at 1e-4 (running now);
- the same recipe at 640 px input;
- the same recipe on 25% and on 10% of the training images, with the number of updates unchanged.

The table below has only the reference run so far.

<!-- BEGIN ablations -->
| Run | Training images | Input | Updates | Val field acc. | Val whole-label acc. | Val clinical error | Test field acc. | Test whole-label acc. | Test clinical error |
|---|---|---|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | 20,880 | 896 px | 2610 | 89.3% | 60.1% | 13.28% | 85.4% | 45.0% | 16.79% |
<!-- END ablations -->

## Zero-shot baseline

Plain `donut-base` cannot produce our fields without training, so the untrained reference is
`naver-clova-ix/donut-base-finetuned-docvqa`: the image is encoded once and the model is asked
one question per field. It answers in lower case and never gave an empty answer on either split,
so it never abstains. The script puts the six answers into the JSON, so its outputs are
schema-valid by construction. Some of its wrong answers are the text of a different field on
the same label, for example the sig given as the medication name.

The input size and the question wording were picked on the first 100 validation images, by
field accuracy. Three inputs and three wordings per field were tried. The pilot ran two images
per batch and the full run one, to use less memory; that does not change what is computed for
an image.

<!-- BEGIN pilot -->
| Input | Mean over fields | Patient | Medication | Strength | Sig | Quantity | Refills |  |
|---|---|---|---|---|---|---|---|---|
| checkpoint's own preprocessing (1920 px short side, padded to 2560x1920) | 10.3% | 19% | 2% | 4% | 5% | 10% | 22% | chosen |
| 896x896 as stored | 5.3% | 1% | 1% | 10% | 2% | 6% | 12% |  |
| resized to 1280x1280 | 7.2% | 7% | 2% | 5% | 3% | 11% | 15% |  |
<!-- END pilot -->

The questions used: "What is the patient's name?", "What is the name of the medication?",
"What is the dosage strength?", "What are the instructions?", "How many were dispensed?",
"How many refills are left?".

## Scoring

- `donut/scoring.py` holds a copy of `normalize_answers` and of the metric loop from
  `qwen_evaluation.py`. That script loads the MLX model when imported, so it cannot be imported
  directly.
- `donut/test_donut.py` lifts the original code out of `qwen_evaluation.py` and checks the copy
  against it: the normalizer on every target in the dataset with variants (over a million
  comparisons), and the metrics on 9,000 noisy predictions.
- Predictions are saved in the row format `qwen_evaluation.py` writes (`file_name`, `output`,
  `answer`), with `output` a JSON object with real nulls, so the same scorer reads both.
- Two things inherited from that script, worth knowing when comparing systems:
  - Only a JSON null (or a missing key) counts as abstaining. The text "null" or an empty string is a wrong answer.
  - An unparseable output counts as six wrong fields, but it is left out of the abstention and clinical-error counts.

## Reproducing

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r donut/requirements.txt
pytest donut                                  # scoring and format tests
bash donut/run_experiments.sh probe           # each stage is described at the top of the script
bash donut/run_experiments.sh main
bash donut/run_experiments.sh baseline
bash donut/run_experiments.sh runner_up
bash donut/run_experiments.sh extended
bash donut/run_experiments.sh ablations
python donut/analyze.py                       # tables in this file, results/donut/summary.md, plots
```

The pretrained checkpoints download from the Hugging Face Hub on first use. Trained weights are
kept under `runs/donut/<run>/checkpoints/` and are not committed.

Memory: training holds about 13 GB. On the 24 GB Mac the training and evaluation runs were
started one at a time with `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6`, which limits a process to 14.2 GB of GPU memory.

## Files

| Path | What it is |
|---|---|
| `donut/common.py` | Target sequence format, strict parser, dataset, model setup |
| `donut/scoring.py` | The shared normalization and metrics, plus the supplementary ones |
| `donut/train.py` | Fine-tuning, resumable, logs training and validation curves |
| `donut/evaluate.py` | Decodes a split and scores it |
| `donut/zero_shot_docvqa.py` | Zero-shot baseline and its pilot |
| `donut/lr_probe.py` | Picks the learning rate from the probe runs |
| `donut/analyze.py` | Builds the tables and plots in this file |
| `donut/run_experiments.sh` | The exact commands for every run |
| `donut/test_donut.py` | Tests |
| `runs/donut/<run>/` | `train.log`, `metrics.jsonl`, `config.json`, `summary.json` per run |
| `results/donut/` | Predictions (`*.jsonl`) and metrics (`*_metrics.json`) per run and split |
