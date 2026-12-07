# Donut baseline

Fine-tuned Donut for the medication-label task (baseline 3 in the proposal), plus a zero-shot
Donut for reference. Both are scored with the normalization and metrics of `qwen_evaluation.py`.
Everything ran on one MacBook Pro (M4 Pro, 24 GB) on the Apple GPU.

## Results

- **Fine-tuned Donut** gets 89.9% of fields and 59.9% of whole labels right on validation, and
  86.9% and 49.1% on the held-out layout. That is the three-epoch model: 7,830 updates, about
  10 hours on the laptop GPU.
- **One epoch gets most of the way**: 89.3% and 85.4% field accuracy after 2,610 updates and
  3.5 hours. Two more epochs cut the training loss six-fold without lowering the validation
  loss. See [One epoch against three](#one-epoch-against-three).
- **Zero-shot Donut** is not a usable system for this task: 9.3% and 10.9% field accuracy and no
  label fully right. It never abstains.
- **Against the targets the proposal sets for the main model**, the fine-tuned model meets three
  of four on both splits: schema-valid output 99.5% and 99.4% (target above 99%), abstention
  recall 98.0% and 98.2% (above 95%), abstention precision 96.6% and 88.0% (above 80%). It
  misses the fourth by a wide margin: clinical error rate 12.2% and 14.9% (target under 1%).
- **The weak fields** are medication name (74.6% on validation) and patient name (82.9%), text
  the model has to spell out, and quantity (91.5%), the smallest text on the label. Sig is right
  98.9% of the time. See [Where it goes wrong](#where-it-goes-wrong).
- **Resolution matters more than data volume**: dropping the input to 640 px costs 7.7 points of
  field accuracy on validation, and training on a quarter of the images costs 3.6. See
  [Ablations](#ablations).

<!-- BEGIN headline -->
| System | Split | n | Parse failures | Field accuracy | Whole-label accuracy | Abstention recall | Abstention precision | Clinical error rate |
|---|---|---|---|---|---|---|---|---|
| Donut DocVQA, zero-shot | validation | 2040 | 0 | 9.3% | 0.0% | 0.0% | 0.0% | 94.87% |
| Donut DocVQA, zero-shot | test | 1080 | 0 | 10.9% | 0.0% | 0.0% | 0.0% | 94.69% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 2040 | 6 | 89.3% | 60.1% | 96.1% | 94.0% | 13.28% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 1080 | 4 | 85.4% | 45.0% | 95.2% | 87.2% | 16.79% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | validation | 2040 | 20 | 86.7% | 55.4% | 91.7% | 94.4% | 15.85% |
| Donut fine-tuned, 1 epoch, LR 3e-5 | test | 1080 | 9 | 85.5% | 49.4% | 90.5% | 80.3% | 16.94% |
| Donut fine-tuned, 3 epochs | validation | 2040 | 10 | 89.9% | 59.9% | 98.0% | 96.6% | 12.21% |
| Donut fine-tuned, 3 epochs | test | 1080 | 6 | 86.9% | 49.1% | 98.2% | 88.0% | 14.88% |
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
| Donut fine-tuned, 3 epochs | validation | 82.9% | 74.6% | 95.7% | 98.9% | 91.5% | 95.7% |
| Donut fine-tuned, 3 epochs | test | 79.0% | 73.2% | 95.6% | 98.7% | 84.4% | 90.4% |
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
| Donut fine-tuned, 3 epochs | validation | 99.5% | 89.9% | 96.7% | 89.7% | 95.8% |
| Donut fine-tuned, 3 epochs | test | 99.4% | 87.0% | 94.7% | 86.7% | 94.7% |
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
| Run | Peak LR | Updates | Images processed | Wall time | GPU memory | Train loss at end | Val loss at end | Lowest val loss |
|---|---|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | 1e-4 | 2610 | 20,880 | 3.5 h | 11.8 GB | 0.0535 | 0.0763 | 0.0763 (update 2610) |
| Donut fine-tuned, 1 epoch, LR 3e-5 | 3e-5 | 2610 | 20,880 | 3.4 h | 11.6 GB | 0.0817 | 0.0869 | 0.0869 (update 2610) |
| Donut fine-tuned, 3 epochs | 5e-5 | 5220 | 41,760 | 6.8 h | 11.6 GB | 0.0089 | 0.0812 | 0.0763 (update 0) |
| Donut fine-tuned, 1 epoch, 640 px input | 1e-4 | 2610 | 20,880 | 1.7 h | 7.6 GB | 0.0850 | 0.1414 | 0.1412 (update 2600) |
| Donut fine-tuned, 1 epoch budget, 25% of train | 1e-4 | 2610 | 20,880 | 3.4 h | 11.8 GB | 0.0041 | 0.1395 | 0.1379 (update 2000) |
| Donut fine-tuned, 1 epoch budget, 10% of train | 1e-4 | 2610 | 20,880 | 3.4 h | 11.8 GB | 0.0006 | 0.2203 | 0.2104 (update 1500) |
<!-- END training -->

Train loss at end is the mean over the last 100 updates. The three-epoch row covers only the
two added epochs; it starts from the end of the one-epoch run at 1e-4.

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

## Where it goes wrong

The breakdowns in this section are for the reported model, the three-epoch run.

**Known text is read better than new text.** Validation and test hold out drug products, yet
about a third of validation's medication names and a quarter of test's still occur in training
on another product's label. The model gets those right 91.1% of the time on both splits, and
names it has never seen 65.0% on validation and 65.9% on test. Strength shows the same gap.
Patient names are all new. Sig, the most accurate field, is mostly sentences that occur word
for word in training.

Accuracy on visible fields, by whether the exact target value also occurs in training:

<!-- BEGIN seen -->
| Split | Field | Value also occurs in training | Value does not occur in training |
|---|---|---|---|
| validation | Patient | none | 82.6% of 1,995 |
| validation | Medication | 91.1% of 689 | 65.0% of 1,299 |
| validation | Strength | 97.4% of 1,649 | 87.6% of 340 |
| validation | Sig | 99.2% of 1,848 | 97.7% of 133 |
| validation | Quantity | 91.2% of 1,964 | none |
| validation | Refills | 95.6% of 1,963 | none |
| test | Patient | none | 78.9% of 1,066 |
| test | Medication | 91.1% of 282 | 65.9% of 769 |
| test | Strength | 97.2% of 945 | 79.4% of 102 |
| test | Sig | 99.2% of 1,002 | 93.3% of 60 |
| test | Quantity | 84.0% of 1,047 | none |
| test | Refills | 90.1% of 1,037 | none |

- Wrong medication names that are the name of a medication in training: 0 of 507 on validation, 2 of 281 on test.
- Quantity takes 19 distinct values in training. Wrong quantities that are one of those values: 161 of 161 on validation, 161 of 161 on test.
<!-- END seen -->

**Wrong drug names are misspellings, not other drugs.** On validation 351 of the 507 misread
names are within two character edits of the target ("PREMPRO" read as "PREDIPRO"), and none is
the name of another medication in the training set.

**Quantity is guessed more than read.** Quantity and refills are the smallest text on the label.
Quantity takes only 19 values in the data, and every wrong quantity is another of those values.

Median character size per field in the 896x896 image (square root of the field's box area per
character):

<!-- BEGIN text_size -->
| Field | Patient | Medication | Strength | Sig | Quantity | Refills |
|---|---|---|---|---|---|---|
| Median character size | 19 px | 17 px | 17 px | 23 px | 12 px | 13 px |
<!-- END text_size -->

**The layout matters more than occlusion.** Field accuracy on validation runs from 95.4% on
`wide` to 82.8% on `compact`. The held-out `boxed` layout scores 86.9%, inside that range, so
the drop from validation to test is no bigger than the differences among layouts the model was
trained on. Images with an occluded field score within two points of the others.

By label layout:

<!-- BEGIN templates -->
| Label template | Split | n | Field accuracy | Whole-label accuracy | Clinical error rate |
|---|---|---|---|---|---|
| banner | validation | 386 | 93.0% | 68.7% | 7.17% |
| classic | validation | 447 | 91.9% | 65.5% | 10.51% |
| compact | validation | 386 | 82.8% | 38.1% | 21.33% |
| mono | validation | 403 | 85.6% | 45.9% | 17.62% |
| wide | validation | 418 | 95.4% | 79.2% | 5.02% |
| boxed | test | 1080 | 86.9% | 49.1% | 14.88% |
<!-- END templates -->

By occlusion:

<!-- BEGIN occlusion -->
| Split | Images with | n | Field accuracy | Whole-label accuracy |
|---|---|---|---|---|
| validation | no field occluded | 1866 | 89.7% | 59.4% |
| validation | one or more fields occluded | 174 | 91.4% | 64.4% |
| test | no field occluded | 1004 | 86.9% | 49.4% |
| test | one or more fields occluded | 76 | 86.2% | 44.7% |
<!-- END occlusion -->

**Abstention holds up.** On validation the model abstained on 345 of the 352 occluded fields in
parseable outputs and wrongly abstained on 12 of 11,828 visible ones. On the unseen layout it
still caught 161 of 164, with 22 false abstentions.

Abstention, counted per field:

<!-- BEGIN abstention -->
| Split | Occluded, abstained | Occluded, value given | Occluded, output unparseable | Visible, abstained | Visible, value given | Visible, output unparseable |
|---|---|---|---|---|---|---|
| validation | 345 | 7 | 8 | 12 | 11816 | 52 |
| test | 161 | 3 | 6 | 22 | 6258 | 30 |
<!-- END abstention -->

**Clinical errors are far above the proposal's target.** The rate is 12.2% on validation and
14.9% on test against a target under 1%. On validation, drug names are 68% of those errors and
quantities 22%.

Clinical errors by kind:

<!-- BEGIN errors -->
| Split | Field | Clinical errors | Only digits differ | Within 2 character edits | Other | Value where the field is occluded |
|---|---|---|---|---|---|---|
| validation | Medication | 508 | 0 | 351 | 156 | 1 |
| validation | Strength | 76 | 53 | 11 | 11 | 1 |
| validation | Quantity | 163 | 161 | 0 | 0 | 2 |
| test | Medication | 282 | 0 | 217 | 64 | 1 |
| test | Strength | 39 | 26 | 8 | 5 | 0 |
| test | Quantity | 161 | 161 | 0 | 0 | 0 |
<!-- END errors -->

The first three errors of each kind, in file order:

<!-- BEGIN error_examples -->
| Split | Image | Field | Kind | Target | Prediction |
|---|---|---|---|---|---|
| validation | `000018.jpg` | Quantity | only digits differ | `50` | `90` |
| validation | `000030.jpg` | Strength | only digits differ | `250 MG` | `225 MG` |
| validation | `000030.jpg` | Quantity | only digits differ | `20` | `21` |
| validation | `000003.jpg` | Medication | within 2 character edits | `LARIN 1/20` | `LARIN 1/2D` |
| validation | `000005.jpg` | Medication | within 2 character edits | `PREMPRO` | `PREDIPRO` |
| validation | `000008.jpg` | Medication | within 2 character edits | `APREPITANT` | `APREPTANT` |
| validation | `000022.jpg` | Medication | other | `CYTOMEL` | `CYCTONIEL` |
| validation | `000030.jpg` | Medication | other | `AMOXIL` | `RANOL` |
| validation | `000038.jpg` | Medication | other | `SAXAGLIPTIN` | `SAXALMYD` |
| validation | `000517.jpg` | Quantity | value where the field is occluded | `null` | `21` |
| validation | `000881.jpg` | Medication | value where the field is occluded | `null` | `TICARBONATE` |
| validation | `001072.jpg` | Quantity | value where the field is occluded | `null` | `90` |
| test | `000008.jpg` | Quantity | only digits differ | `12` | `7` |
| test | `000009.jpg` | Quantity | only digits differ | `60` | `90` |
| test | `000016.jpg` | Quantity | only digits differ | `60` | `40` |
| test | `000004.jpg` | Medication | within 2 character edits | `JAYPIRCA` | `JAYPICA` |
| test | `000008.jpg` | Medication | within 2 character edits | `GADOBUTROL` | `GADOBITRIOL` |
| test | `000014.jpg` | Medication | within 2 character edits | `HALOPERIDOL` | `HALOPHERIDOL` |
| test | `000008.jpg` | Strength | other | `39.3068 GM/65 ML` | `3%/468 GM/56 ML` |
| test | `000023.jpg` | Medication | other | `CATAPRES-TTS-3` | `CATAPRESITTS` |
| test | `000024.jpg` | Medication | other | `LABETALOL HYDROCHLORIDE` | `LABETAN-62 HYDROCHLORIDE` |
| test | `001033.jpg` | Medication | value where the field is occluded | `null` | `AMLODIPINE BESYLATE AND OLIVE` |
<!-- END error_examples -->

**Malformed outputs are rare**: 10 of 2,040 on validation and 6 of 1,080 on test. In 15 of the
16 a field is closed with another field's tag, after which the model repeats the field or skips
ahead. In the other one a partly read name is followed by the null token inside the same field.

Strengths that need the `<1/>` stand-in token:

<!-- BEGIN fallback -->
| Split | Strengths needing the stand-in token | Of those correct |
|---|---|---|
| validation | 9 | 8 |
| test | 3 | 3 |
<!-- END fallback -->

## Ablations

### One epoch against three

The three-epoch model is the one-epoch run at 1e-4 trained for two more epochs at half the peak
rate (5e-5), with a new warmup and cosine decay.

<!-- BEGIN epochs -->
| Run | Split | Field accuracy | Whole-label accuracy | Clinical error rate | Medication names that occur in training | Medication names that do not |
|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 89.3% | 60.1% | 13.28% | 87.8% | 67.5% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 85.4% | 45.0% | 16.79% | 84.8% | 64.9% |
| Donut fine-tuned, 3 epochs | validation | 89.9% | 59.9% | 12.21% | 91.1% | 65.0% |
| Donut fine-tuned, 3 epochs | test | 86.9% | 49.1% | 14.88% | 91.1% | 65.9% |

- Donut fine-tuned, 1 epoch, LR 1e-4: training loss 0.0535 (mean of the last 100 updates), validation loss 0.0763.
- Donut fine-tuned, 3 epochs: training loss 0.0089 (mean of the last 100 updates), validation loss 0.0812.
<!-- END epochs -->

- The extra epochs changed validation little: field accuracy 89.3% to 89.9%, whole-label
  accuracy 60.1% to 59.9%. They helped more on the held-out layout: 85.4% to 86.9% and 45.0% to
  49.1%.
- The training loss fell six-fold while the validation loss did not fall at all. It ended
  slightly higher than it started. In the loss plot under [Curves](#curves), the step down in
  the training loss at update 5,220 is the start of the third pass over the same images.
- On medication names the gain is confined to names that also occur in training: 87.8% to 91.1%
  on validation and 84.8% to 91.1% on test. Names that do not occur in training went from 67.5%
  to 65.0% on validation and from 64.9% to 65.9% on test.

So more passes over the same 20,880 images mostly teach the model those images. One caveat: the
added epochs restart the learning rate, which is not the same as one three-epoch schedule from
the start. A single long schedule was not run.

### Input resolution and training-set size

Each run below repeats the one-epoch recipe at 1e-4 with one thing changed. All get the same
2,610 updates, so a smaller training set is seen more often: four passes over the 25% subset
and ten over the 10% subset. The subsets are random and nested (the 10% images are among the
25%).

<!-- BEGIN ablations -->
| Run | Training images | Input | Updates | Val field acc. | Val whole-label acc. | Val clinical error | Test field acc. | Test whole-label acc. | Test clinical error |
|---|---|---|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | 20,880 | 896 px | 2610 | 89.3% | 60.1% | 13.28% | 85.4% | 45.0% | 16.79% |
| Donut fine-tuned, 1 epoch, 640 px input | 20,880 | 640 px | 2610 | 81.6% | 36.1% | 20.95% | 76.1% | 24.0% | 27.10% |
| Donut fine-tuned, 1 epoch budget, 25% of train | 5,220 | 896 px | 2610 | 85.7% | 48.8% | 17.01% | 82.1% | 40.3% | 19.63% |
| Donut fine-tuned, 1 epoch budget, 10% of train | 2,088 | 896 px | 2610 | 81.3% | 40.3% | 20.78% | 77.5% | 31.2% | 22.93% |
<!-- END ablations -->

Per-field accuracy for the same runs:

<!-- BEGIN ablation_fields -->
| System | Split | Patient | Medication | Strength | Sig | Quantity | Refills |
|---|---|---|---|---|---|---|---|
| Donut fine-tuned, 1 epoch, LR 1e-4 | validation | 83.3% | 75.1% | 94.8% | 98.9% | 88.9% | 94.8% |
| Donut fine-tuned, 1 epoch, LR 1e-4 | test | 76.7% | 70.9% | 95.0% | 98.4% | 82.1% | 89.0% |
| Donut fine-tuned, 1 epoch, 640 px input | validation | 66.0% | 58.5% | 91.6% | 97.7% | 84.9% | 90.9% |
| Donut fine-tuned, 1 epoch, 640 px input | test | 61.5% | 53.7% | 91.4% | 97.8% | 70.5% | 81.8% |
| Donut fine-tuned, 1 epoch budget, 25% of train | validation | 77.1% | 65.6% | 93.4% | 97.5% | 87.3% | 93.0% |
| Donut fine-tuned, 1 epoch budget, 25% of train | test | 72.4% | 63.1% | 93.9% | 97.1% | 80.3% | 85.6% |
| Donut fine-tuned, 1 epoch budget, 10% of train | validation | 69.3% | 59.9% | 90.6% | 95.8% | 82.1% | 90.1% |
| Donut fine-tuned, 1 epoch budget, 10% of train | test | 65.5% | 58.4% | 90.2% | 95.3% | 74.4% | 81.4% |
<!-- END ablation_fields -->

![Validation loss by run](../runs/donut/ablation_val_loss.png)

Field accuracy of decoded outputs on 100 validation images, checked every 500 updates:

![Decoded validation accuracy](../runs/donut/val_accuracy_curve.png)

- **Resolution matters most.** At 640 px, field accuracy falls 7.7 points on validation and 9.3
  on test, and whole-label accuracy falls by more than 20 points on both. The two name fields
  lose 15 to 17 points each, while sig loses about one. The fields that have to be spelled out
  letter by letter need the pixels; fields with few possible values or familiar wording hold up.
  The 640 px run is twice as fast (1.7 hours against 3.5) and uses 7.6 GB of GPU memory instead
  of 11.8 GB.
- **Fewer training images cost less than fewer pixels, up to a point.** A quarter of the images
  costs 3.6 points of field accuracy on validation and 3.3 on test. A tenth costs 8.0 and 7.8,
  about the same as dropping to 640 px. Again the name fields lose the most.
- **The small sets are memorized.** Training loss ends at 0.0041 with 25% of the images and
  0.0006 with 10%, against 0.0535 with all of them, while validation loss ends at 0.1395 and
  0.2203 against 0.0763. With 10% of the images the validation loss did not improve after
  update 1,500.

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

Memory: training holds about 13 GB. On the 24 GB Mac the runs were started one at a time with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6`, which limits a
process to 14.2 GB of GPU memory. The zero-shot pilot ran before that limit was added.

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
| `donut/requirements.txt` | The package versions everything ran with |
| `runs/donut/<run>/` | `train.log`, `metrics.jsonl`, `config.json`, `summary.json` per run |
| `results/donut/` | Predictions (`*.jsonl`) and metrics (`*_metrics.json`) per run and split |
| `results/donut/summary.md` | Every generated table in one file |
