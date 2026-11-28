import os, json, re
import time
from tqdm import tqdm
from pathlib import Path
from mlx_vlm import batch_generate
from mlx_vlm.utils import load


#---- Settings ------
use_adapter = False #set True to use fine tuned filter
limit = None #None
batch_size = 16
split = 'validation' # 'test'
#-------------------


qwen3 = os.path.expanduser(os.getenv('QWEN_MODEL', '~/Coding/med_classifier/models/Qwen3-VL-4B-Instruct-bf16'))
adapter = os.path.expanduser('~/Coding/DL_Final_Project/runs/r16_lr1e-4')
run_name = Path(adapter).name if use_adapter else 'zero_shot' #name the output files
results_dir = Path(__file__).parent / 'results'
results_dir.mkdir(exist_ok=True)
out_file = open(results_dir/f'{run_name}_{split}.jsonl', 'w')
data = Path(__file__).parent / "data/dataset_tight"
fields = ['patient_name', 'medication_name','strength', 'sig', 'quantity', 'refills_remaining']
clinical_fields = ['medication_name', 'strength', 'quantity']
model,processor = load(qwen3, adapter_path=adapter if use_adapter else None)
queries = [json.loads(l) for l in open(data/split/"metadata.jsonl")][:limit]
answers = [json.loads(l)["targets"] for l in open(data/"annotations"/f"{split}.jsonl")][:limit]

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

fields_correct = 0 # number of individual fields model got correct
whole_correct = 0 #model got all fields correct
parse_fail = 0 #model didn't return valid json
true_null = 0 #count where answer is supposed to be null
pred_null = 0 # count where model answered null
both_null = 0 # count where model answered null and was supposed to be null
clinical_errors = 0 # count where model gave a non null incorrect field name

start = time.perf_counter()
for i in tqdm(range(0,len(queries),batch_size)):
    batch_queries = queries[i:i+batch_size]
    batch_answers = answers[i:i+batch_size]
    result = batch_generate(model, processor, images=[str(data/split/q['file_name']) for q in batch_queries], prompts=[q['messages'][:-1] for q in batch_queries], max_tokens=256, verbose=False)
    for q,answer,out in zip(batch_queries,batch_answers,result.texts):
        out_file.write(json.dumps({'file_name': q['file_name'], 'output': out, 'answer': answer}) + '\n') #write outputs for failure analysis
        try:
            prediction = json.loads(re.search(r"\{.*\}",out,re.S).group(0)) #finds everything between first and last {} for when model returns extra text
        except Exception:
            parse_fail+=1
            continue
        hits = [normalize_answers(prediction.get(f), f)==normalize_answers(answer[f], f) for f in fields]
        fields_correct+=sum(hits)
        whole_correct+=all(hits)
        for f in fields:
            true_null+= (answer[f] is None)
            pred_null+=(prediction.get(f) is None)
            both_null+=((answer[f] is None) and (prediction.get(f) is None))
        for f in clinical_fields:
            clinical_errors+= (prediction.get(f) is not None) and normalize_answers(prediction.get(f), f)!=normalize_answers(answer[f], f)

out_file.close()
total_time = time.perf_counter()-start
n = len(answers)
print(f'run: {"fine-tuned (LoRA)" if use_adapter else "zero-shot baseline"}  split: {split}')
print(f'total time: {total_time:.3f}s')
print(f'n={n} parse failures: {parse_fail}')
print(f"field accuracy: {fields_correct/(n*len(fields)):.3f}")
print(f"whole-label accuracy: {whole_correct/n:.3f}")
print(f"abstention recall: {both_null/max(true_null, 1):.3f}")
print(f"abstention precision: {both_null/max(pred_null, 1):.3f}")
print(f"clinical error rate: {clinical_errors/(n*len(clinical_fields)):.3f}")

metrics = {'run': run_name, 'split': split, 'n': n, 'parse_failures': parse_fail,
           'field_accuracy': fields_correct/(n*len(fields)), 'whole_label_accuracy': whole_correct/n,
           'abstention_recall': both_null/max(true_null, 1), 'abstention_precision': both_null/max(pred_null, 1),
           'clinical_error_rate': clinical_errors/(n*len(clinical_fields))}
json.dump(metrics, open(results_dir/f'{run_name}_{split}_metrics.json', 'w'), indent=2)

