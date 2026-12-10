import argparse, re, json
from itertools import batched
from collections import Counter



UNITS = r'(mg|mcg|meq|ml|gm|g|units?|%|hr|spray|vial)'
FIELDS = ['patient_name', 'medication_name', 'strength', 'sig', 'quantity', 'refills_remaining']
CLINICAL_FIELDS = ['medication_name', 'strength', 'quantity']

TOTAL_RESULTS = {"test": 1080, "train": 20880, "validation": 2040}
BATCH_SIZE = 100

def normalize_answers(s, field):
    if s is None:
        return None
    s = ' '.join(str(s).lower().split())
    if field in ('quantity', 'refills_remaining'):
        m = re.match(r'(\d+)(?:\.0+)?(?![\d.])', s)
        if m:
            return m.group(1)
    if field == 'strength':
        s = re.sub(r'(\d)\s*' + UNITS, r'\1 \2', s)
        s = re.sub(r'\s*/\s*', '/', s)
        s = s.replace(' %', '%')
    if field == 'medication_name':
        s = re.sub(r'\s+\d[\d.]*\s*' + UNITS + r'.*$', '', s)
    if field == 'patient_name':
        s = ' '.join(sorted(re.sub(r'[.,]',' ', s).split()))
    return s


def generate_results():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "validation"], default="test")
    parser.add_argument("-a", "--all", action="store_true")
    
    fields_correct = 0 # number of individual fields model got correct
    whole_correct = 0 #model got all fields correct
    parse_fail = 0 # model didn't return valid json
    true_null = 0 # count where answer is supposed to be null
    pred_null = 0 # count where model answered null
    both_null = 0 # count where model answered null and was supposed to be null
    clinical_errors = 0 # count where model gave a non null incorrect field name
    
    args = parser.parse_args()
    
    if args.all:
        splits = ["train", "test", "validation"]
    else:
        splits = [args.split]
    
    for split in splits:
        PRETRAIN_RESULTS, POSTTRAIN_RESULTS = f"qwen_{split}_output_sorted.jsonl", f"qwen_{split}_output_posttrain_sorted.jsonl"
        GROUND_TRUTH = f"{split}_metadata.jsonl"
        
        for result in [PRETRAIN_RESULTS, POSTTRAIN_RESULTS]:
            iterators = [batched(f, BATCH_SIZE) for f in [open(result, encoding="utf-8"), open(GROUND_TRUTH, encoding="utf-8")]]
            fields_correct = 0 # number of individual fields model got correct
            whole_correct = 0 # model got all fields correct
            parse_fail = 0 # model didn't return valid json
            true_null = 0 # count where answer is supposed to be null
            pred_null = 0 # count where model answered null
            both_null = 0 # count where model answered null and was supposed to be null
            clinical_errors = 0 # count where model gave a non null incorrect field name
            n = 0
            field_hits = Counter()
            for batches in zip(*iterators):
                for pred, real in zip(*batches):
                    n += 1
                    real = json.loads(real)
                    try:
                        row = json.loads(re.search(r"\{.*\}", pred, re.S).group(0))   # finds everything between first and last {} for when model returns extra text
                    except Exception:
                        #print("Error processing 1: ", pred)
                        parse_fail += 1
                        continue
                    assert row.get("file_name") == real["file_name"], (row.get("file_name"), real["file_name"])
                    pred = row["target"]
                    real = json.loads(real["messages"][2]["content"][0]["text"])
                    if not isinstance(pred, dict): # Qwen failed on this row (target is null)
                        #print("Error processing 2: ", pred, "from", row, "where the real is", real)
                        parse_fail += 1
                        continue
                        
                    hits = [normalize_answers(pred.get(f), f) == normalize_answers(real[f], f) for f in FIELDS]
                    for f, h in zip(FIELDS, hits): 
                        field_hits[f] += h 
                    fields_correct += sum(hits)
                    whole_correct += all(hits)
                    
                    for f in FIELDS:
                        true_null += (real[f] is None)
                        pred_null += (pred.get(f) is None)
                        both_null += ((real[f] is None) and (pred.get(f) is None))
                    for f in CLINICAL_FIELDS:
                        clinical_errors += (pred.get(f) is not None) and normalize_answers(pred.get(f), f) != normalize_answers(real[f], f)
            assert n == TOTAL_RESULTS[split], (split, n)
            print(f"{split} | {result}")
            print(f'n={n} parse failures: {parse_fail}')
            print(f"field accuracy: {fields_correct/(n*len(FIELDS)):.3f}")
            print(f"whole-label accuracy: {whole_correct/n:.3f}")
            print(f"abstention recall: {both_null/max(true_null, 1):.3f}")
            print(f"abstention precision: {both_null/max(pred_null, 1):.3f}")
            print(f"clinical error rate: {clinical_errors/(n*len(CLINICAL_FIELDS)):.3f}")
            print({f: round(field_hits[f] / n, 3) for f in FIELDS}, "\n")
    
    
    
    
if __name__ == "__main__":
    generate_results()