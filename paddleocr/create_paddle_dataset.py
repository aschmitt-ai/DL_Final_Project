import json, os, sys
from tqdm import tqdm
from PIL import Image

ROOT_DIR = "/content/DL_Final_Project/data/dataset_tight"
ANNOTATIONS_DIR = f"{ROOT_DIR}/annotations"
TOTAL_IMGS = {"train": 20880, "validation":2040}

def load_json(path):
  max_len, i = 10, 0
  with open(path, encoding="utf-8") as f:
    for line in f:
      if i == max_len:
        break
      line = line.strip()
      if line:
        i += 1
        yield json.loads(line)

def get_img_fields(ann):
  occluded = set(ann.get("occluded") or [])
  out = {}
  for field, text in (ann.get("targets") or {}).items():
      box = (ann.get("boxes") or {}).get(field)
      if text is None or field in occluded or not box or len(box) != 4:
          continue
      text = str(text).strip()
      if not text or "\t" in text or "\n" in text:
          continue
      out[field] = (list(map(float, box)), text)
  return out

def main():
  IMAGE_DIRS = {"train": f"{ROOT_DIR}/train", "validation": f"{ROOT_DIR}/validation"}
  for crop_dir in IMAGE_DIRS:
    src_dir = IMAGE_DIRS[crop_dir]
    annotation_file = f"{ANNOTATIONS_DIR}/{crop_dir}.jsonl"
    output_dir =  f"/content/crops/{crop_dir}"
    output_crops_dir = f"{output_dir}/crops"
    dataset_txt = []

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_crops_dir, exist_ok=True)
    with tqdm(total=TOTAL_IMGS[crop_dir]) as pbar:
      for ann in load_json(annotation_file):
        img_path = os.path.join(src_dir, ann["file_name"])
        img_prefix = os.path.splitext(ann["file_name"])[0]
        img = Image.open(img_path).convert("RGB")
        img_fields = get_img_fields(ann)

        
        crops_to_make = [(field_name, img_fields[field_name][0], img_fields[field_name][1]) for field_name in img_fields]

        for field_name, box, text in crops_to_make:
          x1, y1, x2, y2 = box

          #adding padding
          width, height = x2 - x1, y2 - y1
          pad_width, pad_height = round(width * 0.1), round(height * 0.05) # 3% padding
          
          x1 = max(0, round(x1 - pad_width))
          y1 = max(0, round(y1 - pad_height))
          x2 = min(img.width, round(x2 + pad_width))
          y2 = min(img.height, round(y2 + pad_height))

          crop = img.crop((x1, y1, x2, y2))
          crop_name = f"{img_prefix}_{field_name}.jpg"

          crop.save(os.path.join(output_crops_dir, crop_name), quality=95)
          dataset_txt.append(f"{crop_dir}/crops/{crop_name}\t{text}")
        pbar.update(1)
      with open(os.path.join(output_dir, "pdocr_ds.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(dataset_txt) + ("\n" if dataset_txt else ""))


if __name__ == "__main__":
  main()