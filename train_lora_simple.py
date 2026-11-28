# LoRA training for qwen3, using mlx_vlm's built in trainer
import json, random
from pathlib import Path
import numpy as np
import mlx.optimizers as optim
from mlx_vlm.utils import load
from mlx_vlm.trainer.datasets import VisionDataset
from mlx_vlm.trainer.sft_trainer import train,TrainingArgs
from mlx_vlm.trainer.utils import get_peft_model

#----Settings---
run_name = 'r16_lr1e-4'  # results go in runs/<run_name>
lora_rank = 16
lora_alpha = 32
lora_dropout = 0.05
learning_rate = 1e-4  #starting lr
min_learning_rate = 5e-6  #minimum lr
warmup_steps = 50   #counted in weight updates
grad_accum = 8  #images per weight update
epochs = 1
val_examples = 100
#-----------------

qwen3 = Path('~/Coding/med_classifier/models/Qwen3-VL-4B-Instruct-bf16').expanduser()
data = Path(__file__).parent/'data/dataset_tight'
run_dir = Path(__file__).parent/'runs'/run_name
run_dir.mkdir(parents=True, exist_ok=True)
random.seed(0); np.random.seed(0)

#load qwen, then add lora layers and freeze the rest of model
model, processor = load(str(qwen3))
lora_layers = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
model = get_peft_model(model,lora_layers,rank=lora_rank,alpha=lora_alpha,dropout=lora_dropout,verbose=False)

#load rows from the metadata for training
def load_split(split):
    rows = []
    for line in open(data/split/'metadata.jsonl'):
        r = json.loads(line)
        rows.append({'images': [str(data/split/r['file_name'])], 'messages': r['messages']})
    return rows

train_set = VisionDataset(load_split('train'),model.config.__dict__,processor,train_on_completions=True)
val_set = VisionDataset(random.sample(load_split('validation'),val_examples),model.config.__dict__,processor,train_on_completions=True)

iters = len(train_set) * epochs
updates = iters // grad_accum

warmup = optim.linear_schedule(min_learning_rate, learning_rate, warmup_steps)
decay = optim.cosine_decay(learning_rate, updates - warmup_steps, min_learning_rate)
optimizer = optim.AdamW(learning_rate=optim.join_schedules([warmup, decay],[warmup_steps]),weight_decay=0.01)

args = TrainingArgs(
    batch_size=1,
    iters=iters,
    gradient_accumulation_steps=grad_accum,
    steps_per_report=10*grad_accum,
    steps_per_eval=100*grad_accum,
    steps_per_save=200*grad_accum,
    val_batches=-1,
    adapter_file=str(run_dir/'adapters.safetensors'),
)
train(model, optimizer, train_set, val_set, args=args, train_on_completions=True)
