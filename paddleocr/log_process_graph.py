import re, os
import pandas as pd
import matplotlib.pyplot as plt

LOG = "/Users/nikhil/Downloads/paddleocr_tr_train.log"
OUT_DIR = "train_log_imgs"
os.makedirs(OUT_DIR, exist_ok=True)
TEXT = open(LOG, encoding="utf-8").read()

TRAIN_RE = re.compile(
    r".{22}ppocr INFO: epoch: \[(\d)/\d\], global_step: (\d+), lr: ([\d.]+), "
    r"acc: ([\d.]+), norm_edit_dis: ([\d.]+), CTCLoss: ([\d.]+), NRTRLoss: ([\d.]+), loss: ([\d.]+), "
    r"avg_reader_cost: [\d.]+ s, avg_batch_cost: [\d.]+ s, avg_samples: [\d.]+, ips: [\d.]+")
train = pd.DataFrame([dict(epoch=int(m[0]), epochs=7, step=int(m[1]), lr=float(m[2]), acc=float(m[3]), norm_edit_dis=float(m[4]),
                           ctc_loss=float(m[5]), nrtr_loss=float(m[6]), loss=float(m[7])) for m in TRAIN_RE.findall(TEXT)])

EV_RE = re.compile(r".{22}ppocr INFO: cur metric, acc: ([\d.]+), norm_edit_dis: ([\d.]+), fps: [\d.]+")
evals, last_step = [], 0
for line in TEXT.split("\n"):
    m = TRAIN_RE.search(line)
    if m: 
        epoch, last_step = int(m.group(1)), int(m.group(2))
    e = EV_RE.search(line)
    if e:
        evals.append(dict(step=last_step, epoch=epoch, acc=float(e.group(1)), norm_edit_dis=float(e.group(2))))
evals = pd.DataFrame(evals)

print("Per-Epoch Training Means:")
print(train.groupby("epoch")[["loss", "ctc_loss", "nrtr_loss", "acc", "norm_edit_dis"]].mean().round(3), "\n")
print("Validation Evals:")
print(evals.round(4).to_string(index=False), "\n")

best_accuracy_step = evals[evals["acc"] == evals["acc"].max()].iloc[0]
print(f"Best: Accuracy {best_accuracy_step["acc"]:.4f}, Norm Edit Distance {best_accuracy_step["norm_edit_dis"]:.4f} at step {int(best_accuracy_step["step"])} (Epoch {int(best_accuracy_step["epoch"])})")


fig, ax = plt.subplots(1, 4, figsize=(20, 4))
ax[0].plot(train["step"], train["loss"], label="Total")
ax[0].plot(train["step"], train["ctc_loss"], label="Connectionist Temporal Classification (CTC) Loss")
ax[0].set_title("Training Loss")
ax[0].set_yscale("log")
ax[0].legend()

ax[1].plot(train["step"], train["acc"])
ax[1].set_title("Training Accuracy")

ax[2].plot(evals["step"], evals["acc"], marker="o", label="Accuracy")
ax[2].plot(evals["step"], evals["norm_edit_dis"], marker="o", label="Normalized Edit Distance")
ax[2].set_title("Validation Metrics")
ax[2].legend()

ax[3].plot(train["step"], train["lr"])
ax[3].set_title("Learning Rate Schedule")
for a in ax: 
    a.set_xlabel("Step")
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/curves.png", dpi=130)