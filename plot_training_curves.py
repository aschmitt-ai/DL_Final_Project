import re
from pathlib import Path
import matplotlib.pyplot as plt

#----Settings------
runs = None
grad_accum = 8
#-----------------

runs_dir = Path(__file__).parent/'runs'
run_names = runs or sorted(p.name for p in runs_dir.iterdir() if (p/'train.log').exists())

fig_loss, ax_loss = plt.subplots(figsize=(6.5, 4.5))
fig_lr, ax_lr = plt.subplots(figsize=(6.5, 4.5))
for name in run_names:
    text = re.sub(r'\x1b\[[0-9;]*m', '', (runs_dir/name/'train.log').read_text())
    train = re.findall(r'Iter (\d+): Train loss ([\d.]+), Learning Rate ([\d.e+-]+)',text)
    val = re.findall(r'Iter (\d+): Val loss ([\d.]+)', text)
    train_steps = [int(i)/grad_accum for i,_,_ in train]
    train_losses = [float(l) for _,l,_ in train]
    lrs = [float(lr) for _,_,lr in train]
    val_steps = [int(i)/grad_accum for i,_ in val]
    val_losses = [float(l) for _,l in val]

    line, = ax_loss.plot(train_steps,train_losses,alpha=0.6,label=f'{name} train')
    ax_loss.plot(val_steps,val_losses, marker='o',markersize=3, color=line.get_color(),label=f'{name} val')
    ax_lr.plot(train_steps, lrs, color=line.get_color(), label=name)
ax_loss.set(title='Loss curve', xlabel='step', ylabel='cross-entropy', yscale='log')
ax_lr.set(title='Learning rate curve',xlabel='step',ylabel='learning rate')
for ax in (ax_loss, ax_lr):
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig_loss.tight_layout()
fig_lr.tight_layout()
fig_loss.savefig(runs_dir/'loss_curve.png',dpi=150)
fig_lr.savefig(runs_dir/'lr_curve.png',dpi=150)
plt.show()
