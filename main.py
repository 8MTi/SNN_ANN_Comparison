# main.py
import yaml
import torch
import os
from datetime import datetime

# Load config
with open('config.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

# Set seed
torch.manual_seed(42)

# Import dataset
if cfg['dataset'] == 'synthetic':
    from datasets.synthetic import get_loaders
elif cfg['dataset'] == 'mnist':
    from datasets.mnist import get_loaders
elif cfg['dataset'] == 'ecg':
    from datasets.ecg import get_loaders

train_loader, test_loader, input_dim = get_loaders(cfg)

# Import models
from models.ann import ANN
from models.snn import SNN
from utils.train import train_ann, train_snn, evaluate
from utils.energy import estimate_energy
from utils.plot import save_plots

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ann = ANN(input_dim, cfg['hidden_size']).to(device)
snn_net = SNN(input_dim, cfg['hidden_size'], num_steps=cfg['num_steps']).to(device)

print(f"Training on {cfg['dataset'].upper()} | Device: {device}")
print(f"ANN params: {sum(p.numel() for p in ann.parameters()):,}")
print(f"SNN params: {sum(p.numel() for p in snn_net.parameters()):,}")

# Training
ann_history = []
snn_history = []
spike_counts = []

for epoch in range(1, cfg['epochs'] + 1):
    train_ann(ann, train_loader, device)
    ann_loss, ann_acc, _ = evaluate(ann, test_loader, device, is_snn=False)  # SỬA DÒNG NÀY

    train_snn(snn_net, train_loader, device)
    snn_loss, snn_acc, avg_spikes = evaluate(snn_net, test_loader, device, is_snn=True)  # SỬA DÒNG NÀY
    spike_counts.append(avg_spikes)

    ann_history.append((ann_loss, ann_acc))
    snn_history.append((snn_loss, snn_acc))

    print(f"Epoch {epoch:2d} | ANN: {ann_acc:5.2f}% | SNN: {snn_acc:5.2f}% | Spikes: {avg_spikes:.1f}")

# Energy
X_sample = next(iter(test_loader))[0][:1].to(device)
ann_energy = estimate_energy(ann, X_sample, is_snn=False)
snn_energy = estimate_energy(snn_net, sum(spike_counts)/len(spike_counts), is_snn=True)

# Save
os.makedirs('results', exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
name = f"{cfg['dataset']}_{timestamp}"

import numpy as np
np.savez(f"results/{name}.npz",
         ann_acc=[x[1] for x in ann_history],
         snn_acc=[x[1] for x in snn_history],
         ann_energy=ann_energy, snn_energy=snn_energy)

save_plots(ann_history, snn_history, ann_energy, snn_energy, name)

with open(f"results/{name}.txt", 'w') as f:
    f.write(f"ANN Acc: {ann_acc:.2f}%\n")
    f.write(f"SNN Acc: {snn_acc:.2f}%\n")
    f.write(f"ANN Energy: {ann_energy/1e3:.3f} nJ\n")
    f.write(f"SNN Energy: {snn_energy/1e3:.3f} nJ\n")
    f.write(f"Energy Saving: {(1 - snn_energy/ann_energy)*100:.1f}%\n")

print(f"\nResults saved: results/{name}.png")