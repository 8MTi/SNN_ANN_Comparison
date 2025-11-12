# utils/train.py
import torch
import torch.nn as nn
import torch.nn.functional as F

criterion = nn.MSELoss()
opt_ann = None
opt_snn = None

def train_ann(model, loader, device):
    global opt_ann
    if opt_ann is None:
        opt_ann = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        opt_ann.zero_grad()
        out = model(X).squeeze()
        loss = criterion(out, y.squeeze())
        loss.backward()
        opt_ann.step()

def train_snn(model, loader, device):
    global opt_snn
    if opt_snn is None:
        opt_snn = torch.optim.Adam(model.parameters(), lr=5e-4)
    model.train()
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        opt_snn.zero_grad()
        spk_rec = model(X)
        out = spk_rec.mean(0).squeeze()
        loss = criterion(out, y.squeeze())
        loss.backward()
        opt_snn.step()

def evaluate(model, loader, device, is_snn):
    model.eval()
    total_acc = total_loss = count = 0
    total_spikes = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            if is_snn:
                spk_rec = model(X)
                out = spk_rec.mean(0).squeeze()
                total_spikes += spk_rec.sum().item()
            else:
                out = model(X).squeeze()
            loss = criterion(out, y.squeeze())
            acc = ((torch.sigmoid(out) > 0.5) == y.squeeze()).float().mean().item() * 100
            total_loss += loss.item()
            total_acc += acc
            count += 1
    avg_spikes = total_spikes / (len(loader.dataset) * (model.num_steps if is_snn else 1))
    return total_loss/count, total_acc/count, avg_spikes