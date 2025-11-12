# datasets/mnist.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

def get_loaders(cfg):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1))
    ])
    
    train_ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    def binarize(ds):
        X, y = [], []
        for img, label in ds:
            X.append(img)
            y.append(0 if label < 5 else 1)
        return torch.stack(X), torch.tensor(y).float().unsqueeze(1)
    
    X_train, y_train = binarize(train_ds)
    X_test, y_test = binarize(test_ds)
    
    train_loader = DataLoader(torch.utils.data.TensorDataset(X_train, y_train),
                              batch_size=cfg['batch_size'], shuffle=True)
    test_loader = DataLoader(torch.utils.data.TensorDataset(X_test, y_test),
                             batch_size=cfg['batch_size'])
    return train_loader, test_loader, 784