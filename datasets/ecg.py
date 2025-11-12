# datasets/ecg.py
import numpy as np
import os
from torch.utils.data import DataLoader, TensorDataset

def get_loaders(cfg):
    base = "npy_files"
    files = ["input_train_fe.npy", "output_train_fe.npy", "input_test_fe.npy", "output_test_fe.npy"]
    if not all(os.path.exists(os.path.join(base, f)) for f in files):
        raise FileNotFoundError("ECG .npy files not found in npy_files/")
    
    X_train = np.load(os.path.join(base, files[0]))
    y_train = np.load(os.path.join(base, files[1]))
    X_test = np.load(os.path.join(base, files[2]))
    y_test = np.load(os.path.join(base, files[3]))
    
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float()),
                              batch_size=cfg['batch_size'], shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test).float(), torch.tensor(y_test).float()),
                             batch_size=cfg['batch_size'])
    return train_loader, test_loader, X_train.shape[1]