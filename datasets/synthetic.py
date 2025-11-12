# datasets/synthetic.py
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

def get_loaders(cfg):
    X, y = make_classification(3000, 11, n_informative=6, random_state=42)
    X = MinMaxScaler().fit_transform(X)
    y = y.reshape(-1, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float()),
                              batch_size=cfg['batch_size'], shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test).float(), torch.tensor(y_test).float()),
                             batch_size=cfg['batch_size'])
    return train_loader, test_loader, X_train.shape[1]