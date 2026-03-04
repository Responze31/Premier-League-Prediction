import torch
import torch.nn as nn
from torch.utils.data import Dataset


class MatchDS(Dataset):
    """PyTorch dataset for match features"""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class ResBlock(nn.Module):
    """Residual block with BatchNorm"""
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.relu(x + self.block(x)))


class Net(nn.Module):
    """Wider MLP with residual connections and BatchNorm"""
    def __init__(self, d):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(d, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.res1 = ResBlock(256, dropout=0.3)
        self.res2 = ResBlock(256, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.head(x)
