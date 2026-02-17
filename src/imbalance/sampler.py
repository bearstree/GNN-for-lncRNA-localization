import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

def make_weighted_sampler(y: np.ndarray):
    y = np.asarray(y).astype(int)
    cls, counts = np.unique(y, return_counts=True)
    freq = {int(c):int(cnt) for c,cnt in zip(cls, counts)}
    w = np.array([1.0/freq[int(label)] for label in y], dtype=np.float32)
    return WeightedRandomSampler(weights=torch.from_numpy(w), num_samples=len(y), replacement=True)
