from dataclasses import dataclass
from typing import Any, List
import numpy as np
import torch
from torch_geometric.data import Data

@dataclass
class GraphBundle:
    train: List[Data]
    test: List[Data]
    train_meta: Any
    test_meta: Any

def norm_factor(seq_len: int) -> float:
    return 1000.0 / max(1, seq_len)

def tokenize(seq: str, k: int, inexact: bool=False):
    s = str(seq).upper()
    if len(s) < k:
        return []
    toks = [s[i:i+k] for i in range(len(s)-k+1)]
    if inexact and k >= 3:
        mid = k // 2
        toks = [t[:mid] + "A" + t[mid+1:] for t in toks]
    return toks

def kmer_features(kmer: str):
    L = len(kmer)
    A = kmer.count("A")/L; C = kmer.count("C")/L; G = kmer.count("G")/L; T = kmer.count("T")/L
    GC = G + C
    from .kmer_vocab import revcomp
    pal = 1.0 if kmer == revcomp(kmer) else 0.0
    return np.array([A,C,G,T,GC,pal], dtype=np.float32)
