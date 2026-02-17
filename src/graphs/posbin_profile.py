from collections import Counter, defaultdict
import numpy as np
import torch
from torch_geometric.data import Data
from .base import tokenize, norm_factor, kmer_features

def cosine_knn_edges(X, topk=8):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, 0.0)
    edges = []
    for i in range(sim.shape[0]):
        k = min(topk, sim.shape[0]-1) if sim.shape[0]>1 else 0
        if k<=0: 
            continue
        j_idx = np.argpartition(-sim[i], k)[:k]
        for j in j_idx:
            if sim[i,j] > 0:
                edges.append((i, int(j), float(sim[i,j])))
    return edges

def build_posbin_profile(seq: str, y: int, transcript_id: str, k: int, vocab, k2i, rc_map,
                         inexact=False, n_bins=8, topk=8,
                         max_nodes=512, max_edges=6000):
    toks = tokenize(seq, k, inexact)
    T = len(toks)
    nf = norm_factor(len(seq))
    if T == 0:
        return Data(x_attr=torch.zeros((0, 6+n_bins+1)), edge_index=torch.zeros((2,0), dtype=torch.long),
                    edge_weight=torch.zeros((0,)), y=torch.tensor([y]), transcript_id=transcript_id, num_nodes=0)

    c1 = Counter(toks)
    keep = [km for km,_ in c1.most_common(max_nodes)]
    keep_set = set(keep)
    idx = [k2i[km] for km in keep]

    pos_map = defaultdict(list)
    for i,u in enumerate(toks):
        if u in keep_set:
            pos_map[u].append(i)

    prof = np.zeros((len(keep), n_bins), dtype=np.float32)
    for i,km in enumerate(keep):
        arr = pos_map.get(km, [])
        for p in arr:
            b = int((p / max(1, T)) * n_bins)
            b = min(n_bins-1, max(0, b))
            prof[i, b] += 1.0
    prof = prof / (prof.sum(axis=1, keepdims=True) + 1e-6)

    base = np.vstack([kmer_features(km) for km in keep]).astype(np.float32)
    count_norm = np.array([(1000.0/max(1,len(seq)))*c1[km] for km in keep], dtype=np.float32)
    X = np.hstack([base, count_norm[:,None], prof]).astype(np.float32)

    edges = cosine_knn_edges(prof, topk=topk)
    edges = edges[:max_edges] if len(edges)>max_edges else edges

    if len(edges)==0:
        edge_index = torch.zeros((2,0), dtype=torch.long)
        edge_weight= torch.zeros((0,), dtype=torch.float32)
    else:
        src = [u for u,_,_ in edges]; dst = [v for _,v,_ in edges]; w = [wt for *_,wt in edges]
        edge_index = torch.tensor([src,dst], dtype=torch.long)
        edge_weight= torch.tensor([nf*wt for wt in w], dtype=torch.float32)

    data = Data(
        x_attr=torch.from_numpy(X),
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=torch.tensor([y], dtype=torch.long),
        x_idx=torch.tensor(idx, dtype=torch.long),
        transcript_id=transcript_id,
        num_nodes=int(X.shape[0]),
    )
    return data
