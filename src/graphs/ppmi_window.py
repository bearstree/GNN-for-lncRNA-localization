from collections import Counter
import math
import numpy as np
import torch
from torch_geometric.data import Data
from .base import tokenize, norm_factor, kmer_features

def build_ppmi_window(seq: str, y: int, transcript_id: str, k: int, vocab, k2i, rc_map,
                      inexact=False, window=6, rc_global_w=0.10,
                      max_nodes=512, max_edges=6000):
    toks = tokenize(seq, k, inexact)
    T = len(toks)
    nf = norm_factor(len(seq))
    if T == 0:
        return Data(x_attr=torch.zeros((0, 9)), edge_index=torch.zeros((2,0), dtype=torch.long),
                    edge_weight=torch.zeros((0,)), y=torch.tensor([y]), transcript_id=transcript_id, num_nodes=0)

    c1 = Counter(toks)
    keep = [km for km,_ in c1.most_common(max_nodes)]
    keep_set = set(keep)
    idx = [k2i[km] for km in keep]
    loc = {k2i[km]: i for i,km in enumerate(keep)}

    c2 = Counter()
    for i in range(T):
        a = toks[i]
        if a not in keep_set: continue
        jmax = min(T, i+window+1)
        for j in range(i+1, jmax):
            b = toks[j]
            if b in keep_set:
                c2[(a,b)] += 1
                c2[(b,a)] += 1

    total = sum(c2.values()) if len(c2)>0 else 1
    total1 = sum(c1.values())

    edges = []
    for (a,b),cab in c2.most_common(max_edges):
        pa = c1[a]/total1
        pb = c1[b]/total1
        pab = cab/total
        pmi = math.log((pab + 1e-12)/ (pa*pb + 1e-12))
        ppmi = max(0.0, pmi)
        if ppmi>0:
            edges.append((loc[k2i[a]], loc[k2i[b]], float(ppmi)*nf))

    if len(edges)==0:
        edge_index = torch.zeros((2,0), dtype=torch.long)
        edge_weight= torch.zeros((0,), dtype=torch.float32)
    else:
        src = [u for u,_,_ in edges]; dst = [v for _,v,_ in edges]; w = [wt for *_,wt in edges]
        edge_index = torch.tensor([src,dst], dtype=torch.long)
        edge_weight= torch.tensor(w, dtype=torch.float32)

    base = np.vstack([kmer_features(km) for km in keep]).astype(np.float32)
    count_norm = np.array([(1000.0/max(1,len(seq)))*c1[km] for km in keep], dtype=np.float32)
    x_attr = np.hstack([base, count_norm[:,None], np.zeros((len(keep),2), np.float32)]).astype(np.float32)

    data = Data(
        x_attr=torch.from_numpy(x_attr),
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=torch.tensor([y], dtype=torch.long),
        x_idx=torch.tensor(idx, dtype=torch.long),
        transcript_id=transcript_id,
        num_nodes=int(x_attr.shape[0]),
    )
    return data
