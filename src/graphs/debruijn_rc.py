from collections import Counter, defaultdict
import numpy as np
import torch
from torch_geometric.data import Data
from .base import tokenize, norm_factor, kmer_features
from .kmer_vocab import revcomp

def build_debruijn_rc(seq: str, y: int, transcript_id: str, k: int, vocab, k2i, rc_map,
                      inexact=False, add_skip2=True, skip2_w=0.5, rc_band=24, rc_global_w=0.25,
                      max_nodes=512, max_edges=8000):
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

    e1 = Counter()
    for i in range(T-1):
        a,b = toks[i], toks[i+1]
        if a in keep_set and b in keep_set:
            e1[(a,b)] += 1
    edges = []
    for (a,b),cab in e1.most_common(max_edges):
        edges.append((loc[k2i[a]], loc[k2i[b]], float(cab)*nf))

    if add_skip2 and T>2:
        e2 = Counter()
        for i in range(T-2):
            a,b = toks[i], toks[i+2]
            if a in keep_set and b in keep_set:
                e2[(a,b)] += 1
        for (a,b),cab in e2.most_common(max_edges):
            edges.append((loc[k2i[a]], loc[k2i[b]], skip2_w*float(cab)*nf))

    pos_by = defaultdict(list)
    for i,u in enumerate(toks):
        if u in keep_set: pos_by[u].append(i)
    for u in list(pos_by.keys()):
        ru = revcomp(u)
        if ru not in pos_by: continue
        A = pos_by[u]; B = pos_by[ru]
        j=0; score=0.0
        for i in A:
            while j<len(B) and B[j] < i-rc_band: j+=1
            jj=j
            while jj<len(B) and B[jj] <= i+rc_band:
                gap = abs(B[jj]-i); score += 1.0/(1.0+gap); jj+=1
        if score>0:
            edges.append((loc[k2i[u]], loc[k2i[ru]], 0.6*score*nf))

    for km in keep:
        a = k2i[km]; b = rc_map[a]
        if a!=b and b in loc:
            edges.append((loc[a], loc[b], rc_global_w*nf))
            edges.append((loc[b], loc[a], rc_global_w*nf))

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

    rc_idx = np.full((len(keep),), -1, dtype=np.int64)
    for i,km in enumerate(keep):
        r = revcomp(km)
        if r in keep_set:
            rc_idx[i] = loc[k2i[r]]

    data = Data(
        x_attr=torch.from_numpy(x_attr),
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=torch.tensor([y], dtype=torch.long),
        x_idx=torch.tensor(idx, dtype=torch.long),
        rc_idx=torch.tensor(rc_idx, dtype=torch.long),
        transcript_id=transcript_id,
        num_nodes=int(x_attr.shape[0]),
    )
    return data
