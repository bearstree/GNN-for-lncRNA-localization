from collections import Counter, defaultdict
import math
import numpy as np
import torch
from torch_geometric.data import Data
from .base import tokenize, norm_factor, kmer_features
from .kmer_vocab import revcomp

def build_npmi_rc_gapped(seq: str, y: int, transcript_id: str, k: int, vocab, k2i, rc_map,
                         inexact=False, g_max=3, rc_band=24, rc_global_w=0.15,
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
    for g in range(1, g_max+1):
        for i in range(T-g):
            a, b = toks[i], toks[i+g]
            if a in keep_set and b in keep_set:
                c2[(a,b)] += 1

    total_pairs = sum(c2.values()) if len(c2)>0 else 1
    total_unigrams = sum(c1.values())

    edges = []
    for (a,b),cab in c2.most_common(max_edges):
        pa = c1[a]/total_unigrams
        pb = c1[b]/total_unigrams
        pab = cab/total_pairs
        pmi = math.log((pab + 1e-12)/ (pa*pb + 1e-12))
        npmi = pmi / (-math.log(pab + 1e-12))
        if npmi > 0:
            edges.append((loc[k2i[a]], loc[k2i[b]], float(npmi)*nf))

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
            edges.append((loc[k2i[u]], loc[k2i[ru]], 0.4*score*nf))

    for km in keep:
        a = k2i[km]; b = rc_map[a]
        if a != b and b in loc:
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
    mean_pos = np.zeros(len(keep), np.float32); std_pos = np.zeros(len(keep), np.float32); count_norm = np.zeros(len(keep), np.float32)
    for i,km in enumerate(keep):
        arr = pos_by.get(km, [])
        c = len(arr)
        count_norm[i] = (1000.0/max(1, len(seq))) * c
        if c>0:
            m = float(np.mean(arr)); s = float(np.std(arr)) if c>1 else 0.0
            mean_pos[i] = (m+1.0)/(T+1.0); std_pos[i] = s/(T+1.0)
    x_attr = np.hstack([base, count_norm[:,None], mean_pos[:,None], std_pos[:,None]]).astype(np.float32)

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
