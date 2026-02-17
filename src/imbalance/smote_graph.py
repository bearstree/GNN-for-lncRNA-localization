"""
Graph-SMOTE (safe baseline).
Creates synthetic positives by mixing node features from two positive graphs (truncating to min num_nodes),
and reusing edges from the first graph after truncation.
"""
import numpy as np
import torch
from torch_geometric.data import Data as PyGData

def augment_with_smote(data_list, target_pos_ratio=0.55, max_aug=500, seed=42):
    rng = np.random.default_rng(seed)
    y = np.array([int(d.y.item()) for d in data_list], dtype=int)
    pos_idx = np.where(y==1)[0]; neg_idx = np.where(y==0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos==0 or n_neg==0:
        return data_list
    total = n_pos+n_neg
    cur = n_pos/total
    if cur >= target_pos_ratio:
        return data_list

    need = int(round((target_pos_ratio*total - n_pos) / max(1e-6, (1-target_pos_ratio))))
    need = max(0, min(need, max_aug))
    if need == 0:
        return data_list

    aug = list(data_list)
    for _ in range(need):
        a,b = rng.choice(pos_idx, size=2, replace=True)
        A = data_list[int(a)]
        B = data_list[int(b)]
        lam = float(rng.beta(10,10))

        n = int(min(A.num_nodes, B.num_nodes))
        if n <= 1:
            continue
        Xa = A.x_attr[:n].clone()
        Xb = B.x_attr[:n].clone()
        X = lam*Xa + (1.0-lam)*Xb

        ei = A.edge_index
        if ei.numel()>0:
            keep = (ei[0] < n) & (ei[1] < n)
            ei2 = ei[:, keep].clone()
            ew2 = A.edge_weight[keep].clone() if hasattr(A,"edge_weight") and A.edge_weight.numel()==ei.size(1) else torch.ones((ei2.size(1),), dtype=torch.float32)
        else:
            ei2 = torch.zeros((2,0), dtype=torch.long)
            ew2 = torch.zeros((0,), dtype=torch.float32)

        syn = PyGData(
            x_attr=X,
            edge_index=ei2,
            edge_weight=ew2,
            y=torch.tensor([1], dtype=torch.long),
            num_nodes=int(n),
        )
        if hasattr(A, "x_idx") and A.x_idx.numel()>=n:
            syn.x_idx = A.x_idx[:n].clone()
        if hasattr(A, "rc_idx") and A.rc_idx.numel()>=n:
            syn.rc_idx = A.rc_idx[:n].clone()
        aug.append(syn)

    return aug
