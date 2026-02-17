import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch_geometric.loader import DataLoader

from ..utils.metrics import binary_metrics
from ..imbalance.sampler import make_weighted_sampler
from ..imbalance.smote_graph import augment_with_smote
from .trainer import train_one_fold

def run_cv(train_graphs, test_graphs, make_model_fn, device,
           out_dir, epochs=25, batch_size=32, lr=1e-3, weight_decay=1e-4,
           n_splits=5, seed=42, imbalance="smote", target_pos_ratio=0.55):
    os.makedirs(out_dir, exist_ok=True)
    y = np.array([int(d.y.item()) for d in train_graphs], dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_prob = np.zeros(len(train_graphs), dtype=np.float32)
    test_fold_probs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros_like(y), y), 1):
        tr_list = [train_graphs[i] for i in tr_idx]
        va_list = [train_graphs[i] for i in va_idx]
        y_tr = np.array([int(d.y.item()) for d in tr_list], dtype=int)

        sampler = None
        pos_weight = None
        if imbalance == "sampler":
            sampler = make_weighted_sampler(y_tr)
        elif imbalance == "pos_weight":
            pos = max(1, int(y_tr.sum()))
            neg = max(1, int((y_tr==0).sum()))
            pos_weight = torch.tensor([neg/pos], dtype=torch.float32)
        elif imbalance == "smote":
            tr_list = augment_with_smote(tr_list, target_pos_ratio=target_pos_ratio, seed=seed+fold)

        in_dim = int(tr_list[0].x_attr.size(1)) if len(tr_list)>0 else int(train_graphs[0].x_attr.size(1))
        model = make_model_fn(in_dim)

        curve_csv = os.path.join(out_dir, f"fold{fold}_curve.csv")
        model, va_prob, va_y, hist = train_one_fold(
            model, tr_list, va_list, device,
            epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
            sampler=sampler, pos_weight=pos_weight,
            early_patience=6, out_curve_csv=curve_csv
        )
        oof_prob[va_idx] = va_prob

        # test predictions
        te_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
        model.eval()
        te_prob = []
        with torch.no_grad():
            for batch in te_loader:
                batch = batch.to(device)
                logits = model(batch)
                te_prob.append(torch.sigmoid(logits).cpu().numpy())
        te_prob = np.concatenate(te_prob) if te_prob else np.array([])
        test_fold_probs.append(te_prob)

        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()

    test_prob = np.mean(np.stack(test_fold_probs, axis=0), axis=0)

    tr_metrics, _ = binary_metrics(y, oof_prob, threshold=0.5)
    te_y = np.array([int(d.y.item()) for d in test_graphs], dtype=int)
    te_metrics, _ = binary_metrics(te_y, test_prob, threshold=0.5)

    pd.DataFrame([{
        "train": tr_metrics,
        "test": te_metrics
    }]).to_json(os.path.join(out_dir, "metrics.json"), orient="records", indent=2)

    return oof_prob, test_prob, tr_metrics, te_metrics
