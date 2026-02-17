import os
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

def train_one_fold(model, train_list, val_list, device,
                   epochs=25, batch_size=32, lr=1e-3, weight_decay=1e-4,
                   sampler=None, pos_weight=None, early_patience=6, out_curve_csv=None):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device)) if pos_weight is not None else nn.BCEWithLogitsLoss()

    tr_loader = DataLoader(train_list, batch_size=batch_size, sampler=sampler) if sampler is not None                 else DataLoader(train_list, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(val_list, batch_size=batch_size, shuffle=False)

    best_auc = -1.0; best_state = None; bad = 0
    history = {"epoch":[], "train_loss":[], "val_loss":[], "val_auc":[]}

    for ep in range(1, epochs+1):
        model.train()
        tr_losses = []
        for batch in tr_loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = loss_fn(logits, batch.y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        train_loss = float(np.mean(tr_losses)) if tr_losses else 0.0

        model.eval()
        va_losses = []; probs=[]; ys=[]
        with torch.no_grad():
            for batch in va_loader:
                batch = batch.to(device)
                logits = model(batch)
                loss = loss_fn(logits, batch.y.float())
                va_losses.append(float(loss.item()))
                probs.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(batch.y.cpu().numpy())
        probs = np.concatenate(probs) if probs else np.array([])
        ys = np.concatenate(ys) if ys else np.array([])
        val_loss = float(np.mean(va_losses)) if va_losses else 0.0
        try:
            val_auc = roc_auc_score(ys, probs) if len(np.unique(ys))>1 else 0.5
        except ValueError:
            val_auc = 0.5

        scheduler.step(val_auc)

        history["epoch"].append(ep)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= early_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # final val probs
    model.eval()
    probs=[]; ys=[]
    with torch.no_grad():
        for batch in va_loader:
            batch = batch.to(device)
            logits = model(batch)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(batch.y.cpu().numpy())
    probs = np.concatenate(probs) if probs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])

    if out_curve_csv:
        os.makedirs(os.path.dirname(out_curve_csv), exist_ok=True)
        import pandas as pd
        pd.DataFrame(history).to_csv(out_curve_csv, index=False)

    return model, probs, ys, history
