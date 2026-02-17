import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix

def binary_metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    pred = (prob >= threshold).astype(int)

    acc = accuracy_score(y_true, pred)
    try:
        auc = roc_auc_score(y_true, prob)
    except ValueError:
        auc = float("nan")
    f1  = f1_score(y_true, pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, pred) if len(np.unique(y_true))>1 else 0.0
    cm  = confusion_matrix(y_true, pred).tolist()
    return {"acc":acc, "auc":auc, "f1":f1, "mcc":mcc, "cm":cm}, pred
