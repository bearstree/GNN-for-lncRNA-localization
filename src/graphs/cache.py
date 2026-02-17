import os
import torch
from .base import GraphBundle

def cache_path(cache_dir: str, cell_line: str, graph_type: str, k: int, inexact: int) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    d = os.path.join(cache_dir, f"{cell_line}__{graph_type}__k{k}__inexact{inexact}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "bundle.pt")

def save_bundle(path: str, bundle: GraphBundle):
    torch.save({
        "train": bundle.train,
        "test": bundle.test,
        "train_meta": bundle.train_meta,
        "test_meta": bundle.test_meta,
    }, path)

def load_bundle(path: str) -> GraphBundle:
    obj = torch.load(path, weights_only=False)
    return GraphBundle(train=obj["train"], test=obj["test"], train_meta=obj["train_meta"], test_meta=obj["test_meta"])
