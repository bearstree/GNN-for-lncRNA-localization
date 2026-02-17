from .gcn import GCNModel
from .gat import GATv2Model
from .sage import GraphSAGEModel
from .gin import GINModel

def make_model(name: str, in_dim: int, hidden: int=128, dropout: float=0.2):
    name = name.lower()
    if name == "gcn":
        return GCNModel(in_dim, hidden=hidden, dropout=dropout)
    if name == "gat":
        return GATv2Model(in_dim, hidden=hidden, dropout=dropout)
    if name == "sage":
        return GraphSAGEModel(in_dim, hidden=hidden, dropout=dropout)
    if name == "gin":
        return GINModel(in_dim, hidden=hidden, dropout=dropout)
    raise ValueError(f"Unknown model={name}. Choose from gcn/gat/sage/gin.")
