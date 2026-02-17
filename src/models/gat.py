import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GraphNorm, AttentionalAggregation

class GATv2Model(nn.Module):
    def __init__(self, in_dim: int, hidden: int=128, dropout: float=0.2, heads: int=4):
        super().__init__()
        self.lin0 = nn.Linear(in_dim, hidden)
        self.gat1 = GATv2Conv(hidden, hidden//heads, heads=heads, edge_dim=1, dropout=dropout)
        self.norm1 = GraphNorm(hidden)
        self.gat2 = GATv2Conv(hidden, hidden//heads, heads=heads, edge_dim=1, dropout=dropout)
        self.norm2 = GraphNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.readout = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(hidden,1)))
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, data):
        x = data.x_attr
        ei = data.edge_index
        ew = getattr(data, "edge_weight", None)
        ea = ew.view(-1,1) if ew is not None and ew.numel()>0 else None
        h = F.relu(self.lin0(x))
        h = self.gat1(h, ei, ea); h = self.norm1(h); h = F.elu(h); h = self.drop(h)
        h = self.gat2(h, ei, ea); h = self.norm2(h); h = F.elu(h)
        g = self.readout(h, data.batch)
        return self.head(g).view(-1)
