import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, GraphNorm, AttentionalAggregation

def mlp(in_dim, hidden, out_dim, dropout):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(hidden, out_dim)
    )

class GINModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int=128, dropout: float=0.2):
        super().__init__()
        self.lin0 = nn.Linear(in_dim, hidden)
        self.conv1 = GINEConv(nn=mlp(hidden, hidden, hidden, dropout), edge_dim=1)
        self.norm1 = GraphNorm(hidden)
        self.conv2 = GINEConv(nn=mlp(hidden, hidden, hidden, dropout), edge_dim=1)
        self.norm2 = GraphNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.readout = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(hidden,1)))
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, data):
        x = data.x_attr
        ei = data.edge_index
        ew = getattr(data, "edge_weight", None)
        ea = ew.view(-1,1) if ew is not None and ew.numel()>0 else torch.zeros((ei.size(1),1), device=x.device)
        h = F.relu(self.lin0(x))
        h = self.conv1(h, ei, ea); h = self.norm1(h); h = F.relu(h); h = self.drop(h)
        h = self.conv2(h, ei, ea); h = self.norm2(h); h = F.relu(h)
        g = self.readout(h, data.batch)
        return self.head(g).view(-1)
