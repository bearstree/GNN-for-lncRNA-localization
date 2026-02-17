import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphNorm, AttentionalAggregation

class GCNModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int=128, dropout: float=0.2):
        super().__init__()
        self.lin0 = nn.Linear(in_dim, hidden)
        self.conv1 = GCNConv(hidden, hidden, normalize=True)
        self.norm1 = GraphNorm(hidden)
        self.conv2 = GCNConv(hidden, hidden, normalize=True)
        self.norm2 = GraphNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.readout = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(hidden,1)))
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, data):
        x = data.x_attr
        ei = data.edge_index
        ew = getattr(data, "edge_weight", None)
        h = F.relu(self.lin0(x))
        h = self.conv1(h, ei, ew); h = self.norm1(h); h = F.relu(h); h = self.drop(h)
        h = self.conv2(h, ei, ew); h = self.norm2(h); h = F.relu(h)
        g = self.readout(h, data.batch)
        return self.head(g).view(-1)
