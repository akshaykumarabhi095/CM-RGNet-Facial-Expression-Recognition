"""Edge-Enhanced GATv2 landmark graph encoder with anchor topology."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.graph_builder import build_batch_landmark_graph


def scatter_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Pure-PyTorch numerically stable grouped softmax over destination nodes."""
    src_f = src.float()
    idx = index.unsqueeze(-1).expand_as(src_f)
    max_val = torch.full((num_nodes, src_f.shape[1]), float("-inf"), device=src_f.device, dtype=torch.float32)
    max_val.scatter_reduce_(0, idx, src_f, reduce="amax", include_self=True)
    max_val = torch.where(torch.isfinite(max_val), max_val, torch.zeros_like(max_val))
    exp_val = torch.exp(src_f - max_val[index])
    denom = torch.zeros_like(max_val)
    denom.index_add_(0, index, exp_val)
    return exp_val / denom[index].clamp(min=1e-12)


class EdgeEnhancedGATConv(nn.Module):
    """Multi-head GAT layer conditioning attention and values on 4D geometric edge attributes."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int = 4,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must divide by heads ({heads})")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.dropout = dropout

        self.lin_node = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.att_vec = nn.Parameter(torch.empty(heads, self.head_dim * 3))
        nn.init.xavier_uniform_(self.att_vec)

        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = x.shape[0]
        h_node = self.lin_node(x).view(n_nodes, self.heads, self.head_dim)
        h_edge = self.lin_edge(edge_attr).view(edge_attr.shape[0], self.heads, self.head_dim)

        src, dst = edge_index[0], edge_index[1]
        cat = torch.cat([h_node[src], h_node[dst], h_edge], dim=-1)  # (E, H, 3*d)
        e_logits = (F.leaky_relu(cat, negative_slope=0.2) * self.att_vec.unsqueeze(0)).sum(dim=-1)

        alpha = scatter_softmax(e_logits, dst, num_nodes=n_nodes)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        msg = (h_node[src] + h_edge) * alpha.unsqueeze(-1)
        out = torch.zeros(h_node.shape, device=msg.device, dtype=msg.dtype)
        out.index_add_(0, dst, msg)
        out = out.reshape(n_nodes, self.heads * self.head_dim)
        return F.gelu(self.norm(out.to(h_node.dtype) + self.res_proj(x)))


class AnchorLandmarkEncoder(nn.Module):
    """2-layer EdgeEnhancedGAT encoder outputting per-node (B, 68, 256) embeddings."""

    def __init__(
        self,
        node_in_dim: int = 4,
        edge_dim: int = 4,
        hidden_dim: int = 128,
        out_dim: int = 256,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.conv1 = EdgeEnhancedGATConv(hidden_dim, hidden_dim, edge_dim=edge_dim, heads=heads, dropout=dropout)
        self.conv2 = EdgeEnhancedGATConv(hidden_dim, out_dim, edge_dim=edge_dim, heads=heads, dropout=dropout)

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """Encode (B, 68, 6) landmarks -> (B, 68, out_dim) node features."""
        b, n, _ = landmarks.shape
        node_x, edge_index, edge_attr, _ = build_batch_landmark_graph(landmarks)
        h = self.in_proj(node_x)
        h = self.conv1(h, edge_index, edge_attr)
        h = self.conv2(h, edge_index, edge_attr)
        return h.view(b, n, -1)
