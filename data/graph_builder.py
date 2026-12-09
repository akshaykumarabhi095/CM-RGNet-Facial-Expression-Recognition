"""Anchor-augmented FACS Action-Unit facial landmark graph builder.

Improvements over v1:
  1. Complete contour chains across jaw (0-16) and outer/inner lips (48-67) so no node is isolated.
  2. Cross-region facial anchor edges tying stable central landmarks (nose root 27,
     nose tip 30, inner eye corners 39/42) to brows, mouth corners, and chin — breaking
     cluster translation invariance.
  3. Edge attributes computed in face-bbox coordinates: [dx, dy, dist, group_norm].
"""

from typing import List, Tuple
import torch

_CHAINS: List[Tuple[int, List[int]]] = [
    # True geometric contour path along extracted jaw indices (camera-left -> chin -> camera-right)
    (0, [16, 13, 14, 15, 9, 11, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
    (1, [17, 18, 19, 20, 21]),      # Right eyebrow (camera left)
    (2, [22, 23, 24, 25, 26]),      # Left eyebrow (camera right)
    (3, [27, 28, 29, 30]),          # Nose bridge
    (4, [31, 32, 33, 34, 35]),      # Nose base
]

_RINGS: List[Tuple[int, List[int]]] = [
    (5, [36, 37, 38, 39, 40, 41]),          # Eye (camera left)
    (6, [42, 43, 44, 45, 46, 47]),          # Eye (camera right)
    (7, list(range(48, 60))),               # Outer lips (closed ring)
    (8, list(range(60, 68))),               # Inner lips (closed ring)
]

# Same-side & cross-region facial anchor edges (verified coordinate proximity)
_ANCHOR_PAIRS: List[Tuple[int, int]] = [
    (21, 22), (30, 33), (27, 39), (27, 42),
    (27, 19), (27, 24), (39, 21), (42, 22),
    (39, 17), (42, 26), (39, 31), (42, 35),
    (30, 48), (30, 54), (30, 51), (33, 51),
    (39, 48), (42, 54), (30, 8), (57, 8),
    (48, 14), (54, 4), (39, 13), (42, 2),
    (11, 12), (12, 9), (8, 12),
    # Link inner lips (60-67) to outer lips so all 68 nodes form one connected graph
    (60, 48), (64, 54), (62, 51), (66, 57),
]

_LOOP_GROUP_ID = 10
_NUM_GROUPS = 11  # Groups 0..8 anatomical chains/rings, 9 cross-region anchors, 10 self-loops


def _build_static_edges() -> Tuple[torch.Tensor, torch.Tensor]:
    edge_map = {}

    def add_undirected(u: int, v: int, gid: int) -> None:
        edge_map.setdefault((u, v), gid)
        edge_map.setdefault((v, u), gid)

    for gid, seq in _CHAINS:
        for i in range(len(seq) - 1):
            add_undirected(seq[i], seq[i + 1], gid)

    for gid, seq in _RINGS:
        for i in range(len(seq)):
            add_undirected(seq[i], seq[(i + 1) % len(seq)], gid)

    for u, v in _ANCHOR_PAIRS:
        add_undirected(u, v, 9)

    for i in range(68):
        edge_map[(i, i)] = _LOOP_GROUP_ID

    pairs = sorted(edge_map.keys())
    src = [p[0] for p in pairs]
    dst = [p[1] for p in pairs]
    gids = [edge_map[p] / float(_NUM_GROUPS) for p in pairs]
    return torch.tensor([src, dst], dtype=torch.long), torch.tensor(gids, dtype=torch.float32)


STATIC_EDGE_INDEX, STATIC_EDGE_GROUP_NORM = _build_static_edges()


def build_batch_landmark_graph(
    landmarks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert batched (B, 68, 6) landmarks into batched PyG-compatible graph tensors.

    Args:
        landmarks: (B, 68, 6) [x_img, y_img, x_bbox, y_bbox, z_norm, valid_flag]

    Returns:
        node_x:     (B * 68, 4) centered bbox coords [(x_bbox-0.5)*2, (y_bbox-0.5)*2, z, valid]
        edge_index: (2, B * E)
        edge_attr:  (B * E, 4) [dx, dy, eucl_dist, group_norm]
        batch_vec:  (B * 68,) graph membership indices
    """
    b, n, _ = landmarks.shape
    device = landmarks.device
    dtype = landmarks.dtype

    base_ei = STATIC_EDGE_INDEX.to(device)
    base_gn = STATIC_EDGE_GROUP_NORM.to(device=device, dtype=dtype)
    num_e = base_ei.shape[1]

    # Node features in centered face-bbox coordinates [-1, 1]
    x_bbox = landmarks[:, :, 2]
    y_bbox = landmarks[:, :, 3]
    z_norm = landmarks[:, :, 4]
    valid = landmarks[:, :, 5]
    node_x = torch.stack([(x_bbox - 0.5) * 2.0, (y_bbox - 0.5) * 2.0, z_norm, valid], dim=-1)
    node_x = node_x.reshape(b * n, 4)

    # Vectorized edge attributes across the batch
    src_idx, dst_idx = base_ei[0], base_ei[1]
    coords_bbox = landmarks[:, :, 2:4]  # (B, 68, 2)
    diff = coords_bbox[:, dst_idx, :] - coords_bbox[:, src_idx, :]  # (B, E, 2)
    dist = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + 1e-8)
    gn = base_gn.view(1, num_e, 1).expand(b, num_e, 1)
    edge_attr = torch.cat([diff, dist, gn], dim=-1).reshape(b * num_e, 4)

    offsets = (torch.arange(b, device=device, dtype=torch.long) * n).view(b, 1, 1)
    edge_index = (base_ei.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, b * num_e)
    batch_vec = torch.arange(b, device=device, dtype=torch.long).unsqueeze(1).expand(b, n).reshape(b * n)
    return node_x, edge_index, edge_attr, batch_vec
