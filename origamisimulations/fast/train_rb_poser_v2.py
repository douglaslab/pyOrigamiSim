#!/usr/bin/env python3
"""RB Poser v2: Reverse-Folding Synthetic 3D Multi-Body Corpus (1,600 assemblies) +
SE(3)-Invariant All-Pairs Body-Distance Graph Transformer (AlphaFold-style rigid-body distogram).
Predicts true 3D Euclidean body-to-body distance matrices D_hat from body shapes + anchor-linker topology,
then converts D_hat -> 3D MDS + Kabsch orientation + fast SE(3) clash/linker projection!"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / "weights"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Reverse-Folding Synthetic 3D Multi-Body Generator (1,600 diverse designs)
# ---------------------------------------------------------------------------
def _make_struts_from_edges(verts: np.ndarray, edges: list[tuple[int, int]], rng: np.random.Generator,
                            radius_nm: float = 2.5, n_links_per_vertex: int = 2):
    """Turn a 3D wireframe (vertices + edges) into K elongated DNA origami rigid-body struts
    with exact surface anchors near vertices and realistic ssDNA linker contour lengths."""
    K = len(edges)
    coms = []
    pca_stds = []
    R_true = []
    end_anchors_world = []  # list of (body_idx, vertex_idx, local_anchor, world_anchor)
    v_to_anchors = {vi: [] for vi in range(len(verts))}

    for bi, (u, v) in enumerate(edges):
        p0, p1 = verts[u], verts[v]
        vec = p1 - p0
        L = float(np.linalg.norm(vec))
        axis = vec / max(L, 1e-6)
        com = 0.5 * (p0 + p1)
        # Build orthonormal frame with x = strut axis
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y = np.cross(axis, ref); y /= (np.linalg.norm(y) + 1e-8)
        z = np.cross(axis, y)
        R = np.column_stack([axis, y, z])  # columns are body local axes in world
        coms.append(com)
        R_true.append(R)
        w1 = radius_nm * rng.uniform(0.7, 1.4)
        w2 = radius_nm * rng.uniform(0.6, 1.1)
        pca_stds.append([L / 3.46, w1, w2])  # uniform rod std = L/sqrt(12)
        # Anchors slightly inset from vertex (realistic blunt-end spacing ~ 1.5-3.0 nm)
        inset = min(L * 0.14, rng.uniform(1.2, 2.8))
        for side, vid in [(-1.0, u), (+1.0, v)]:
            for _ in range(n_links_per_vertex):
                off = np.array([side * (0.5 * L - inset), rng.normal(0, w1 * 0.45), rng.normal(0, w2 * 0.45)])
                w_pt = com + R @ off
                v_to_anchors[vid].append((bi, off, w_pt))

    links = []
    for vid, alist in v_to_anchors.items():
        # Connect pairs of distinct bodies meeting at vertex vid
        by_b = {}
        for bi, loc, wpt in alist:
            by_b.setdefault(bi, []).append((loc, wpt))
        blist = list(by_b.keys())
        for i in range(len(blist)):
            for j in range(i + 1, len(blist)):
                b1, b2 = blist[i], blist[j]
                loc1, w1 = by_b[b1][0]
                loc2, w2 = by_b[b2][0]
                d_true = float(np.linalg.norm(w1 - w2))
                L_max = max(0.75, d_true * rng.uniform(1.05, 1.45) + rng.uniform(0.2, 1.2))
                links.append({"b1": b1, "b2": b2, "a1_local": loc1.tolist(), "a2_local": loc2.tolist(), "L_max_nm": L_max})
                if len(by_b[b1]) > 1 and len(by_b[b2]) > 1 and rng.random() < 0.7:
                    loc1b, w1b = by_b[b1][1]
                    loc2b, w2b = by_b[b2][1]
                    d_t2 = float(np.linalg.norm(w1b - w2b))
                    links.append({"b1": b1, "b2": b2, "a1_local": loc1b.tolist(), "a2_local": loc2b.tolist(), "L_max_nm": max(0.75, d_t2 * rng.uniform(1.05, 1.45) + 0.4)})

    coms = np.asarray(coms, dtype=np.float64)
    D_true = np.linalg.norm(coms[:, None, :] - coms[None, :, :], axis=-1)
    bodies = [{"body_idx": i, "n_beads": int(rng.integers(600, 5000)), "pca_std_nm": pca_stds[i]} for i in range(K)]
    return {"bodies": bodies, "links": links, "D_true": D_true}


def generate_one_synthetic(rng: np.random.Generator) -> dict:
    fam = rng.choice(["tetra", "octa", "icosa", "prism", "bipyramid", "ring2d", "hexagon_tiles", "star3d", "hinge_chain", "layered"])
    scale = rng.uniform(18.0, 55.0)

    if fam == "tetra":
        verts = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=np.float64) / math.sqrt(3) * scale * 0.7
        verts += rng.normal(0, scale * 0.04, size=verts.shape)
        edges = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
        return _make_struts_from_edges(verts, edges, rng)

    elif fam == "octa":
        verts = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], dtype=np.float64) * scale * 0.75
        verts += rng.normal(0, scale * 0.04, size=verts.shape)
        edges = [(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),(2,4),(4,3),(3,5),(5,2)]
        return _make_struts_from_edges(verts, edges, rng)

    elif fam == "icosa":
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        verts = np.array([
            [-1, phi, 0],[1, phi, 0],[-1,-phi,0],[1,-phi,0],
            [0,-1, phi],[0, 1, phi],[0,-1,-phi],[0, 1,-phi],
            [phi,0,-1],[phi,0, 1],[-phi,0,-1],[-phi,0, 1]
        ], dtype=np.float64)
        verts = verts / np.linalg.norm(verts[0]) * scale * 0.9
        verts += rng.normal(0, scale * 0.03, size=verts.shape)
        # All 30 nearest-neighbor edges
        D = np.linalg.norm(verts[:, None] - verts[None, :], axis=-1)
        thr = np.sort(D[D > 1e-3])[0] * 1.18
        edges = [(i, j) for i in range(12) for j in range(i+1, 12) if D[i, j] < thr]
        return _make_struts_from_edges(verts, edges, rng, radius_nm=2.2)

    elif fam == "prism":
        n_g = int(rng.integers(3, 7))
        h = scale * rng.uniform(0.6, 1.3)
        r = scale * 0.6
        th = np.linspace(0, 2*np.pi, n_g, endpoint=False)
        v_bot = np.column_stack([r*np.cos(th), r*np.sin(th), np.full(n_g, -h/2)])
        v_top = np.column_stack([r*np.cos(th), r*np.sin(th), np.full(n_g, +h/2)])
        verts = np.vstack([v_bot, v_top]) + rng.normal(0, scale * 0.03, size=(2*n_g, 3))
        edges = [(i, (i+1)%n_g) for i in range(n_g)] + [(n_g+i, n_g+(i+1)%n_g) for i in range(n_g)] + [(i, n_g+i) for i in range(n_g)]
        return _make_struts_from_edges(verts, edges, rng)

    elif fam == "bipyramid":
        n_g = int(rng.integers(4, 7))
        r = scale * 0.7; h = scale * rng.uniform(0.6, 1.1)
        th = np.linspace(0, 2*np.pi, n_g, endpoint=False)
        ring = np.column_stack([r*np.cos(th), r*np.sin(th), np.zeros(n_g)])
        verts = np.vstack([ring, [[0,0,h], [0,0,-h]]])
        edges = [(i, (i+1)%n_g) for i in range(n_g)] + [(i, n_g) for i in range(n_g)] + [(i, n_g+1) for i in range(n_g)]
        return _make_struts_from_edges(verts, edges, rng)

    elif fam == "ring2d":
        n_g = int(rng.integers(3, 9))
        r = scale * 0.7
        th = np.linspace(0, 2*np.pi, n_g, endpoint=False)
        verts = np.column_stack([r*np.cos(th), r*np.sin(th), rng.normal(0, scale*0.02, n_g)])
        edges = [(i, (i+1)%n_g) for i in range(n_g)]
        return _make_struts_from_edges(verts, edges, rng)

    elif fam == "hexagon_tiles":
        # Planar 6-triangle wheel (12 or 18 struts!)
        r = scale * 0.85
        th = np.linspace(0, 2*np.pi, 6, endpoint=False)
        verts = np.vstack([[[0,0,0]], np.column_stack([r*np.cos(th), r*np.sin(th), np.zeros(6)])])
        edges = [(0, i+1) for i in range(6)] + [(i+1, ((i+1)%6)+1) for i in range(6)]
        return _make_struts_from_edges(verts, edges, rng, radius_nm=3.5)

    elif fam == "star3d":
        # Tetrapod / Tripod / 3D branched hub (K = 3..6 struts radiating from center!)
        K = int(rng.integers(3, 7))
        if K == 4:
            dirs = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=np.float64) / math.sqrt(3)
        else:
            dirs = rng.normal(size=(K, 3))
            dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
        verts = np.vstack([[[0,0,0]], dirs * scale * 0.9])
        edges = [(0, i+1) for i in range(K)]
        return _make_struts_from_edges(verts, edges, rng, radius_nm=3.8, n_links_per_vertex=3)

    elif fam == "hinge_chain":
        # 2 to 6 articulated segments in 3D (hinged beams, bends, crosses)
        K = int(rng.integers(2, 7))
        verts = [np.zeros(3)]
        cur_dir = np.array([1.0, 0.0, 0.0])
        for _ in range(K):
            # random bend angle 20..120 deg
            ax = rng.normal(size=3); ax /= (np.linalg.norm(ax) + 1e-8)
            ang = rng.uniform(0.3, 2.0)
            c, s = math.cos(ang), math.sin(ang)
            Kx = np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
            cur_dir = (c*np.eye(3) + s*Kx + (1-c)*np.outer(ax, ax)) @ cur_dir
            cur_dir /= (np.linalg.norm(cur_dir) + 1e-8)
            verts.append(verts[-1] + cur_dir * (scale * rng.uniform(0.5, 1.0)))
        verts = np.asarray(verts)
        edges = [(i, i+1) for i in range(K)]
        return _make_struts_from_edges(verts, edges, rng, radius_nm=3.2, n_links_per_vertex=3)

    else:  # layered / stacked 2..4 parallel or crossed blocks (goniometer, stacked cross, double layer)
        K = int(rng.integers(2, 5))
        coms = []
        pca_stds = []
        R_list = []
        for i in range(K):
            com = np.array([rng.normal(0, 3.0), rng.normal(0, 3.0), i * rng.uniform(5.5, 11.0)])
            ang = rng.uniform(0, np.pi)
            R = np.array([[math.cos(ang), -math.sin(ang), 0],[math.sin(ang), math.cos(ang), 0],[0,0,1]])
            coms.append(com); R_list.append(R)
            pca_stds.append([scale * 0.45, rng.uniform(3.0, 7.0), rng.uniform(1.8, 3.5)])
        coms = np.asarray(coms)
        links = []
        for i in range(K - 1):
            for _ in range(int(rng.integers(4, 10))):
                loc1 = np.array([rng.uniform(-scale*0.35, scale*0.35), rng.uniform(-3, 3), pca_stds[i][2]])
                w1 = coms[i] + R_list[i] @ loc1
                w2 = w1 + np.array([rng.normal(0, 1.5), rng.normal(0, 1.5), coms[i+1][2] - coms[i][2] - pca_stds[i][2] - pca_stds[i+1][2]])
                loc2 = R_list[i+1].T @ (w2 - coms[i+1])
                d_t = float(np.linalg.norm(w1 - w2))
                links.append({"b1": i, "b2": i+1, "a1_local": loc1.tolist(), "a2_local": loc2.tolist(), "L_max_nm": max(0.8, d_t * rng.uniform(1.05, 1.5) + 0.5)})
        D_true = np.linalg.norm(coms[:, None, :] - coms[None, :, :], axis=-1)
        bodies = [{"body_idx": i, "n_beads": int(rng.integers(1500, 12000)), "pca_std_nm": pca_stds[i]} for i in range(K)]
        return {"bodies": bodies, "links": links, "D_true": D_true}


# ---------------------------------------------------------------------------
# 2. SE(3)-Invariant Body-Anchor Graph Featurizer & Distogram Transformer
# ---------------------------------------------------------------------------
def build_graph_tensors(rec: dict, device: torch.device):
    """Build purely SE(3)-invariant node features [K, 8] and all-pairs edge features [K, K, 12]
    plus shortest-path baseline matrix D_sp [K, K]."""
    bodies = rec["bodies"]
    links = rec["links"]
    K = len(bodies)

    # Node features [K, 8]: log(n_beads), pca_std[0..2]/20, aspect ratios, degree, mean_anchor_r/20
    deg = np.zeros(K, dtype=np.float32)
    anc_r = [[] for _ in range(K)]
    pair_stats = {}  # (i, j) -> list of (r1, r2, L_max, direct_est)
    for lk in links:
        b1, b2 = lk["b1"], lk["b2"]
        if b1 == b2: continue
        r1 = float(np.linalg.norm(lk["a1_local"]))
        r2 = float(np.linalg.norm(lk["a2_local"]))
        Lm = float(lk["L_max_nm"])
        gap = min(0.55 * Lm, 1.0 + 0.35 * Lm)
        est = max(2.6, r1 + r2 + gap) * 0.88
        deg[b1] += 1; deg[b2] += 1
        anc_r[b1].append(r1); anc_r[b2].append(r2)
        pair_stats.setdefault((b1, b2), []).append((r1, r2, Lm, est))
        pair_stats.setdefault((b2, b1), []).append((r2, r1, Lm, est))

    node_x = np.zeros((K, 8), dtype=np.float32)
    for i, b in enumerate(bodies):
        s = np.sort(np.asarray(b["pca_std_nm"], dtype=np.float32))[::-1]
        node_x[i, 0] = math.log1p(b["n_beads"]) / 10.0
        node_x[i, 1:4] = s / 20.0
        node_x[i, 4] = s[0] / (s[1] + 0.5)
        node_x[i, 5] = math.log1p(deg[i]) / 4.0
        node_x[i, 6] = (float(np.mean(anc_r[i])) if anc_r[i] else 0.0) / 20.0
        node_x[i, 7] = math.log1p(K) / 4.0

    # Shortest-path distance matrix D_sp and hop matrix H_sp
    INF = 1e6
    D_sp = np.full((K, K), INF, dtype=np.float32)
    H_sp = np.full((K, K), 99.0, dtype=np.float32)
    np.fill_diagonal(D_sp, 0.0)
    np.fill_diagonal(H_sp, 0.0)
    for (i, j), vals in pair_stats.items():
        D_sp[i, j] = float(np.median([v[3] for v in vals]))
        H_sp[i, j] = 1.0
    for k in range(K):
        D_sp = np.minimum(D_sp, D_sp[:, k:k+1] + D_sp[k:k+1, :])
        H_sp = np.minimum(H_sp, H_sp[:, k:k+1] + H_sp[k:k+1, :])
    fmax = float(D_sp[D_sp < INF * 0.5].max()) if np.any(D_sp < INF * 0.5) else 20.0
    D_sp[D_sp >= INF * 0.5] = fmax * 1.35
    H_sp[H_sp > 20.0] = 20.0

    # Pairwise features [K, K, 12]
    pair_x = np.zeros((K, K, 12), dtype=np.float32)
    # Triangle/common-neighbor count (huge geometric cue for polyhedra vs rings vs trees!)
    adj_bin = (H_sp == 1.0).astype(np.float32)
    common_nbr = adj_bin @ adj_bin
    for i in range(K):
        for j in range(K):
            if i == j: continue
            vals = pair_stats.get((i, j), [])
            linked = 1.0 if vals else 0.0
            n_lk = len(vals)
            pair_x[i, j, 0] = linked
            pair_x[i, j, 1] = math.log1p(n_lk) / 4.0
            pair_x[i, j, 2] = D_sp[i, j] / 50.0
            pair_x[i, j, 3] = math.log1p(D_sp[i, j]) / 5.0
            pair_x[i, j, 4] = 1.0 / (H_sp[i, j] + 0.5)
            pair_x[i, j, 5] = min(H_sp[i, j], 6.0) / 6.0
            pair_x[i, j, 6] = math.log1p(common_nbr[i, j]) / 3.0
            if vals:
                pair_x[i, j, 7] = float(np.min([v[2] for v in vals])) / 20.0
                pair_x[i, j, 8] = float(np.median([v[2] for v in vals])) / 20.0
                pair_x[i, j, 9] = float(np.mean([v[0] for v in vals])) / 20.0
                pair_x[i, j, 10] = float(np.mean([v[1] for v in vals])) / 20.0
                # Anchor spread on body i for multi-link junctions (distinguishes hinge vs rigid seam!)
                pair_x[i, j, 11] = float(np.std([v[0] for v in vals])) / 10.0

    return (
        torch.tensor(node_x, dtype=torch.float32, device=device),
        torch.tensor(pair_x, dtype=torch.float32, device=device),
        torch.tensor(D_sp, dtype=torch.float32, device=device),
    )


class PairwiseDistogramBlock(nn.Module):
    """AlphaFold Evoformer-inspired node + triangle-multiplicative pair update block."""
    def __init__(self, d_node: int = 64, d_pair: int = 48):
        super().__init__()
        self.node_norm = nn.LayerNorm(d_node)
        self.pair_norm = nn.LayerNorm(d_pair)
        # Pair-biased attention over bodies
        self.q_proj = nn.Linear(d_node, d_node)
        self.k_proj = nn.Linear(d_node, d_node)
        self.v_proj = nn.Linear(d_node, d_node)
        self.b_proj = nn.Linear(d_pair, 4)
        self.o_proj = nn.Linear(d_node, d_node)
        self.node_ff = nn.Sequential(nn.LayerNorm(d_node), nn.Linear(d_node, d_node * 2), nn.SiLU(), nn.Linear(d_node * 2, d_node))
        # Triangle multiplicative update on pair matrix [K, K, d_pair]
        self.tri_a = nn.Linear(d_pair, d_pair)
        self.tri_b = nn.Linear(d_pair, d_pair)
        self.tri_g = nn.Linear(d_pair, d_pair)
        self.node_to_pair = nn.Linear(d_node * 2, d_pair)
        self.pair_ff = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair * 2), nn.SiLU(), nn.Linear(d_pair * 2, d_pair))

    def forward(self, h: torch.Tensor, z: torch.Tensor):
        K, D = h.shape
        hn = self.node_norm(h)
        zn = self.pair_norm(z)
        # 4-head pair-biased self-attention
        nh = 4; hd = D // nh
        q = self.q_proj(hn).view(K, nh, hd).transpose(0, 1)  # [nh, K, hd]
        k = self.k_proj(hn).view(K, nh, hd).transpose(0, 1)
        v = self.v_proj(hn).view(K, nh, hd).transpose(0, 1)
        bias = self.b_proj(zn).permute(2, 0, 1)  # [nh, K, K]
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(hd) + bias, dim=-1)
        out = (attn @ v).transpose(0, 1).contiguous().view(K, D)
        h = h + self.o_proj(out)
        h = h + self.node_ff(h)

        # Node outer-concat + lightweight triangle multiplicative update
        hi = h[:, None, :].expand(K, K, D)
        hj = h[None, :, :].expand(K, K, D)
        z = z + self.node_to_pair(torch.cat([hi, hj], dim=-1))
        zn2 = self.pair_norm(z)
        a = F.silu(self.tri_a(zn2))
        b = F.silu(self.tri_b(zn2))
        # Outgoing triangle contraction: sum_k a_ik * b_jk / sqrt(K)
        tri = torch.einsum("ikc,jkc->ijc", a, b) / math.sqrt(max(K, 1))
        z = z + torch.sigmoid(self.tri_g(zn2)) * tri
        z = z + self.pair_ff(z)
        z = 0.5 * (z + z.transpose(0, 1))  # enforce symmetry
        return h, z


class RBPoserV2(nn.Module):
    """Predicts multiplicative contraction factor s_ij in (0.15, 1.5) applied to D_sp -> D_hat_ij."""
    def __init__(self, d_node: int = 64, d_pair: int = 48, n_layers: int = 4):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(8, d_node), nn.SiLU(), nn.Linear(d_node, d_node))
        self.pair_in = nn.Sequential(nn.Linear(12, d_pair), nn.SiLU(), nn.Linear(d_pair, d_pair))
        self.blocks = nn.ModuleList([PairwiseDistogramBlock(d_node, d_pair) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.SiLU(), nn.Linear(d_pair, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, node_x: torch.Tensor, pair_x: torch.Tensor, D_sp: torch.Tensor) -> torch.Tensor:
        h = self.node_in(node_x)
        z = self.pair_in(pair_x)
        for blk in self.blocks:
            h, z = blk(h, z)
        delta = self.head(z).squeeze(-1)  # [K, K]
        delta = 0.5 * (delta + delta.transpose(0, 1))
        # Predict positive ratio in [0.15, 1.60] centered at 1.0 (init = exact D_sp!)
        scale = torch.exp(torch.clamp(delta, -1.8, 0.5))
        D_hat = D_sp * scale
        eye = torch.eye(D_sp.shape[0], device=D_sp.device, dtype=torch.bool)
        D_hat = D_hat.masked_fill(eye, 0.0)
        return D_hat


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Generating 1,600 synthetic reverse-folded 3D assemblies & training RBPoserV2 on {device} ===", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261212)
    N_TRAIN, N_VAL = 1400, 200
    dataset = []
    for i in range(N_TRAIN + N_VAL):
        rec = generate_one_synthetic(rng)
        nx, px, dsp = build_graph_tensors(rec, device=torch.device("cpu"))
        dt = torch.tensor(rec["D_true"], dtype=torch.float32)
        dataset.append((nx, px, dsp, dt))
    print(f"Generated {len(dataset)} reverse-folded assemblies in {time.perf_counter()-t0:.1f}s", flush=True)

    train_set = dataset[:N_TRAIN]
    val_set = dataset[N_TRAIN:]
    model = RBPoserV2(d_node=64, d_pair=48, n_layers=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"RBPoserV2 parameters: {n_params:,}", flush=True)

    # Measure baseline D_sp relative distance error on val_set
    def eval_loader(sub):
        model.eval()
        sp_errs, nn_errs = [], []
        with torch.no_grad():
            for nx, px, dsp, dt in sub:
                nx, px, dsp, dt = nx.to(device), px.to(device), dsp.to(device), dt.to(device)
                dhat = model(nx, px, dsp)
                mask = dt > 0.1
                sp_errs.append(float((torch.abs(dsp[mask] - dt[mask]) / (dt[mask] + 1.0)).mean().item()))
                nn_errs.append(float((torch.abs(dhat[mask] - dt[mask]) / (dt[mask] + 1.0)).mean().item()))
        return float(np.mean(sp_errs)), float(np.mean(nn_errs))

    sp_v, nn_v = eval_loader(val_set)
    print(f"Epoch  0 (init): Val rel dist err — Classical D_sp = {sp_v*100:.2f}%, RBPoserV2 = {nn_v*100:.2f}%", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    best_val = 1e9
    t_tr = time.perf_counter()
    for ep in range(1, 26):
        model.train()
        order = rng.permutation(N_TRAIN)
        opt.zero_grad()
        acc = 0
        tr_loss = 0.0
        for idx in order:
            nx, px, dsp, dt = train_set[idx]
            nx, px, dsp, dt = nx.to(device), px.to(device), dsp.to(device), dt.to(device)
            dhat = model(nx, px, dsp)
            mask = dt > 0.1
            # Relative Huber + direct L1 loss on all-pairs 3D Euclidean distances
            rel_err = (dhat[mask] - dt[mask]) / (dt[mask] + 2.0)
            loss = F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=0.05) + 0.02 * F.l1_loss(dhat[mask], dt[mask])
            (loss / 16.0).backward()
            tr_loss += float(loss.item())
            acc += 1
            if acc == 16:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(); acc = 0
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        sched.step()
        if ep in (1, 3, 5, 10, 15, 20, 25):
            sp_v, nn_v = eval_loader(val_set)
            print(f"Epoch {ep:2d}: train_loss={tr_loss/N_TRAIN:.4f} | Val rel err: D_sp={sp_v*100:.2f}% -> RBPoserV2={nn_v*100:.2f}% ({time.perf_counter()-t_tr:.1f}s)", flush=True)
            if nn_v < best_val:
                best_val = nn_v
                torch.save({"model": model.state_dict(), "val_rel_err": nn_v, "n_params": n_params}, OUT / "rb_poser_v2.pt")
    print(f"DONE training RBPoserV2 in {time.perf_counter()-t_tr:.1f}s! Best val rel dist err = {best_val*100:.2f}% (vs D_sp {sp_v*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
