#!/usr/bin/env python3
"""Fast GPU/CPU SE(3)^K Rigid-Body Domain Posing Solver:
  1. Classical 3D MDS spectral initialization on the body-anchor-linker graph (breaks 2D planar symmetry!)
     + Kabsch initial body orientation alignment toward linked neighbor centroids
  2. Batched multi-start staged SE(3) optimization (Zhou 6D rotations + translations):
     - Stage A: soft anchor-linker pull + gentle envelope repulsion (escapes 2D/tangled local minima)
     - Stage B: ramped hard envelope repulsion (radius 1.25 nm, D_min = 2.50 nm) + tight linker slack
     - Stage C: fine polish with strong clash penalty
  3. Exact harmonic ssDNA linker interpolation for free particles (body == -1)
  4. Writes unwrapped GSD ready directly for uc3b_fire (C99 CPU FIRE) or Route D GNN!
"""
import argparse, concurrent.futures, copy, csv, json, math, re, subprocess, sys, time
from pathlib import Path

import gsd.hoomd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

BENCH = Path(".")
DATA50 = Path(".")
FIRE_BIN = BENCH / "uc3b_fire"


def rot6d_to_mat(r6: torch.Tensor) -> torch.Tensor:
    """Zhou et al. (CVPR 2019) continuous 6D -> SO(3) matrix. Shape [..., 6] -> [..., 3, 3]."""
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = a1 / (torch.norm(a1, dim=-1, keepdim=True) + 1e-8)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = a2 - dot * b1
    b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def classical_mds_init(bodies: list, links: list, n_starts: int = 6, seed: int = 42):
    """Build shortest-path body-to-body distance matrix from anchor radii + linker lengths,
    compute 3D Classical MDS coordinates, align each body's anchors via Kabsch SVD,
    and return `n_starts` diverse 3D initial poses (R_init [B, K, 3, 3], t_init [B, K, 3])."""
    K = len(bodies)
    rng = np.random.default_rng(seed)
    if K <= 1:
        R0 = np.broadcast_to(np.eye(3), (n_starts, K, 3, 3)).copy()
        t0 = np.zeros((n_starts, K, 3), dtype=np.float64)
        return R0, t0

    # Estimate pairwise edge distance between connected body COMs:
    # d_ij = median(||a1_local|| + ||a2_local|| + 0.45 * L_max) across links connecting (i, j)
    pair_d = {}
    for lk in links:
        b1, b2 = lk["b1"], lk["b2"]
        r1 = float(np.linalg.norm(lk["a1_local"]))
        r2 = float(np.linalg.norm(lk["a2_local"]))
        # Typical link spans anchor1 -> anchor2 with distance ~ min(0.55*L_max, 1.5 + 0.3*L_max)
        gap = min(0.55 * lk["L_max_nm"], 1.0 + 0.35 * lk["L_max_nm"])
        est = max(2.6, r1 + r2 + gap) * 0.88  # slight angular cosine factor for non-collinear anchors
        key = (min(b1, b2), max(b1, b2))
        pair_d.setdefault(key, []).append(est)

    INF = 1e6
    D = np.full((K, K), INF, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    for (i, j), vals in pair_d.items():
        d_ij = float(np.median(vals))
        D[i, j] = D[j, i] = d_ij

    # Floyd-Warshall all-pairs shortest path
    for k in range(K):
        D = np.minimum(D, D[:, k:k+1] + D[k:k+1, :])

    # Handle any disconnected components gracefully
    finite_max = float(D[D < INF * 0.5].max()) if np.any(D < INF * 0.5) else 20.0
    D[D >= INF * 0.5] = finite_max * 1.35

    # Classical MDS: B = -0.5 * J * D^2 * J
    D2 = D * D
    J = np.eye(K) - np.ones((K, K)) / K
    B = -0.5 * (J @ D2 @ J)
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1]
    d_avail = min(3, K)
    w3 = np.zeros(3, dtype=np.float64)
    w3[:d_avail] = np.maximum(w[idx[:d_avail]], 0.0)
    X_mds = np.zeros((K, 3), dtype=np.float64)
    X_mds[:, :d_avail] = v[:, idx[:d_avail]] * np.sqrt(w3[:d_avail])[None, :]
    # If effectively 2D (3rd eigenvalue near 0), add gentle dome/spherical lift so 3D polyhedra don't flatten!
    if K >= 3 and (w3[2] < 0.05 * max(w3[0], 1.0)):
        r_xy = np.linalg.norm(X_mds[:, :2], axis=1)
        r_max = max(float(r_xy.max()), 1.0)
        X_mds[:, 2] = 0.35 * r_max * (1.0 - (r_xy / (r_max * 1.15)) ** 2)

    # Also build raw S0 COMs (centered) as one start for designs that ALREADY start folded/co-localized (e.g. Goniometer!)
    X_s0 = np.array([b["com_s0"] for b in bodies], dtype=np.float64)
    X_s0 = X_s0 - X_s0.mean(axis=0, keepdims=True)
    # Rescale S0 only if wildly spread (> 3x MDS span)
    mds_span = max(float(np.linalg.norm(X_mds, axis=1).mean()), 5.0)
    s0_span = max(float(np.linalg.norm(X_s0, axis=1).mean()), 1.0)

    def orient_bodies_to_neighbors(X_pos: np.ndarray, perturb_rot: float = 0.0) -> np.ndarray:
        """Align each body's local anchors toward its linked partner COMs via proper Kabsch SVD."""
        Rs = np.zeros((K, 3, 3), dtype=np.float64)
        # Collect per-body (local_anchor, target_dir_to_partner_com)
        per_b_loc = [[] for _ in range(K)]
        per_b_tgt = [[] for _ in range(K)]
        for lk in links:
            b1, b2 = lk["b1"], lk["b2"]
            v12 = X_pos[b2] - X_pos[b1]
            n12 = np.linalg.norm(v12)
            if n12 > 1e-4:
                u12 = v12 / n12
                a1 = np.asarray(lk["a1_local"], dtype=np.float64)
                a2 = np.asarray(lk["a2_local"], dtype=np.float64)
                per_b_loc[b1].append(a1)
                per_b_tgt[b1].append(u12 * max(float(np.linalg.norm(a1)), 1.0))
                per_b_loc[b2].append(a2)
                per_b_tgt[b2].append(-u12 * max(float(np.linalg.norm(a2)), 1.0))
        for b in range(K):
            if len(per_b_loc[b]) >= 2:
                A = np.asarray(per_b_loc[b])
                T = np.asarray(per_b_tgt[b])
                H = A.T @ T
                U, _, Vt = np.linalg.svd(H)
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1] *= -1
                    R = Vt.T @ U.T
                Rs[b] = R
            else:
                Rs[b] = np.eye(3)
            if perturb_rot > 0.0:
                ax = rng.normal(size=3)
                ax /= (np.linalg.norm(ax) + 1e-8)
                ang = rng.uniform(-perturb_rot, perturb_rot)
                c, s = math.cos(ang), math.sin(ang)
                Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                dR = c * np.eye(3) + s * Kx + (1 - c) * np.outer(ax, ax)
                Rs[b] = dR @ Rs[b]
        return Rs

    R_starts = []
    t_starts = []
    # Start 0: Raw S0 pose (exact identity rotations + S0 COMs!) — protects already co-localized multi-body designs!
    R_starts.append(np.broadcast_to(np.eye(3), (K, 3, 3)).copy())
    t_starts.append(X_s0.copy())
    # Start 1: Pure 3D MDS + Kabsch orientation
    R_starts.append(orient_bodies_to_neighbors(X_mds, perturb_rot=0.0))
    t_starts.append(X_mds.copy())
    # Start 2: Mirrored z-lift MDS (breaks chiral ambiguity!)
    X_mds_flip = X_mds.copy()
    X_mds_flip[:, 2] *= -1.0
    R_starts.append(orient_bodies_to_neighbors(X_mds_flip, perturb_rot=0.15))
    t_starts.append(X_mds_flip)
    # Start 3: Planar 2D MDS (ideal for flat multi-domain tiles like Rothemund Hexagon!)
    X_mds_2d = X_mds.copy()
    X_mds_2d[:, 2] = 0.0
    R_starts.append(orient_bodies_to_neighbors(X_mds_2d, perturb_rot=0.0))
    t_starts.append(X_mds_2d)
    # Starts 4..n_starts-1: 3D MDS + spherical/Gaussian 3D noise (escapes flat traps on polyhedra/tetrapod!)
    for s_i in range(4, n_starts):
        scale = 0.25 if s_i == 3 else (0.55 if s_i == 4 else 1.0)
        if s_i == n_starts - 1:
            # Pure random 3D ball start (tests complete topological escape like UC3B sphere compaction!)
            Xs = rng.normal(size=(K, 3))
            Xs = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-8) * (mds_span * 1.15)
        else:
            Xs = X_mds + rng.normal(scale=scale * mds_span * 0.4, size=(K, 3))
        R_starts.append(orient_bodies_to_neighbors(Xs, perturb_rot=0.35 * scale))
        t_starts.append(Xs)

    return np.stack(R_starts, axis=0), np.stack(t_starts, axis=0)


def solve_rb_poses_gpu(
    rec: dict,
    R_init: np.ndarray,
    t_init: np.ndarray,
    device: torch.device,
    max_env_total: int = 1200,
    steps_a: int = 250,
    steps_b: int = 350,
    steps_c: int = 200,
) -> dict:
    """Batched multi-start differentiable SE(3)^K rigid-body solver on GPU."""
    t0 = time.perf_counter()
    bodies = rec["bodies"]
    links = rec["links"]
    K = len(bodies)
    B = R_init.shape[0]
    if K <= 1 or len(links) == 0:
        return {
            "R": np.eye(3)[None, ...].repeat(K, axis=0),
            "t": np.array([b["com_s0"] for b in bodies], dtype=np.float64) if K else np.zeros((0, 3)),
            "best_start": 0, "clash_pairs": 0, "max_link_excess_nm": 0.0, "solve_sec": 0.0,
        }

    # Subsample coarse envelope spheres cleanly to keep all-pairs O(M^2) < 1 ms/step
    env_pts_list = []
    env_bid_list = []
    total_raw = sum(len(b["env_local"]) for b in bodies)
    stride = max(1, int(math.ceil(total_raw / max_env_total)))
    for bi, b in enumerate(bodies):
        pts = b["env_local"][::stride]
        if not pts:
            pts = [[0.0, 0.0, 0.0]]
        for pt in pts:
            env_pts_list.append(pt)
            env_bid_list.append(bi)
    M = len(env_pts_list)
    env_local = torch.tensor(env_pts_list, dtype=torch.float32, device=device)  # [M, 3]
    env_bid = torch.tensor(env_bid_list, dtype=torch.long, device=device)       # [M]
    # Inter-body pair mask (only pairs on DIFFERENT rigid bodies!)
    diff_body_mask = (env_bid[:, None] < env_bid[None, :])  # upper triangle, different bodies
    pair_i, pair_j = torch.where(diff_body_mask)

    # Linker tensors
    b1_t = torch.tensor([l["b1"] for l in links], dtype=torch.long, device=device)
    b2_t = torch.tensor([l["b2"] for l in links], dtype=torch.long, device=device)
    a1_t = torch.tensor([l["a1_local"] for l in links], dtype=torch.float32, device=device)  # [E, 3]
    a2_t = torch.tensor([l["a2_local"] for l in links], dtype=torch.float32, device=device)  # [E, 3]
    Lmax_t = torch.tensor([l["L_max_nm"] for l in links], dtype=torch.float32, device=device)
    # Physical slack: allow linker up to ~0.72 * L_max (never over-stretching beyond contour length!)
    Lslack_t = torch.clamp(0.70 * Lmax_t, min=0.65, max=8.0)
    # Stronger weight on tight short junctions (hops <= 6), gentler on long flexible loops
    w_edge = torch.where(Lmax_t <= 3.0, torch.ones_like(Lmax_t) * 2.5, torch.ones_like(Lmax_t) * 1.0)

    # Initialize optimizable parameters [B, K, 6] and [B, K, 3]
    R_init_t = torch.tensor(R_init, dtype=torch.float32, device=device)
    r6_init = torch.cat([R_init_t[..., :, 0], R_init_t[..., :, 1]], dim=-1).clone().detach().requires_grad_(True)
    t_param = torch.tensor(t_init, dtype=torch.float32, device=device).clone().detach().requires_grad_(True)

    D_min = 2.45  # nm (B-DNA duplex diameter ~2.5 nm; envelope sphere radius 1.225 nm)
    D_soft = 2.80

    def run_stage(n_steps, lr, w_link, w_pull, w_rep, rep_cutoff, use_soft=False):
        opt = torch.optim.Adam([
            {"params": [t_param], "lr": lr},
            {"params": [r6_init], "lr": lr * 0.04},
        ])
        for st in range(n_steps):
            opt.zero_grad()
            R = rot6d_to_mat(r6_init)  # [B, K, 3, 3]
            # Anchor positions [B, E, 3]
            p1 = torch.einsum("beij,ej->bei", R[:, b1_t], a1_t) + t_param[:, b1_t]
            p2 = torch.einsum("beij,ej->bei", R[:, b2_t], a2_t) + t_param[:, b2_t]
            d_e = torch.sqrt(((p1 - p2) ** 2).sum(dim=-1) + 1e-8)  # [B, E]
            excess = torch.relu(d_e - Lslack_t[None, :])
            # Quadratic penalty on excess + gentle linear/Huber pull for very long S0 links
            loss_link = (w_edge[None, :] * (excess ** 2 + w_pull * d_e)).mean(dim=-1)  # [B]

            # Inter-body envelope sphere repulsion
            if len(pair_i) > 0 and w_rep > 0.0:
                ep = torch.einsum("bmij,mj->bmi", R[:, env_bid], env_local) + t_param[:, env_bid]  # [B, M, 3]
                dv = ep[:, pair_i] - ep[:, pair_j]
                d2 = (dv * dv).sum(dim=-1)
                # Only compute sqrt on pairs within rep_cutoff
                d_p = torch.sqrt(d2 + 1e-6)
                ov = torch.relu(rep_cutoff - d_p)
                if use_soft:
                    loss_rep = (ov ** 2).sum(dim=-1) / max(K, 1)
                else:
                    # Steep cubic + quadratic barrier to drive clashes to zero
                    loss_rep = (ov ** 2 + 2.0 * (ov ** 3)).sum(dim=-1) / max(K, 1)
            else:
                loss_rep = torch.zeros(B, device=device)

            loss = (w_link * loss_link + w_rep * loss_rep).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([t_param, r6_init], 25.0)
            opt.step()

    # Stage A: Soft-core pull + gentle inflation (allows crossing out of flat 2D sheet!)
    run_stage(steps_a, lr=0.45, w_link=1.0, w_pull=0.05, w_rep=0.35, rep_cutoff=D_soft, use_soft=True)
    # Stage B: Ramp hard repulsion + tight linker constraints
    run_stage(steps_b, lr=0.18, w_link=2.5, w_pull=0.01, w_rep=3.0, rep_cutoff=D_min, use_soft=False)
    # Stage C: Fine polish (zero-clash focus)
    run_stage(steps_c, lr=0.05, w_link=4.0, w_pull=0.002, w_rep=8.0, rep_cutoff=D_min, use_soft=False)

    # Evaluate every start on true physical metrics and select the best start!
    with torch.no_grad():
        R_fin = rot6d_to_mat(r6_init)
        p1 = torch.einsum("beij,ej->bei", R_fin[:, b1_t], a1_t) + t_param[:, b1_t]
        p2 = torch.einsum("beij,ej->bei", R_fin[:, b2_t], a2_t) + t_param[:, b2_t]
        d_e = torch.sqrt(((p1 - p2) ** 2).sum(dim=-1) + 1e-8)
        exc_hard = torch.relu(d_e - Lmax_t[None, :])
        exc_slack = torch.relu(d_e - Lslack_t[None, :])
        mean_exc_sq = (w_edge[None, :] * exc_slack ** 2).mean(dim=-1)
        max_exc = exc_hard.max(dim=-1).values

        if len(pair_i) > 0:
            ep = torch.einsum("bmij,mj->bmi", R_fin[:, env_bid], env_local) + t_param[:, env_bid]
            d_p = torch.sqrt(((ep[:, pair_i] - ep[:, pair_j]) ** 2).sum(dim=-1) + 1e-6)
            ov = torch.relu(D_min - d_p)
            clash_pen = (ov ** 2).sum(dim=-1) / max(K, 1)
            n_clash = (d_p < 2.0).sum(dim=-1)  # severe overlap < 2.0 nm
        else:
            clash_pen = torch.zeros(B, device=device)
            n_clash = torch.zeros(B, dtype=torch.long, device=device)

        score = 4.0 * mean_exc_sq + 8.0 * clash_pen + 0.5 * (max_exc ** 2)
        best_i = int(torch.argmin(score).item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {
        "R": R_fin[best_i].cpu().numpy().astype(np.float64),
        "t": t_param[best_i].detach().cpu().numpy().astype(np.float64),
        "best_start": best_i,
        "clash_pairs": int(n_clash[best_i].item()),
        "max_link_excess_nm": round(float(max_exc[best_i].item()), 3),
        "mean_link_excess_nm": round(float(exc_hard[best_i].mean().item()), 3),
        "solve_sec": round(time.perf_counter() - t0, 3),
    }


def materialize_posed_gsd(s0_gsd: Path, body_id: np.ndarray, rec: dict, R: np.ndarray, t: np.ndarray, out_gsd: Path):
    """Apply (R_i, t_i) rigidly to every dsDNA body bead, then harmonically interpolate all free ssDNA beads!"""
    with gsd.hoomd.open(str(s0_gsd), "r") as tr:
        frame0 = tr[0]
    N = int(frame0.particles.N)
    pos0 = np.asarray(frame0.particles.position, dtype=np.float64)
    pos_new = pos0.copy()

    # 1. Rigidly transform all body particles
    for b in rec["bodies"]:
        bi = b["body_idx"]
        mask = (body_id == bi)
        com = np.asarray(b["com_s0"], dtype=np.float64)
        pos_new[mask] = (pos0[mask] - com) @ R[bi].T + t[bi]

    # 2. Harmonic interpolation of all free ssDNA particles (body_id == -1) via Dirichlet Laplacian solve!
    free_idx = np.where(body_id == -1)[0]
    if len(free_idx) > 0:
        bg = np.asarray(frame0.bonds.group, dtype=np.int64)
        free_map = np.full(N, -1, dtype=np.int64)
        free_map[free_idx] = np.arange(len(free_idx), dtype=np.int64)
        nf = len(free_idx)
        rows_m, cols_m, vals_m = [], [], []
        rhs = np.zeros((nf, 3), dtype=np.float64)
        deg = np.zeros(nf, dtype=np.float64)
        for u, v in bg:
            u, v = int(u), int(v)
            fu, fv = int(free_map[u]), int(free_map[v])
            if fu >= 0 and fv >= 0:
                rows_m.extend([fu, fv]); cols_m.extend([fv, fu]); vals_m.extend([-1.0, -1.0])
                deg[fu] += 1.0; deg[fv] += 1.0
            elif fu >= 0 and fv < 0:
                deg[fu] += 1.0
                rhs[fu] += pos_new[v]
            elif fv >= 0 and fu < 0:
                deg[fv] += 1.0
                rhs[fv] += pos_new[u]
        # Small Tikhonov tether (1e-4) in case any free bead is disconnected
        eps = 1e-4
        diag = deg + eps
        rhs += eps * pos0[free_idx]
        A = sp.csr_matrix((vals_m, (rows_m, cols_m)), shape=(nf, nf)) + sp.diags(diag, format="csr")
        for ax in range(3):
            sol = spla.spsolve(A, rhs[:, ax])
            pos_new[free_idx, ax] = sol

    # Center and write unwrapped GSD with generous box for uc3b_fire
    pos_new = pos_new - pos_new.mean(axis=0, keepdims=True)
    frame = copy.deepcopy(frame0)
    span = np.ptp(pos_new, axis=0)
    cur_box = np.asarray(frame.configuration.box, dtype=np.float64).copy()
    need = np.maximum(span * 3.0 + 60.0, 160.0)
    cur_box[0] = max(cur_box[0], float(need[0]))
    cur_box[1] = max(cur_box[1], float(need[1]))
    cur_box[2] = max(cur_box[2], float(need[2]))
    frame.configuration.box = cur_box.astype(np.float32)
    frame.particles.position = pos_new.astype(np.float32)
    frame.particles.image = np.zeros((N, 3), dtype=np.int32)
    out_gsd.parent.mkdir(parents=True, exist_ok=True)
    with gsd.hoomd.open(str(out_gsd), mode="w") as tr:
        tr.append(frame)


def extract_helix_runs(gsd_path: Path):
    with gsd.hoomd.open(str(gsd_path), "r") as tr:
        f = tr[-1]
    pos = np.asarray(f.particles.position, dtype=np.float64)
    pos = pos - pos.mean(axis=0, keepdims=True)
    btypes = [str(t) for t in f.bonds.types]
    groups = np.asarray(f.bonds.group, dtype=np.int64)
    tids = np.asarray(f.bonds.typeid, dtype=np.int64)
    adj = {}
    for g, tid in zip(groups, tids):
        nm = btypes[int(tid)]
        if nm.startswith("b-b-near") or nm.startswith("b-b-far"):
            u, v = int(g[0]), int(g[1])
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
    visited = set()
    runs = []
    nodes = sorted(adj.keys())
    endpoints = [u for u in nodes if len(adj[u]) == 1]
    for start in endpoints + nodes:
        if start in visited:
            continue
        chain = [start]
        visited.add(start)
        cur = start
        while True:
            nxt = [v for v in sorted(adj[cur]) if v not in visited]
            if not nxt:
                break
            cur = nxt[0]
            visited.add(cur)
            chain.append(cur)
        if len(chain) >= 2:
            pts = pos[chain]
            if len(pts) > 4:
                idx = np.unique(np.concatenate([np.arange(0, len(pts), 2), [len(pts) - 1]]))
                pts = pts[idx]
            runs.append(np.round(pts, 3).tolist())
    return runs


def run_fire_worker(args_tuple):
    stem, lattice, in_gsd, out_gsd = args_tuple
    t0 = time.perf_counter()
    r = subprocess.run([str(FIRE_BIN), str(in_gsd), lattice, "10000", "8", str(out_gsd)],
                       capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0
    info = {"fire_sec": round(wall, 3), "fire_rc": r.returncode}
    if r.returncode == 0 and Path(out_gsd).exists():
        with gsd.hoomd.open(str(out_gsd), "r") as tr:
            f = tr[-1]
        pos = np.asarray(f.particles.position, dtype=np.float64)
        bg = np.asarray(f.bonds.group, dtype=np.int64)
        d = np.linalg.norm(pos[bg[:, 0]] - pos[bg[:, 1]], axis=1)
        info["s3_crushed"] = int((d < 0.15).sum())
        info["s3_stretched"] = int((d > 5.0).sum())
        info["s3_min_bond"] = round(float(d.min()), 4)
        info["s3_max_bond"] = round(float(d.max()), 3)
        info["s3_status"] = "ok" if np.isfinite(d).all() else "nonfinite"
    else:
        info["s3_status"] = "failed"
    return stem, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--n-starts", type=int, default=7)
    ap.add_argument("--fire-workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "posed_gsd").mkdir(parents=True, exist_ok=True)
    (out_dir / "s3_fire").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [r for r in csv.DictReader((BENCH / "manifest.tsv").open(), delimiter="\t") if r["design_class"] == "multi_rb"]
    if args.only:
        want = set(args.only.split(","))
        rows = [r for r in rows if r["figure_index"] in want]
    print(f"=== Classical 3D MDS + SE(3) RB Solver -> 10k C99 FIRE on {len(rows)} multi_rb designs ({device}) ===", flush=True)

    results = {}
    fire_jobs = []
    t_all = time.perf_counter()
    for r in rows:
        stem = Path(r["filename"]).stem
        rec = json.loads((DATA50 / f"{stem}.json").read_text())
        bid = np.load(DATA50 / f"{stem}_body_id.npy")

        R0, t0 = classical_mds_init(rec["bodies"], rec["links"], n_starts=args.n_starts, seed=42)
        sol = solve_rb_poses_gpu(rec, R0, t0, device=device)

        posed_p = out_dir / "posed_gsd" / f"{stem}.gsd"
        s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
        materialize_posed_gsd(BENCH / "s0_gsd" / f"{stem}.gsd", bid, rec, sol["R"], sol["t"], posed_p)

        results[stem] = {
            "figure_index": r["figure_index"], "id": r["id"], "design_name": r["design_name"],
            "lattice": r["lattice"], "stem": stem, "n_bodies": rec["n_bodies"], "n_links": rec["n_links"],
            "best_start": sol["best_start"], "rb_solve_sec": sol["solve_sec"],
            "rb_clash_pairs": sol["clash_pairs"], "rb_max_link_excess_nm": sol["max_link_excess_nm"],
        }
        fire_jobs.append((stem, r["lattice"], str(posed_p), str(s3_p)))
        print(f"  [{r['figure_index']}] {r['design_name']:20s} K={rec['n_bodies']:2d} | start={sol['best_start']} | clashes={sol['clash_pairs']:3d} | max_exc={sol['max_link_excess_nm']:5.2f}nm | {sol['solve_sec']:.2f}s", flush=True)

    print(f"RB posing done for {len(rows)} designs in {time.perf_counter()-t_all:.1f}s. Running 10k C99 FIRE...", flush=True)
    t_f = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.fire_workers) as ex:
        for stem, finfo in ex.map(run_fire_worker, fire_jobs):
            results[stem].update(finfo)
            results[stem]["total_sec"] = round(results[stem]["rb_solve_sec"] + finfo["fire_sec"], 2)
    print(f"C99 FIRE done in {time.perf_counter()-t_f:.1f}s.", flush=True)

    axes = {}
    for r in rows:
        stem = Path(r["filename"]).stem
        s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
        if s3_p.exists() and results[stem].get("s3_status") == "ok":
            axes[r["id"]] = {"figure_index": r["figure_index"], "stem": stem, "runs": extract_helix_runs(s3_p)}

    suf = f"_{args.only.replace(',', '_')}" if args.only else ""
    out_tsv = out_dir / f"classical_rb50_summary{suf}.tsv"
    flds = list(next(iter(results.values())).keys())
    with out_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flds, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(results[Path(r["filename"]).stem])
    (out_dir / f"classical_rb50_axes{suf}.json").write_text(json.dumps(axes))
    print(f"WROTE {out_tsv}", flush=True)


if __name__ == "__main__":
    main()
