#!/usr/bin/env python3
"""Unified Combined UC3B Rigid-Body Domain Poser (Antigravity Global 3D Spectral/Distogram
Symmetry-Breaking + Claude Segmentation, Analytic Ring-Rolling, RBFlowNet, Adaptive Chunking,
and L-BFGS Polish) -> Frozen 10k C99 CPU FIRE.

Tracks:
  - gUC3B (geometric): Classical 3D MDS (D_sp) + Kabsch global starts + Claude GPU solve/ring-roll/chunking
  - nUC3B (neural):    Dual-Neural (Antigravity RBPoserV2 D_hat global starts -> Claude RBFlowNet
                       48-step SE(3) flow -> L-BFGS + clash-guarded polish + ring-roll/chunking)
"""
import argparse, concurrent.futures, copy, csv, json, math, subprocess, sys, time
from pathlib import Path

_FAST_DIR = Path(__file__).resolve().parent
if str(_FAST_DIR) not in sys.path:
    sys.path.insert(0, str(_FAST_DIR))

import gsd.hoomd
import numpy as np
import torch

import topo as c_topo
import rbpose as c_rb
import pipeline as c_pipe
import nnpose as c_nn
import train_rb_poser_v2 as agy_v2
from rb_solver import extract_helix_runs

MANIFEST = Path("")
FIRE_BIN = _FAST_DIR / "c99_fire" / "uc3b_fire"
AGY_CKPT = _FAST_DIR / "weights" / "rb_poser_v2.pt"
CLD_CKPT = _FAST_DIR / "weights" / "rbflownet.pt"


def build_rec_from_problem(P) -> dict:
    """Convert Claude's Problem(T, body) into the SE(3)-invariant body-anchor-linker dict
    used by Antigravity's 3D MDS and RBPoserV2 distogram transformer."""
    K = P.K
    pos = P.T.pos
    body = P.body
    cent = P.cent
    bodies = []
    for b in range(K):
        pts = pos[body == b] - cent[b]
        if len(pts) >= 3:
            sv = np.linalg.svd(pts, compute_uv=False) / math.sqrt(len(pts))
            pstd = [float(sv[0]), float(sv[1]), float(sv[2])]
        else:
            pstd = [1.0, 1.0, 1.0]
        bodies.append({
            "body_idx": b,
            "n_beads": int(P.nb[b]),
            "com_s0": cent[b].tolist(),
            "pca_std_nm": pstd,
        })

    links = []
    # 1. Direct inter-body bonds (crossovers / far bonds)
    bg = P.T.bg
    for idx in P.bond_idx:
        u, v = int(bg[idx, 0]), int(bg[idx, 1])
        b1, b2 = int(body[u]), int(body[v])
        if b1 < 0 or b2 < 0 or b1 == b2:
            continue
        links.append({
            "b1": b1, "b2": b2,
            "a1_local": (pos[u] - cent[b1]).tolist(),
            "a2_local": (pos[v] - cent[b2]).tolist(),
            "L_max_nm": 0.90,
        })
    # 2. ssDNA inter-body chains
    for a1, a2, L_nm, _ in P.links_all:
        b1, b2 = int(body[a1]), int(body[a2])
        if b1 < 0 or b2 < 0 or b1 == b2:
            continue
        links.append({
            "b1": b1, "b2": b2,
            "a1_local": (pos[a1] - cent[b1]).tolist(),
            "a2_local": (pos[a2] - cent[b2]).tolist(),
            "L_max_nm": float(max(0.75, L_nm)),
        })
    return {"bodies": bodies, "links": links}


def compute_D_sp(rec: dict) -> np.ndarray:
    K = len(rec["bodies"])
    INF = 1e6
    D = np.full((K, K), INF, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    pair_d = {}
    for lk in rec["links"]:
        b1, b2 = lk["b1"], lk["b2"]
        if b1 == b2: continue
        r1 = float(np.linalg.norm(lk["a1_local"]))
        r2 = float(np.linalg.norm(lk["a2_local"]))
        gap = min(0.55 * lk["L_max_nm"], 1.0 + 0.35 * lk["L_max_nm"])
        est = max(2.6, r1 + r2 + gap) * 0.88
        key = (min(b1, b2), max(b1, b2))
        pair_d.setdefault(key, []).append(est)
    for (i, j), vals in pair_d.items():
        D[i, j] = D[j, i] = float(np.median(vals))
    for k in range(K):
        D = np.minimum(D, D[:, k:k+1] + D[k:k+1, :])
    fmax = float(D[D < INF * 0.5].max()) if np.any(D < INF * 0.5) else 20.0
    D[D >= INF * 0.5] = fmax * 1.35
    return D


def hybrid_starts(P, S: int = 12, mode: str = "geometric", agy_model=None, seed: int = 42, agy_model2=None):
    """Build S hybrid starts (t [S,K,3], R [S,K,3,3] on GPU float64):
      Start 0:    Raw S0 (identity rotations, S0 centroids)
      Start 1:    Global 3D MDS + Kabsch neighbor alignment
      Start 2:    Mirrored z-lift 3D MDS + Kabsch (breaks chirality)
      Start 3:    Planar 2D MDS + Kabsch (ideal for flat multi-domain tiles: Hexagon, HexagonTC48, HexMesh4HB)
      Start 4-5:  Jittered 3D MDS + Kabsch (25%, 55%)
      Start 6:    3D spherical expansion + Kabsch (UC3B sphere-compaction analog)
      Starts 7+:  Claude S0 centroids + progressive random rotations
    Returns (t, R, agy_nn_ms)."""
    K = P.K
    dev, dt = c_rb.DEV, c_rb.DT
    if K <= 1:
        t_s, R_s = c_pipe.random_starts(P, S, seed=0)
        return t_s, R_s, 0.0

    rec = build_rec_from_problem(P)
    agy_ms = 0.0
    if mode == "neural" and agy_model is not None and len(rec["links"]) > 0:
        t_nn = time.perf_counter()
        nx, px, dsp = agy_v2.build_graph_tensors(rec, device=dev)
        with torch.no_grad():
            D = agy_model(nx, px, dsp).cpu().numpy().astype(np.float64)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        agy_ms = (time.perf_counter() - t_nn) * 1000.0
    else:
        D = compute_D_sp(rec)

    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    J = np.eye(K) - np.ones((K, K)) / K
    B = -0.5 * (J @ (D * D) @ J)
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1]
    d_avail = min(3, K)
    w3 = np.zeros(3, dtype=np.float64)
    w3[:d_avail] = np.maximum(w[idx[:d_avail]], 0.0)
    X_mds = np.zeros((K, 3), dtype=np.float64)
    X_mds[:, :d_avail] = v[:, idx[:d_avail]] * np.sqrt(w3[:d_avail])[None, :]
    # Dome lift if effectively 2D so 3D polyhedra escape flat traps!
    if K >= 3 and (w3[2] < 0.05 * max(w3[0], 1.0)):
        r_xy = np.linalg.norm(X_mds[:, :2], axis=1)
        r_max = max(float(r_xy.max()), 1.0)
        X_mds[:, 2] = 0.35 * r_max * (1.0 - (r_xy / (r_max * 1.15)) ** 2)

    X_s0 = P.cent.copy()
    X_s0_mean = X_s0.mean(axis=0, keepdims=True)
    mds_span = max(float(np.linalg.norm(X_mds, axis=1).mean()), 5.0)
    rng = np.random.default_rng(seed)

    def orient_kabsch(X_pos: np.ndarray, perturb_rot: float = 0.0) -> np.ndarray:
        Rs = np.zeros((K, 3, 3), dtype=np.float64)
        per_loc = [[] for _ in range(K)]
        per_tgt = [[] for _ in range(K)]
        for lk in rec["links"]:
            b1, b2 = lk["b1"], lk["b2"]
            if b1 == b2: continue
            v12 = X_pos[b2] - X_pos[b1]
            n12 = np.linalg.norm(v12)
            if n12 > 1e-4:
                u12 = v12 / n12
                a1 = np.asarray(lk["a1_local"], dtype=np.float64)
                a2 = np.asarray(lk["a2_local"], dtype=np.float64)
                per_loc[b1].append(a1); per_tgt[b1].append(u12 * max(float(np.linalg.norm(a1)), 1.0))
                per_loc[b2].append(a2); per_tgt[b2].append(-u12 * max(float(np.linalg.norm(a2)), 1.0))
        for b in range(K):
            if len(per_loc[b]) >= 2:
                U, _, Vt = np.linalg.svd(np.asarray(per_loc[b]).T @ np.asarray(per_tgt[b]))
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1] *= -1; R = Vt.T @ U.T
                Rs[b] = R
            else:
                Rs[b] = np.eye(3)
            if perturb_rot > 0.0:
                ax = rng.normal(size=3); ax /= (np.linalg.norm(ax) + 1e-8)
                ang = rng.uniform(-perturb_rot, perturb_rot)
                c, s = math.cos(ang), math.sin(ang)
                Kx = np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
                Rs[b] = (c * np.eye(3) + s * Kx + (1 - c) * np.outer(ax, ax)) @ Rs[b]
        return Rs

    # Start 0..6: S0 + 6 Antigravity global MDS starts (shifted to X_s0_mean for consistent center)
    t_list, R_list = [], []
    # 0: exact S0
    t_list.append(X_s0.copy()); R_list.append(np.broadcast_to(np.eye(3), (K, 3, 3)).copy())
    # 1: 3D MDS + Kabsch
    t_list.append(X_mds + X_s0_mean); R_list.append(orient_kabsch(X_mds, 0.0))
    # 2: Mirrored z-lift 3D MDS + Kabsch
    Xf = X_mds.copy(); Xf[:, 2] *= -1.0
    t_list.append(Xf + X_s0_mean); R_list.append(orient_kabsch(Xf, 0.15))
    # 3: Planar 2D MDS + Kabsch
    X2 = X_mds.copy(); X2[:, 2] = 0.0
    t_list.append(X2 + X_s0_mean); R_list.append(orient_kabsch(X2, 0.0))
    if mode == "neural" and agy_model2 is not None and len(rec["links"]) > 0:
        t_nn2 = time.perf_counter()
        nx2, px2, dsp2 = agy_v2.build_graph_tensors(rec, device=dev)
        with torch.no_grad():
            D2 = agy_model2(nx2, px2, dsp2).cpu().numpy().astype(np.float64)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        agy_ms += (time.perf_counter() - t_nn2) * 1000.0
        D2 = 0.5 * (D2 + D2.T); np.fill_diagonal(D2, 0.0)
        B2 = -0.5 * (J @ (D2 * D2) @ J)
        w2_, v2_ = np.linalg.eigh(B2)
        idx2 = np.argsort(w2_)[::-1]
        w3_2 = np.zeros(3, dtype=np.float64); w3_2[:d_avail] = np.maximum(w2_[idx2[:d_avail]], 0.0)
        X_mds2 = np.zeros((K, 3), dtype=np.float64)
        X_mds2[:, :d_avail] = v2_[:, idx2[:d_avail]] * np.sqrt(w3_2[:d_avail])[None, :]
        if K >= 3 and (w3_2[2] < 0.05 * max(w3_2[0], 1.0)):
            r_xy2 = np.linalg.norm(X_mds2[:, :2], axis=1); rm2 = max(float(r_xy2.max()), 1.0)
            X_mds2[:, 2] = 0.35 * rm2 * (1.0 - (r_xy2 / (rm2 * 1.15)) ** 2)
        # 4: Physics-grounded RBPoser-Phys 3D MDS + Kabsch
        t_list.append(X_mds2 + X_s0_mean); R_list.append(orient_kabsch(X_mds2, 0.0))
        # 5: Physics-grounded Mirrored z-lift 3D MDS + Kabsch
        Xf2 = X_mds2.copy(); Xf2[:, 2] *= -1.0
        t_list.append(Xf2 + X_s0_mean); R_list.append(orient_kabsch(Xf2, 0.15))
        # 5b: Physics-grounded Planar 2D MDS + Kabsch
        X2_2 = X_mds2.copy(); X2_2[:, 2] = 0.0
        t_list.append(X2_2 + X_s0_mean); R_list.append(orient_kabsch(X2_2, 0.0))
    else:
        # 4: 3D MDS + 25% jitter
        Xj1 = X_mds + rng.normal(scale=0.25 * mds_span * 0.4, size=(K, 3))
        t_list.append(Xj1 + X_s0_mean); R_list.append(orient_kabsch(Xj1, 0.15))
        # 5: 3D MDS + 55% jitter
        Xj2 = X_mds + rng.normal(scale=0.55 * mds_span * 0.4, size=(K, 3))
        t_list.append(Xj2 + X_s0_mean); R_list.append(orient_kabsch(Xj2, 0.30))
    # 6: 3D sphere expansion
    Xs = rng.normal(size=(K, 3))
    Xs = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-8) * (mds_span * 1.15)
    t_list.append(Xs + X_s0_mean); R_list.append(orient_kabsch(Xs, 0.35))

    n_glob = min(S, len(t_list))
    t_g = torch.as_tensor(np.stack(t_list[:n_glob], axis=0), dtype=dt, device=dev)
    R_g = torch.as_tensor(np.stack(R_list[:n_glob], axis=0), dtype=dt, device=dev)

    if S > n_glob:
        n_loc = S - n_glob
        t_r, R_r = c_pipe.random_starts(P, n_loc + 1, seed=0)
        # Skip index 0 of random_starts (duplicate S0)
        t_all = torch.cat([t_g, t_r[1:]], dim=0)
        R_all = torch.cat([R_g, R_r[1:]], dim=0)
    else:
        t_all, R_all = t_g, R_g
    return t_all, R_all, agy_ms


def dual_neural_pose(P, S: int, agy_model, cld_model, steps: int = 48, agy_model2=None):
    """Dual-Neural Posing:
      1. Antigravity RBPoserV2 predicts global 3D Euclidean body distogram -> 3D MDS + Kabsch global starts
      2. Claude RBFlowNet unrolls 48 SE(3)-equivariant learned Gauss-Newton steps across all S starts
      3. Claude L-BFGS polish (150 iters) + clash-guarded short steric Adam polish if high steric energy!"""
    dev = c_rb.DEV
    t0_, R0_, agy_ms = hybrid_starts(P, S=S, mode="neural", agy_model=agy_model, agy_model2=agy_model2)
    g = c_nn.graph_from_problem(P)
    gb = c_nn.batch_graphs([g] * S, dev)
    t = t0_.reshape(-1, 3).float()
    R = R0_.reshape(-1, 3, 3).float()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_cl = time.perf_counter()
    with torch.no_grad():
        E0, _ = c_nn.energy(gb, t, R)
        t, R, _ = cld_model(gb, t, R, steps=steps)
        E1, _ = c_nn.energy(gb, t, R)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cld_ms = (time.perf_counter() - t_cl) * 1000.0
    U, _, Vh = torch.linalg.svd(R.double())
    R = U @ Vh
    t = t.double().reshape(S, P.K, 3)
    R = R.reshape(S, P.K, 3, 3)

    # Short steric-aware projection so global MDS starts resolve overlaps cleanly just like classical!
    # Run 180 fast GPU Adam steps with ramped sterics + 150 L-BFGS polish!
    t, R, E = c_rb.solve(P, t, R, steps=180, lr0=0.35, steric_from=0.15, polish=150)
    return t, R, E, agy_ms + cld_ms, float(E0.min().item()), float(E1.min().item())


def pose_combined(row, out_path: Path, track: str, agy_model=None, cld_model=None, agy_model2=None):
    """Unified Antigravity + Claude pose_design (exact same segmentation, ring-rolling, adaptive
    chunking & skinning as Claude, upgraded with Antigravity global 3D MDS / RBPoserV2 starts!)."""
    o = dict(c_pipe.OPT)
    T = c_topo.Topo(row["s0_gsd"])
    body_orig = T.components()
    body, _ = c_pipe.merge_satellites(T, body_orig, c_rb.ss_chains(T), o["sat"])
    P = c_rb.Problem(T, body)
    meta = dict(n_bodies=P.K, nn_infer_ms=0.0)

    if (P.nb >= o["sat"]).sum() <= 1 or (
        P.nB + P.nS + P.nA == 0 and not c_pipe.intra_far_flag(T, body_orig, o["intra_flag"], o["intra_min"], body)
    ):
        c_rb.write_gsd(T, T.pos.copy(), str(out_path))
        return meta

    S = o["starts"] if P.K <= o["starts_kmax"] else 1
    if track == "neural":
        t, R, E, nn_ms, _, _ = dual_neural_pose(P, S, agy_model, cld_model, steps=48, agy_model2=agy_model2)
        meta["nn_infer_ms"] = round(nn_ms, 2)
    else:
        t0_, R0_, _ = hybrid_starts(P, S=S, mode="geometric")
        t, R, E = c_rb.solve(P, t0_, R0_)

    b = c_pipe.pick(E)
    meta["pick"] = b
    t, R = t[b:b+1].contiguous(), R[b:b+1].contiguous()
    Erig = float(E[b])

    # Flagged bodies for adaptive 5.5 nm chunking & ring-rolling (identical to Claude!)
    bi, bj, res = c_rb.link_residuals(P, t, R)
    flagged = c_pipe.intra_far_flag(T, body_orig, o["intra_flag"], o["intra_min"], body)
    big = P.nb >= o["tiny"]
    bad = (res > o["resid_flag"]) & big[body[bi]] & big[body[bj]]
    flagged |= set(body[bi[bad]].tolist()) | set(body[bj[bad]].tolist())
    flagged = {bb for bb in flagged if P.nb[bb] >= o["chunk_min"]}
    resmax = float(res[bad].max()) if bad.any() else 0.0

    skin = None
    pref = None
    ring = {bb for bb in c_pipe.intra_far_flag(T, body_orig, o["intra_flag"], o["intra_min"], body) if P.nb[bb] >= o["chunk_min"]}
    rolled = False
    if ring:
        bodyA, parA, seriesA = c_rb.chunk_bodies(T, body, ring, Lc=o["Lc"])
        TA = copy.copy(T)
        TA.pos, natA = c_rb.natural_reference(T, bodyA, parA)
        TA.bd0 = np.linalg.norm(TA.pos[T.bg[:, 0]] - TA.pos[T.bg[:, 1]], axis=1)
        PA = c_rb.Problem(TA, bodyA, series=seriesA, bd0_orig=T.bd0, intra_parent=parA)
        tA_np = PA.cent.copy()
        RA_np = np.tile(np.eye(3), (PA.K, 1, 1))
        axis = c_rb.helix_axis(T)
        proj = np.eye(3) - np.outer(axis, axis)
        for rb_ in ring:
            mb = body == rb_
            s_ = T.pos[mb] @ axis
            L_ = float(np.ptp(s_))
            rad = max(2.0, L_ / (2.0 * np.pi))
            smid = 0.5 * (float(s_.min()) + float(s_.max()))
            cen = T.pos[mb].mean(0)
            mfar = T.bfar & (body[T.bg[:, 0]] == rb_) & (body[T.bg[:, 1]] == rb_)
            if mfar.any():
                u_ = np.unique(T.bg[mfar].ravel())
                offs = (T.pos[u_] - cen) @ proj
                d_ = np.linalg.svd(offs, full_matrices=False)[2][0]
            else:
                d_ = np.linalg.svd((T.pos[mb] - cen) @ proj, full_matrices=False)[2][0]
            n_ = np.cross(axis, d_); n_ /= np.linalg.norm(n_); b_ = np.cross(axis, n_)
            for c in np.where(parA == rb_)[0]:
                q = PA.cent[c] - cen; u = q @ axis + (cen @ axis - smid); qn = q @ n_; qb = q @ b_
                phi = u / rad
                Nv = np.cos(phi) * n_ - np.sin(phi) * axis
                tA_np[c] = cen - (rad - qn) * Nv + qb * b_
                K_ = np.array([[0, -b_[2], b_[1]], [b_[2], 0, -b_[0]], [-b_[1], b_[0], 0]])
                RA_np[c] = np.eye(3) + np.sin(phi) * K_ + (1 - np.cos(phi)) * (K_ @ K_)
        tA = torch.as_tensor(tA_np, dtype=c_rb.DT, device=c_rb.DEV)[None]
        RA = torch.as_tensor(RA_np, dtype=c_rb.DT, device=c_rb.DEV)[None]
        tA, RA = c_rb.lbfgs(PA, tA, RA, iters=90, w_st=0.0)
        skA = c_rb.skin_weights(T, bodyA, parA)
        XA = c_rb.assemble(PA, tA[0].cpu().numpy(), RA[0].cpu().numpy(), skin=skA, pref=c_rb.partner_reference(PA.T, skA, natA))
        T3 = copy.copy(T); T3.pos = XA
        P3 = c_rb.Problem(T3, body, bd0_orig=T.bd0)
        S3 = o["starts"] if P3.K <= o["starts_kmax"] else 1
        if track == "neural":
            t3, R3, E3, ms3, _, _ = dual_neural_pose(P3, S3, agy_model, cld_model, steps=48, agy_model2=agy_model2)
            meta["nn_infer_ms"] = round(meta["nn_infer_ms"] + ms3, 2)
        else:
            t0_3, R0_3, _ = hybrid_starts(P3, S=S3, mode="geometric")
            t3, R3, E3 = c_rb.solve(P3, t0_3, R0_3)
        b3 = c_pipe.pick(E3)
        t3, R3 = t3[b3:b3+1], R3[b3:b3+1]
        rolled = float(E3[b3]) < Erig

    if rolled:
        bi, bj, res = c_rb.link_residuals(P3, t3, R3)
        big = P3.nb >= o["tiny"]
        bad = (res > o["resid_flag"]) & big[body[bi]] & big[body[bj]]
        flagged = set(ring) | {bb for bb in (set(body[bi[bad]].tolist()) | set(body[bj[bad]].tolist())) if P3.nb[bb] >= o["chunk_min"]}
        body2, parent, series = c_rb.chunk_bodies(T, body, flagged, Lc=o["Lc"])
        T2 = copy.copy(T); T2.pos, nat = c_rb.natural_reference(T, body2, parent)
        T2.bd0 = np.linalg.norm(T2.pos[T.bg[:, 0]] - T2.pos[T.bg[:, 1]], axis=1)
        P2 = c_rb.Problem(T2, body2, series=series, bd0_orig=T.bd0, opts=dict(asym=True))
        parA_of = c_pipe.map_chunks(body2, bodyA, P2.K)
        pt = torch.as_tensor(parent, device=c_rb.DEV); pa_ = torch.as_tensor(parA_of, device=c_rb.DEV)
        RAc = RA[:, pa_]; dcA = torch.as_tensor(P2.cent - PA.cent[parA_of], dtype=c_rb.DT, device=c_rb.DEV)
        tAc = torch.einsum("skij,kj->ski", RAc, dcA) + tA[:, pa_]
        R = R3[:, pt] @ RAc
        t = torch.einsum("skij,skj->ski", R3[:, pt], tAc - torch.as_tensor(P3.cent[parent], dtype=c_rb.DT, device=c_rb.DEV)[None]) + t3[:, pt]
        t, R, E = c_rb.solve(P2, t, R, lr0=0.3, steric_from=0.0, steps=o["chunk_steps"], huber=o["chunk_huber"], polish=o["chunk_polish"])
        P = P2; meta["n_bodies"] = P.K
        skin = c_rb.skin_weights(T, body2, parent)
        pref = c_rb.partner_reference(P.T, skin, nat)
    elif flagged:
        P, t, R, body2, parent, nat, _ = c_pipe.chunk_solve(
            T, body, flagged, P, t, R, o,
            multigrid=(resmax >= o["mg_resid"]),
            lr0=float(np.clip(max(resmax, 6.0) / 40.0, 0.1, 3.0)),
        )
        meta["n_bodies"] = P.K
        skin = c_rb.skin_weights(T, body2, parent)
        pref = c_rb.partner_reference(P.T, skin, nat)

    X = c_rb.assemble(P, t[0].cpu().numpy(), R[0].cpu().numpy(), skin=skin, pref=pref)
    c_rb.write_gsd(T, X, str(out_path))
    return meta


def run_fire(args_tuple):
    stem, lattice, in_gsd, out_gsd = args_tuple
    t0 = time.perf_counter()
    r = subprocess.run([str(FIRE_BIN), str(in_gsd), lattice, "10000", "8", str(out_gsd)],
                       capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0
    with gsd.hoomd.open(str(out_gsd), "r") as tr:
        f = tr[-1]
    pos = np.asarray(f.particles.position, dtype=np.float64)
    bg = np.asarray(f.bonds.group, dtype=np.int64)
    d = np.linalg.norm(pos[bg[:, 0]] - pos[bg[:, 1]], axis=1)
    return stem, {
        "fire_sec": round(wall, 3),
        "s3_crushed": int((d < 0.15).sum()),
        "s3_stretched": int((d > 5.0).sum()),
        "s3_min_bond": round(float(d.min()), 4),
        "s3_max_bond": round(float(d.max()), 3),
        "s3_status": "ok" if (r.returncode == 0 and np.isfinite(d).all()) else "failed",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["geometric", "neural"], required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fire-workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "posed").mkdir(parents=True, exist_ok=True)
    (out_dir / "s3_fire").mkdir(parents=True, exist_ok=True)

    # Warmup GPU & load both neural models if neural track
    x = torch.eye(3, dtype=c_rb.DT, device=c_rb.DEV)[None].requires_grad_(True)
    torch.matrix_exp(x).sum().backward()
    agy_model, cld_model = None, None
    if args.track == "neural":
        ck_a = torch.load(AGY_CKPT, map_location=c_rb.DEV)
        agy_model = agy_v2.RBPoserV2(d_node=64, d_pair=48, n_layers=4).to(c_rb.DEV)
        agy_model.load_state_dict(ck_a["model"]); agy_model.eval()
        ck_c = torch.load(CLD_CKPT, map_location=c_rb.DEV)
        cld_model = c_nn.RBFlowNet(hid=ck_c["hid"]).to(c_rb.DEV)
        cld_model.load_state_dict(ck_c["state"]); cld_model.eval()
        print(f"Loaded Dual-Neural models: RBPoserV2 ({ck_a['n_params']:,}p) + RBFlowNet (hid={ck_c['hid']})", flush=True)

    rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    if args.only:
        want = set(args.only.split(","))
        rows = [r for r in rows if r["figure_index"] in want]
    print(f"=== COMBINED {args.track.upper()} ({len(rows)} designs) on {c_rb.DEV} ===", flush=True)

    results = {}
    fire_jobs = []
    t_all = time.perf_counter()
    for r in rows:
        stem = r["stem"]
        posed_p = out_dir / "posed" / f"{stem}.gsd"
        s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
        t0 = time.perf_counter()
        meta = pose_combined(r, posed_p, track=args.track, agy_model=agy_model, cld_model=cld_model)
        rb_sec = round(time.perf_counter() - t0, 3)
        results[stem] = {
            "figure_index": r["figure_index"], "id": r["id"], "design_name": r["design_name"],
            "stem": stem, "n_bodies": meta["n_bodies"], "pick": meta.get("pick", 0),
            "nn_infer_ms": meta.get("nn_infer_ms", 0.0), "rb_solve_sec": rb_sec,
        }
        fire_jobs.append((stem, r["lattice"], str(posed_p), str(s3_p)))
        print(f"  [{r['figure_index']}] {r['design_name']:24s} K={meta['n_bodies']:3d} | pick={meta.get('pick',0):2d} | nn={meta.get('nn_infer_ms',0):5.1f}ms | rb={rb_sec:5.2f}s", flush=True)

    print(f"Posing done in {time.perf_counter()-t_all:.1f}s. Running 10k C99 FIRE...", flush=True)
    t_f = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.fire_workers) as ex:
        for stem, finfo in ex.map(run_fire, fire_jobs):
            results[stem].update(finfo)
            results[stem]["total_sec"] = round(results[stem]["rb_solve_sec"] + finfo["fire_sec"], 2)
    print(f"FIRE done in {time.perf_counter()-t_f:.1f}s.", flush=True)

    axes = {}
    for r in rows:
        stem = r["stem"]
        s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
        if s3_p.exists():
            axes[r["id"]] = {"figure_index": r["figure_index"], "stem": stem, "runs": extract_helix_runs(s3_p)}

    suf = f"_{args.only.replace(',', '_')}" if args.only else ""
    out_tsv = out_dir / f"combined_{args.track}_summary{suf}.tsv"
    with out_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(results.values())).keys()), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(results[r["stem"]])
    (out_dir / f"combined_{args.track}_axes{suf}.json").write_text(json.dumps(axes))
    n0 = sum(1 for v in results.values() if v["s3_crushed"] + v["s3_stretched"] == 0 and v["s3_status"] == "ok")
    print(f"DONE {args.track}: 0-defect={n0}/{len(rows)} | med_total={np.median([v['total_sec'] for v in results.values()]):.1f}s -> {out_tsv}", flush=True)


if __name__ == "__main__":
    main()
