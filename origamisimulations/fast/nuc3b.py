#!/usr/bin/env python3
from __future__ import annotations
"""Unified UC3B Fast Structure Predictor (nUC3B / gUC3B / auto fallback to Full UC3B).

Single self-contained CLI supporting four automatically detected structural regimes
directly from an S0 GSD blueprint (zero target metadata required):
  1. surface_of_revolution : Coaxial single- or multi-ring closed assemblies
                             (e.g. CandlestickBarrel, SphereMatch) via phase-aligned
                             differential-geometry embedding (< 0.4 s).
  2. multi_rb              : Multi-domain rigid-body assemblies (polyhedra, meshes,
                             hinges, cages, wireframe triangles) via Dual-Neural
                             RBPoser + RBFlowNet (nUC3B) or 3D MDS + SE(3) solver
                             (gUC3B) + adaptive chunking/ring-rolling.
                             Pre-folded multi-body bricks (RMS disp < 1.5 nm, no
                             ring/chunking) automatically chain into Route D GNN!
  3. euler_bernoulli       : Curved single-domain insertion/deletion 3D bundles
                             (12 deg <= pred_bend <= 270 deg, min cross-sec std >= 2.0 nm)
                             via exact d-weighted SE(3) Rodrigues integration (< 0.3 s).
  4. route_d               : Straight / twisted / cryo-EM single-domain bundles and
                             sheets via Route D E(3)-equivariant GNN + Laplacian
                             smoothing (lam=30).

All regimes finish with frozen 10k-step multithreaded C99 CPU FIRE and an automatic
physical QC gate (0 crushed bonds < 0.15 nm, 0 stretched bonds > 5.0 nm, finite
coordinates). If local defects remain, a fast local rescue (+10k FIRE or s0 retry)
runs automatically; in --mode auto, persistent failures trigger Full UC3B escalation.
"""
import argparse, concurrent.futures, copy, csv, json, math, os, subprocess, sys, time
from pathlib import Path

_FAST_DIR = Path(__file__).resolve().parent
if str(_FAST_DIR) not in sys.path:
    sys.path.insert(0, str(_FAST_DIR))

import gsd.hoomd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

import topo as c_topo
import rbpose as c_rb
import pipeline as c_pipe
import nnpose as c_nn
import rb_poser as rb_poser_mod
from rb_solver import extract_helix_runs
from model_sandbox.langevin_surrogate.checkpoint import load_checkpoint
from model_sandbox.minimizer_surrogate.data import GraphExample, _encode_graph, unwrap_positions

_WEIGHTS_DIR = Path(os.environ.get("UC3B_WEIGHTS_DIR", str(_FAST_DIR / "weights")))
FIRE_SRC = _FAST_DIR / "c99_fire" / "uc3b_fire.c"
FIRE_BIN = _FAST_DIR / "c99_fire" / "uc3b_fire"
ROUTED_CKPT = _WEIGHTS_DIR / "uc3b_surrogate_best.pt"
DEFAULT_AGY_CKPT = _WEIGHTS_DIR / "rb_poser.pt"
DEFAULT_CLD_CKPT = _WEIGHTS_DIR / "rbflownet.pt"


def ensure_fire_binary() -> Path:
    """Return path to compiled uc3b_fire binary, auto-compiling from C99 source on first use."""
    global FIRE_BIN
    candidates = [FIRE_BIN, Path.home() / ".cache" / "uc3b" / "uc3b_fire"]
    for c in candidates:
        if c.exists() and os.access(str(c), os.X_OK):
            FIRE_BIN = c
            return c
    if not FIRE_SRC.exists():
        raise FileNotFoundError(f"Missing C99 FIRE source: {FIRE_SRC}")
    import platform, shutil
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (clang/gcc) found to build uc3b_fire")
    target = FIRE_BIN
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        test_f = target.parent / ".write_test"
        test_f.write_text("ok"); test_f.unlink()
    except OSError:
        target = Path.home() / ".cache" / "uc3b" / "uc3b_fire"
        target.parent.mkdir(parents=True, exist_ok=True)
    arch = "-march=native" if platform.machine().lower() in ("x86_64", "amd64") else "-mcpu=native"
    cmd = [cc, "-O3", "-ffast-math", arch, "-pthread", str(FIRE_SRC), "-o", str(target), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        cmd_fb = [cc, "-O3", "-ffast-math", "-pthread", str(FIRE_SRC), "-o", str(target), "-lm"]
        r = subprocess.run(cmd_fb, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Failed to compile uc3b_fire.c: {r.stderr[-400:]}")
    FIRE_BIN = target
    return target


def bond_qc(gsd_path: Path) -> dict:
    with gsd.hoomd.open(str(gsd_path), "r") as tr:
        f = tr[-1]
    pos = np.asarray(f.particles.position, dtype=np.float64)
    bg = np.asarray(f.bonds.group, dtype=np.int64)
    if len(bg) == 0:
        return {"crushed": 0, "stretched": 0, "min_bond": float("nan"), "max_bond": float("nan"), "finite": True}
    d = np.linalg.norm(pos[bg[:, 0]] - pos[bg[:, 1]], axis=1)
    fin = bool(np.isfinite(d).all() and np.isfinite(pos).all())
    if not fin:
        return {"crushed": -1, "stretched": -1, "min_bond": float("nan"), "max_bond": float("nan"), "finite": False}
    return {
        "crushed": int((d < 0.15).sum()),
        "stretched": int((d > 5.0).sum()),
        "min_bond": round(float(d.min()), 4),
        "max_bond": round(float(d.max()), 3),
        "finite": True,
    }


def run_fire(in_gsd: Path, lattice: str, out_gsd: Path, steps: int = 10000, threads: int = 8) -> tuple[float, dict, bool]:
    t0 = time.perf_counter()
    r = subprocess.run([str(FIRE_BIN), str(in_gsd), lattice, str(steps), str(threads), str(out_gsd)],
                       capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0
    ok = (r.returncode == 0) and out_gsd.exists()
    qc = bond_qc(out_gsd) if ok else {"crushed": -1, "stretched": -1, "min_bond": float("nan"), "max_bond": float("nan"), "finite": False}
    return round(wall, 3), qc, ok and qc["finite"]


def laplacian_smooth_disp(x0: np.ndarray, x1: np.ndarray, bg: np.ndarray, lam: float = 30.0) -> np.ndarray:
    n = len(x0)
    if len(bg) == 0 or lam <= 0.0:
        return x1.copy()
    u = bg[:, 0].astype(np.int64); v = bg[:, 1].astype(np.int64)
    mask = u != v; u, v = u[mask], v[mask]
    pairs = np.unique(np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1), axis=0)
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    A = sp.csr_matrix((np.ones(len(i), dtype=np.float64), (i, j)), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    M = sp.eye(n, format="csr", dtype=np.float64) + float(lam) * (sp.diags(deg, format="csr") - A)
    disp = (x1 - x0).astype(np.float64)
    out = np.zeros_like(disp)
    for ax in range(3):
        out[:, ax] = spla.spsolve(M, disp[:, ax])
    return x0 + out


def run_routed_gnn(in_gsd: Path, out_gsd: Path, lattice: str, rd_model, rd_cfg, dev) -> float:
    """Apply Route D E(3)-equivariant GNN + Laplacian lam=30 smoothing to an input GSD."""
    vocab, axis_strides = rd_cfg
    t0 = time.perf_counter()
    with gsd.hoomd.open(str(in_gsd), "r") as tr:
        f = tr[-1]
    x0 = unwrap_positions(f).astype(np.float64)
    bg = np.asarray(f.bonds.group, dtype=np.int64)
    encoded = _encode_graph(f, vocab, axis_strides=axis_strides)
    ex_g = GraphExample(
        positions=torch.from_numpy(x0.astype(np.float32)),
        target=None,
        node_type=encoded[0],
        node_scalar=encoded[1],
        edge_index=encoded[2],
        edge_type=encoded[3],
        edge_scalar=encoded[4],
        edge_kind=encoded[5],
        particle_is_base=encoded[6],
        design_id=in_gsd.stem,
    ).to(dev)
    with torch.no_grad():
        out = rd_model(ex_g)
        x1 = out.mean_nm.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    x2 = laplacian_smooth_disp(x0, x1, bg, lam=30.0)
    # Write output GSD preserving all topology from in_gsd
    with gsd.hoomd.open(str(in_gsd), "r") as tr:
        f0 = tr[-1]
        nf = gsd.hoomd.Frame()
        nf.configuration.step = 0
        nf.configuration.box = np.asarray(f0.configuration.box, dtype=np.float32)
        nf.particles.N = f0.particles.N
        nf.particles.types = list(f0.particles.types)
        nf.particles.typeid = np.asarray(f0.particles.typeid, dtype=np.uint32)
        nf.particles.position = x2.astype(np.float32)
        nf.bonds.N = f0.bonds.N
        nf.bonds.types = list(f0.bonds.types)
        nf.bonds.typeid = np.asarray(f0.bonds.typeid, dtype=np.uint32)
        nf.bonds.group = np.asarray(f0.bonds.group, dtype=np.uint32)
        nf.angles.N = f0.angles.N
        nf.angles.types = list(f0.angles.types)
        nf.angles.typeid = np.asarray(f0.angles.typeid, dtype=np.uint32)
        nf.angles.group = np.asarray(f0.angles.group, dtype=np.uint32)
        nf.dihedrals.N = f0.dihedrals.N
        nf.dihedrals.types = list(f0.dihedrals.types)
        nf.dihedrals.typeid = np.asarray(f0.dihedrals.typeid, dtype=np.uint32)
        nf.dihedrals.group = np.asarray(f0.dihedrals.group, dtype=np.uint32)
    with gsd.hoomd.open(str(out_gsd), "w") as out_tr:
        out_tr.append(nf)
    return round((time.perf_counter() - t0) * 1000.0, 2)


def place_unattached_harmonic(X: np.ndarray, body: np.ndarray, bg: np.ndarray) -> np.ndarray:
    un = np.where(body < 0)[0]
    if len(un) == 0:
        return X
    X = X.copy(); n = len(X)
    u, v = bg[:, 0], bg[:, 1]
    mask = (u != v) & ((body[u] < 0) | (body[v] < 0))
    u, v = u[mask], v[mask]
    m = len(un); idx_map = np.full(n, -1, dtype=np.int64); idx_map[un] = np.arange(m)
    rm, cm, vm = [], [], []
    rhs = np.zeros((m, 3), dtype=np.float64); deg = np.zeros(m, dtype=np.float64)
    for a, b in zip(u, v):
        ia, ib = idx_map[a], idx_map[b]
        if ia >= 0 and ib >= 0:
            deg[ia] += 1.0; deg[ib] += 1.0
            rm.extend([ia, ib]); cm.extend([ib, ia]); vm.extend([-1.0, -1.0])
        elif ia >= 0:
            deg[ia] += 1.0; rhs[ia] += X[b]
        elif ib >= 0:
            deg[ib] += 1.0; rhs[ib] += X[a]
    rm.extend(range(m)); cm.extend(range(m)); vm.extend((deg + 1e-6).tolist())
    L = sp.csr_matrix((vm, (rm, cm)), shape=(m, m))
    for ax in range(3):
        X[un, ax] = spla.spsolve(L, rhs[:, ax] + 1e-6 * X[un, ax])
    return X


def surface_of_revolution_pose(T, body, P) -> np.ndarray:
    """Phase-aligned differential-geometry coaxial surface-of-revolution embedding."""
    K = P.K
    axis = c_rb.helix_axis(T)
    pos = T.pos
    s_all = pos @ axis
    proj = np.eye(3) - np.outer(axis, axis)
    if K > 1:
        cents_perp = (P.cent - P.cent.mean(0)) @ proj
        _, _, Vt = np.linalg.svd(cents_perp, full_matrices=False)
        ey = Vt[0] if np.linalg.norm(Vt[0]) > 1e-6 else np.array([0.0, 1.0, 0.0])
        ey = ey - (ey @ axis) * axis; ey /= np.linalg.norm(ey)
        ex = np.cross(ey, axis); ex /= np.linalg.norm(ex)
    else:
        pts_p = (pos[body == 0] - pos[body == 0].mean(0)) @ proj
        _, _, Vt = np.linalg.svd(pts_p, full_matrices=False)
        ey = Vt[0]; ey = ey - (ey @ axis) * axis; ey /= np.linalg.norm(ey)
        ex = np.cross(ey, axis); ex /= np.linalg.norm(ex)

    if K == 1:
        order = [0]
    else:
        adj = np.zeros((K, K), dtype=np.float64)
        for idx in P.bond_idx:
            b1, b2 = int(body[T.bg[idx, 0]]), int(body[T.bg[idx, 1]])
            if b1 != b2 and b1 >= 0 and b2 >= 0:
                adj[b1, b2] += 1.0; adj[b2, b1] += 1.0
        for a1, a2, _, _ in P.links_all:
            b1, b2 = int(body[a1]), int(body[a2])
            if b1 != b2 and b1 >= 0 and b2 >= 0:
                adj[b1, b2] += 1.0; adj[b2, b1] += 1.0
        deg = adj.sum(axis=1)
        _, v = np.linalg.eigh(np.diag(deg) - adj)
        order = list(np.argsort(v[:, 1]))
        if (P.cent[order[-1]] @ ey) < (P.cent[order[0]] @ ey):
            order = order[::-1]

    R_b = np.zeros(K); L_b = np.zeros(K); smid_b = np.zeros(K)
    ymin_b = np.zeros(K); ymax_b = np.zeros(K); ymid_b = np.zeros(K); xmid_b = np.zeros(K)
    for b in range(K):
        mb = (body == b); sb = s_all[mb]
        L_b[b] = max(float(np.ptp(sb)) + 0.34, 4.0)
        R_b[b] = max(1.8, L_b[b] / (2.0 * math.pi))
        smid_b[b] = 0.5 * (float(sb.min()) + float(sb.max()))
        yb = pos[mb] @ ey; xb = pos[mb] @ ex
        ymin_b[b], ymax_b[b], ymid_b[b] = float(yb.min()), float(yb.max()), float(yb.mean())
        xmid_b[b] = float(xb.mean())

    phi_off = np.zeros(K)
    bg = T.bg
    pair_dphi = {}
    for k in range(len(bg)):
        u, v = int(bg[k, 0]), int(bg[k, 1])
        b1, b2 = int(body[u]), int(body[v])
        if b1 >= 0 and b2 >= 0 and b1 != b2:
            p1 = 2.0 * math.pi * (s_all[u] - smid_b[b1]) / L_b[b1]
            p2 = 2.0 * math.pi * (s_all[v] - smid_b[b2]) / L_b[b2]
            pair_dphi.setdefault((b1, b2), []).append(p2 - p1)
            pair_dphi.setdefault((b2, b1), []).append(p1 - p2)
    for idx_k in range(K - 1):
        b0, b1 = order[idx_k], order[idx_k + 1]
        dps = pair_dphi.get((b0, b1), [])
        if dps:
            arr = np.asarray(dps, dtype=np.float64)
            mean_dp = math.atan2(float(np.mean(np.sin(arr))), float(np.mean(np.cos(arr))))
            phi_off[b1] = phi_off[b0] - mean_dp
        else:
            phi_off[b1] = phi_off[b0]

    z_ord = np.zeros(K)
    for idx_k in range(K - 1):
        b0, b1 = order[idx_k], order[idx_k + 1]
        hw0 = 0.5 * (ymax_b[b0] - ymin_b[b0]); hw1 = 0.5 * (ymax_b[b1] - ymin_b[b1])
        ds = max(2.40, hw0 + hw1 + 0.65)
        dR = R_b[b1] - R_b[b0]
        dz = math.sqrt(max((0.40 * ds) ** 2, ds * ds - dR * dR))
        z_ord[idx_k + 1] = z_ord[idx_k] + dz
    z_ord -= z_ord.mean()

    z_b = np.zeros(K); alpha_b = np.zeros(K)
    for idx_k, b in enumerate(order):
        z_b[b] = z_ord[idx_k]
        if K == 1:
            alpha_b[b] = 0.0
        else:
            k_lo = max(0, idx_k - 1); k_hi = min(K - 1, idx_k + 1)
            alpha_b[b] = math.atan2(R_b[order[k_hi]] - R_b[order[k_lo]], max(z_ord[k_hi] - z_ord[k_lo], 1e-4))

    tgt_d = np.where(T.bfar, 0.85, T.bd0)
    best_E = 1e30; best_X = None
    for phi_sign in (1.0, -1.0):
        for rad_sign in (1.0, -1.0):
            X = np.zeros_like(pos)
            for b in range(K):
                mb = (body == b)
                if not np.any(mb): continue
                pts = pos[mb]
                s_loc = (pts @ axis) - smid_b[b]
                phi = phi_sign * (2.0 * math.pi * s_loc / L_b[b] + phi_off[b])
                dx = rad_sign * ((pts @ ex) - xmid_b[b])
                dy = (pts @ ey) - ymid_b[b]
                ca, sa = math.cos(alpha_b[b]), math.sin(alpha_b[b])
                r_i = np.maximum(0.8, R_b[b] + dx * ca + dy * sa)
                z_i = z_b[b] - dx * sa + dy * ca
                X[mb, 0] = r_i * np.cos(phi)
                X[mb, 1] = r_i * np.sin(phi)
                X[mb, 2] = z_i
            X = place_unattached_harmonic(X, body, bg)
            d = np.linalg.norm(X[bg[:, 0]] - X[bg[:, 1]], axis=1)
            E = float(np.mean((d - tgt_d) ** 2)) + 5.0 * float(np.mean(np.maximum(0.20 - d, 0.0) ** 2))
            if E < best_E:
                best_E = E; best_X = X
    return best_X


def rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-10: return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def is_2d_tc_sheet(s0_path: Path, T) -> bool:
    """Detect out-of-distribution single-layer 2D twist-corrected sheets (sv[2] < 1.5 nm
    and >0.5% b-b-near insertion/deletion strain), where the 3D-brick Route D GNN is OOD."""
    sv = np.linalg.svd(T.pos - T.pos.mean(0), compute_uv=False) / math.sqrt(max(T.N, 1))
    if float(sv[2]) >= 1.5:
        return False
    with gsd.hoomd.open(str(s0_path), "r") as tr:
        f = tr[0]
    btypes = list(f.bonds.types)
    if "b-b-near" not in btypes:
        return False
    bt = np.asarray(f.bonds.typeid, dtype=np.int64)
    bb_id = btypes.index("b-b-near")
    d_bb = T.bd0[bt == bb_id]
    return bool(len(d_bb) > 0 and float((np.abs(d_bb - 0.34) > 0.02).mean()) > 0.005)


def try_euler_bernoulli(s0_path: Path, T) -> tuple[np.ndarray | None, float]:
    """Exact d-weighted overlapping Gaussian-window Euler-Bernoulli kinematic beam integrator
    with 3D cross-section guard (min(std_u, std_v) >= 2.0 nm, 12 deg <= bend <= 270 deg)."""
    with gsd.hoomd.open(str(s0_path), "r") as tr:
        f = tr[0]
    pos = np.asarray(f.particles.position, dtype=np.float64)
    bg = np.asarray(f.bonds.group, dtype=np.int64)
    bt = np.asarray(f.bonds.typeid, dtype=np.int64)
    btypes = list(f.bonds.types)
    if "b-b-near" not in btypes:
        return None, 0.0
    bb_id = btypes.index("b-b-near")
    bb_g = bg[bt == bb_id]
    if len(bb_g) < 50:
        return None, 0.0
    vec = pos[bb_g[:, 1]] - pos[bb_g[:, 0]]
    d = np.linalg.norm(vec, axis=1)
    ok = (d > 0.05) & (d < 2.5)
    if ok.sum() < 50 or float((np.abs(d[ok] - 0.34) > 0.02).mean()) < 0.005:
        return None, 0.0

    u_vec = vec[ok] / np.maximum(d[ok, None], 1e-6)
    _, _, Vt_ax = np.linalg.svd(u_vec, full_matrices=False)
    ez = Vt_ax[0]; ez /= np.linalg.norm(ez)
    com = pos.mean(0)
    rel = pos - com
    s_all = rel @ ez
    perp = rel - np.outer(s_all, ez)
    _, _, Vt_p = np.linalg.svd(perp, full_matrices=False)
    eu = Vt_p[0]; eu /= np.linalg.norm(eu)
    ev = np.cross(ez, eu); ev /= np.linalg.norm(ev)
    if min(float(np.std(rel @ eu)), float(np.std(rel @ ev))) < 2.0:
        return None, 0.0

    mid = 0.5 * (pos[bb_g[ok, 0]] + pos[bb_g[ok, 1]]) - com
    s_m = mid @ ez; u_m = mid @ eu; v_m = mid @ ev
    d_ok = d[ok]
    eps = (0.34 - d_ok) / d_ok
    w = d_ok

    s_min, s_max = float(s_all.min()), float(s_all.max())
    L_tot = s_max - s_min
    if L_tot < 10.0:
        return None, 0.0

    sw = np.sqrt(w)
    Ag = np.column_stack([np.ones_like(u_m), u_m, v_m]) * sw[:, None]
    cg = np.linalg.solve(Ag.T @ Ag + np.diag([1e-6, 1e-2, 1e-2]), Ag.T @ (eps * sw))
    glob_bend_deg = float(np.degrees(math.hypot(cg[1], cg[2]) * L_tot))
    if glob_bend_deg < 12.0 or glob_bend_deg > 270.0:
        return None, round(glob_bend_deg, 1)

    n_grid = max(32, int(round(L_tot / 1.5)))
    s_grid = np.linspace(s_min, s_max, n_grid)
    ds = s_grid[1] - s_grid[0]
    sigma = max(4.5, L_tot / 10.0)
    e0_g = np.zeros(n_grid); ku_g = np.zeros(n_grid); kv_g = np.zeros(n_grid)
    for gi, sg in enumerate(s_grid):
        gw = np.exp(-0.5 * ((s_m - sg) / sigma) ** 2) * w
        if gw.sum() < 1e-3:
            e0_g[gi], ku_g[gi], kv_g[gi] = cg[0], cg[1], cg[2]
            continue
        sgw = np.sqrt(gw)
        Ai = np.column_stack([np.ones_like(u_m), u_m, v_m]) * sgw[:, None]
        H = Ai.T @ Ai + np.diag([1e-4, 0.25, 0.25])
        rhs = Ai.T @ (eps * sgw) + np.array([1e-4 * cg[0], 0.25 * cg[1], 0.25 * cg[2]])
        ci = np.linalg.solve(H, rhs)
        e0_g[gi] = float(np.clip(ci[0], -0.20, 0.25))
        ku_g[gi] = float(np.clip(ci[1], -0.08, 0.08))
        kv_g[gi] = float(np.clip(ci[2], -0.08, 0.08))

    tot_bend = float(np.degrees(np.sum(np.hypot(ku_g, kv_g)) * ds))
    if tot_bend < 12.0 or tot_bend > 270.0:
        return None, round(tot_bend, 1)

    C_grid = np.zeros((n_grid, 3), dtype=np.float64)
    R_grid = np.zeros((n_grid, 3, 3), dtype=np.float64)
    R_cur = np.column_stack([eu, ev, ez])
    R_grid[0] = R_cur.copy()
    for gi in range(n_grid - 1):
        e0_m = 0.5 * (e0_g[gi] + e0_g[gi + 1])
        ku_m = 0.5 * (ku_g[gi] + ku_g[gi + 1])
        kv_m = 0.5 * (kv_g[gi] + kv_g[gi + 1])
        w_loc = np.array([kv_m * ds, -ku_m * ds, 0.0])
        R_mid = R_cur @ rodrigues(0.5 * w_loc)
        C_grid[gi + 1] = C_grid[gi] + (1.0 + e0_m) * ds * R_mid[:, 2]
        R_cur = R_cur @ rodrigues(w_loc)
        R_grid[gi + 1] = R_cur.copy()

    u_all = rel @ eu; v_all = rel @ ev
    t_idx = np.clip((s_all - s_min) / ds, 0.0, n_grid - 1.00001)
    i0 = t_idx.astype(np.int64); frac = (t_idx - i0)[:, None]
    c_i = (1.0 - frac) * C_grid[i0] + frac * C_grid[i0 + 1]
    eu_i = (1.0 - frac) * R_grid[i0, :, 0] + frac * R_grid[i0 + 1, :, 0]
    ev_i = (1.0 - frac) * R_grid[i0, :, 1] + frac * R_grid[i0 + 1, :, 1]
    eu_i /= np.maximum(np.linalg.norm(eu_i, axis=1, keepdims=True), 1e-8)
    ev_i = ev_i - (ev_i * eu_i).sum(axis=1, keepdims=True) * eu_i
    ev_i /= np.maximum(np.linalg.norm(ev_i, axis=1, keepdims=True), 1e-8)
    X_new = com + c_i + u_all[:, None] * eu_i + v_all[:, None] * ev_i
    return X_new, round(tot_bend, 1)


# Import combined RB helpers cleanly
import run_combined as comb_mod


def predict_one(s0_path: Path, lattice: str, out_dir: Path, mode: str, rb_flag: str,
                models: dict, fire_threads: int = 8) -> dict:
    """Run unified prediction on one S0 GSD design."""
    stem = s0_path.stem
    (out_dir / "posed").mkdir(parents=True, exist_ok=True)
    (out_dir / "s3_fire").mkdir(parents=True, exist_ok=True)
    posed_p = out_dir / "posed" / f"{stem}.gsd"
    s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
    t_start = time.perf_counter()

    # Inspect S0 topology (< 0.1 s)
    T = c_topo.Topo(str(s0_path))
    body_orig = T.components()
    body, _ = c_pipe.merge_satellites(T, body_orig, c_rb.ss_chains(T), 20)
    P = c_rb.Problem(T, body)
    ring = {bb for bb in c_pipe.intra_far_flag(T, body_orig, 6.0, 3, body) if P.nb[bb] >= 300}
    n_big = int((P.nb >= 300).sum())
    n_inter_links = len(P.bond_idx) + len(P.links_all)

    # Auto-detect structural regime directly from S0 GSD!
    if rb_flag == "off":
        regime = "route_d"
    elif (len(ring) >= 5) or (P.K == 1 and len(ring) == 1):
        regime = "surface_of_revolution"
    elif rb_flag == "on" or (n_big >= 2 and (n_inter_links > 0 or int(T.bfar.sum()) > 0)) or (len(ring) >= 1) or (int(T.bfar.sum()) >= 15 and P.K >= 2):
        regime = "multi_rb"
    else:
        # Single domain: check if Euler-Bernoulli curved 3D bundle
        X_eb, pred_bend = try_euler_bernoulli(s0_path, T)
        if X_eb is not None:
            regime = "euler_bernoulli"
        else:
            regime = "route_d"

    nn_ms = 0.0
    pick = 0
    k_final = P.K
    chained_routed = False

    if regime == "surface_of_revolution":
        X = surface_of_revolution_pose(T, body, P)
        c_rb.write_gsd(T, X, str(posed_p))
    elif regime == "euler_bernoulli":
        c_rb.write_gsd(T, X_eb, str(posed_p))
    elif regime == "multi_rb":
        r_fake = {"s0_gsd": str(s0_path), "stem": stem, "lattice": lattice}
        track = "geometric" if mode == "geometric" else "neural"
        meta = comb_mod.pose_combined(r_fake, posed_p, track=track,
                                      agy_model=models["agy"], cld_model=models["cld"])
        nn_ms = float(meta.get("nn_infer_ms", 0.0))
        pick = int(meta.get("pick", 0))
        k_final = int(meta.get("n_bodies", P.K))
        # Pre-folded brick guard: if RB stage moved beads < 1.5 nm RMS from S0 AND did not chunk/roll,
        # chain through Route D deformation GNN + Laplacian so pre-folded bricks keep 5-7 A accuracy!
        if mode != "geometric" and k_final == P.K and len(ring) == 0:
            with gsd.hoomd.open(str(posed_p), "r") as tr:
                xp = np.asarray(tr[-1].particles.position, dtype=np.float64)
            # Kabsch-free centered RMS disp (or centered shift)
            disp = np.linalg.norm((xp - xp.mean(0)) - (T.pos - T.pos.mean(0)), axis=1)
            rms_disp = float(np.sqrt(np.mean(disp ** 2)))
            if rms_disp < 1.5 and models["routed"] is not None:
                rd_ms = run_routed_gnn(posed_p, posed_p, lattice, models["routed"], models["routed_cfg"], models["dev"])
                nn_ms = round(nn_ms + rd_ms, 2)
                chained_routed = True
    else:
        # Route D (or geometric / 2D twist-corrected sheet OOD guard -> direct C99 FIRE)
        if mode == "geometric" or models["routed"] is None or is_2d_tc_sheet(s0_path, T):
            c_rb.write_gsd(T, T.pos, str(posed_p))
        else:
            nn_ms = run_routed_gnn(s0_path, posed_p, lattice, models["routed"], models["routed_cfg"], models["dev"])

    pose_sec = round(time.perf_counter() - t_start, 3)

    # Frozen 10k C99 CPU FIRE
    fire_sec, qc, ok = run_fire(posed_p, lattice, s3_p, steps=10000, threads=fire_threads)
    rescued = ""

    # Automatic physical QC gate & cheap local rescue!
    if (not ok) or (qc["crushed"] > 0) or (qc["stretched"] > 0):
        # Rescue 1: +10k C99 FIRE continuation from s3_p
        tmp_r = out_dir / "s3_fire" / f"{stem}_rescue1.gsd"
        f2, qc2, ok2 = run_fire(s3_p, lattice, tmp_r, steps=10000, threads=fire_threads)
        fire_sec = round(fire_sec + f2, 3)
        if ok2 and (qc2["crushed"] + qc2["stretched"] < qc["crushed"] + qc["stretched"] or not ok):
            os.replace(tmp_r, s3_p); qc, ok = qc2, ok2; rescued = "fire+10k"
        elif tmp_r.exists():
            tmp_r.unlink()

    if ((not ok) or (qc["crushed"] > 0) or (qc["stretched"] > 0)) and regime == "route_d":
        # Rescue 2 for Route D: if S2 Laplacian introduced a local crush (e.g. StarTC48), retry 10k FIRE directly from S0!
        tmp_r2 = out_dir / "s3_fire" / f"{stem}_rescue2.gsd"
        f3, qc3, ok3 = run_fire(s0_path, lattice, tmp_r2, steps=10000, threads=fire_threads)
        fire_sec = round(fire_sec + f3, 3)
        if ok3 and (qc3["crushed"] + qc3["stretched"] < qc["crushed"] + qc["stretched"] or not ok):
            os.replace(tmp_r2, s3_p); qc, ok = qc3, ok3; rescued = "s0_fire10k"
        elif tmp_r2.exists():
            tmp_r2.unlink()

    qc_pass = bool(ok and qc["crushed"] == 0 and qc["stretched"] == 0)
    needs_physics_fallback = (mode == "auto") and (not qc_pass)

    return {
        "stem": stem,
        "regime": regime,
        "chained_routed": chained_routed,
        "n_bodies_s0": P.K,
        "n_bodies_final": k_final,
        "pick": pick,
        "nn_infer_ms": round(nn_ms, 2),
        "pose_sec": pose_sec,
        "fire_sec": fire_sec,
        "total_sec": round(pose_sec + fire_sec, 2),
        "s3_crushed": qc["crushed"],
        "s3_stretched": qc["stretched"],
        "s3_min_bond": qc["min_bond"],
        "s3_max_bond": qc["max_bond"],
        "qc_pass": qc_pass,
        "rescued": rescued,
        "fallback_to_uc3b": needs_physics_fallback,
        "posed_gsd": str(posed_p),
        "s3_gsd": str(s3_p),
    }


def _torch_load_ckpt(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_models(mode: str, agy_ckpt: Path, cld_ckpt: Path, agy_ckpt2: Path | None = None):
    dev = c_rb.DEV
    # GPU/CPU autograd warmup
    x = torch.eye(3, dtype=c_rb.DT, device=dev)[None].requires_grad_(True)
    torch.matrix_exp(x).sum().backward()
    models = {"agy": None, "agy2": None, "cld": None, "routed": None, "routed_cfg": None, "dev": dev}
    if mode in ("auto", "neural"):
        ck_a = _torch_load_ckpt(agy_ckpt, map_location=dev)
        d_node = ck_a.get("d_node", 64); d_pair = ck_a.get("d_pair", 48); n_layers = ck_a.get("n_layers", 4)
        agy_m = rb_poser_mod.RBPoser(d_node=d_node, d_pair=d_pair, n_layers=n_layers).to(dev)
        agy_m.load_state_dict(ck_a["model"]); agy_m.eval()
        ck_c = _torch_load_ckpt(cld_ckpt, map_location=dev)
        cld_m = c_nn.RBFlowNet(hid=ck_c["hid"]).to(dev)
        cld_m.load_state_dict(ck_c["state"]); cld_m.eval()
        rd_m, rd_vocab, rd_payload = load_checkpoint(ROUTED_CKPT, device=dev)
        rd_m.eval()
        axis_strides = tuple(int(v) for v in rd_payload.get("axis_strides", (2, 4, 8, 16)))
        agy_m2 = None
        if agy_ckpt2 is not None and agy_ckpt2.exists():
            ck2 = _torch_load_ckpt(agy_ckpt2, map_location=dev)
            agy_m2 = rb_poser_mod.RBPoser(d_node=ck2.get("d_node", 96), d_pair=ck2.get("d_pair", 64), n_layers=ck2.get("n_layers", 5)).to(dev)
            agy_m2.load_state_dict(ck2["model"]); agy_m2.eval()
            print(f"Loaded Ensemble RBPoser-Phys: {agy_ckpt2.name} ({ck2.get('n_params', 0):,}p)", flush=True)
        models.update({"agy": agy_m, "agy2": agy_m2, "cld": cld_m, "routed": rd_m, "routed_cfg": (rd_vocab, axis_strides)})
        np_a = ck_a.get("n_params", 0); h_c = ck_c["hid"]; print(f"Loaded Unified nUC3B models: RBPoser({np_a:,}p) + RBFlowNet(h={h_c}) + RouteD-GNN", flush=True)
    return models


def main():
    ap = argparse.ArgumentParser(description="Unified UC3B Fast Predictor (nUC3B / gUC3B)")
    ap.add_argument("--mode", choices=["auto", "neural", "geometric"], default="auto")
    ap.add_argument("--rb", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--s0-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default="", help="Comma-separated figure_index filter")
    ap.add_argument("--agy-ckpt", default=str(DEFAULT_AGY_CKPT))
    ap.add_argument("--agy-ckpt2", default="")
    ap.add_argument("--cld-ckpt", default=str(DEFAULT_CLD_CKPT))
    ap.add_argument("--fire-threads", type=int, default=8)
    ap.add_argument("--fire-workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "posed").mkdir(parents=True, exist_ok=True)
    (out_dir / "s3_fire").mkdir(parents=True, exist_ok=True)
    models = load_models(args.mode, Path(args.agy_ckpt), Path(args.cld_ckpt), Path(args.agy_ckpt2) if args.agy_ckpt2 else None)

    rows = list(csv.DictReader(Path(args.manifest).open(), delimiter="\t"))
    if args.only:
        want = set(args.only.split(","))
        rows = [r for r in rows if r["figure_index"] in want]

    print(f"=== UNIFIED UC3B ({args.mode.upper()}, rb={args.rb}) on {len(rows)} designs (fire_workers={args.fire_workers}) ===", flush=True)
    staged = []
    t_stageA = time.perf_counter()
    for r in rows:
        stem = Path(r["filename"]).stem
        s0_p = Path(args.s0_dir) / f"{stem}.gsd"
        posed_p = out_dir / "posed" / f"{stem}.gsd"
        t_start = time.perf_counter()
        T = c_topo.Topo(str(s0_p))
        body_orig = T.components()
        body, _ = c_pipe.merge_satellites(T, body_orig, c_rb.ss_chains(T), 20)
        P = c_rb.Problem(T, body)
        ring = {bb for bb in c_pipe.intra_far_flag(T, body_orig, 6.0, 3, body) if P.nb[bb] >= 300}
        n_big = int((P.nb >= 300).sum())
        n_inter_links = len(P.bond_idx) + len(P.links_all)
        if args.rb == "off":
            regime = "route_d"
        elif (len(ring) >= 5) or (P.K == 1 and len(ring) == 1):
            regime = "surface_of_revolution"
        elif args.rb == "on" or (n_big >= 2 and (n_inter_links > 0 or int(T.bfar.sum()) > 0)) or (len(ring) >= 1) or (int(T.bfar.sum()) >= 15 and P.K >= 2):
            regime = "multi_rb"
        else:
            X_eb, _ = try_euler_bernoulli(s0_p, T)
            regime = "euler_bernoulli" if X_eb is not None else "route_d"

        nn_ms = 0.0; pick = 0; k_final = P.K; chained_routed = False
        if regime == "surface_of_revolution":
            X = surface_of_revolution_pose(T, body, P)
            c_rb.write_gsd(T, X, str(posed_p))
        elif regime == "euler_bernoulli":
            c_rb.write_gsd(T, X_eb, str(posed_p))
        elif regime == "multi_rb":
            r_fake = {"s0_gsd": str(s0_p), "stem": stem, "lattice": r["lattice"]}
            track = "geometric" if args.mode == "geometric" else "neural"
            meta = comb_mod.pose_combined(r_fake, posed_p, track=track, agy_model=models["agy"], cld_model=models["cld"], agy_model2=models["agy2"])
            nn_ms = float(meta.get("nn_infer_ms", 0.0)); pick = int(meta.get("pick", 0)); k_final = int(meta.get("n_bodies", P.K))
            if args.mode != "geometric" and k_final == P.K and len(ring) == 0:
                with gsd.hoomd.open(str(posed_p), "r") as tr:
                    xp = np.asarray(tr[-1].particles.position, dtype=np.float64)
                rms_disp = float(np.sqrt(np.mean(np.sum(((xp - xp.mean(0)) - (T.pos - T.pos.mean(0))) ** 2, axis=1))))
                if rms_disp < 1.5 and models["routed"] is not None:
                    nn_ms = round(nn_ms + run_routed_gnn(posed_p, posed_p, r["lattice"], models["routed"], models["routed_cfg"], models["dev"]), 2)
                    chained_routed = True
        else:
            if args.mode == "geometric" or models["routed"] is None or is_2d_tc_sheet(s0_p, T):
                c_rb.write_gsd(T, T.pos, str(posed_p))
            else:
                nn_ms = run_routed_gnn(s0_p, posed_p, r["lattice"], models["routed"], models["routed_cfg"], models["dev"])
        pose_sec = round(time.perf_counter() - t_start, 3)
        staged.append((r, stem, s0_p, posed_p, regime, chained_routed, P.K, k_final, pick, nn_ms, pose_sec))
        fi, dn = r["figure_index"], r["design_name"]
        print(f"  [POSE {fi}] {dn:24s} | {regime:21s} | K={P.K:2d}->{k_final:4d} | pose={pose_sec:5.2f}s", flush=True)
    print(f"Stage A (all {len(staged)} poses) finished in {time.perf_counter()-t_stageA:.1f}s. Running parallel C99 FIRE...", flush=True)

    def _fire_and_qc(item):
        r, stem, s0_p, posed_p, regime, chained_routed, k0, kf, pick, nn_ms, pose_sec = item
        s3_p = out_dir / "s3_fire" / f"{stem}.gsd"
        fire_sec, qc, ok = run_fire(posed_p, r["lattice"], s3_p, steps=10000, threads=args.fire_threads)
        rescued = ""
        if (not ok) or (qc["crushed"] > 0) or (qc["stretched"] > 0):
            tmp_r = out_dir / "s3_fire" / f"{stem}_rescue1.gsd"
            f2, qc2, ok2 = run_fire(s3_p, r["lattice"], tmp_r, steps=10000, threads=args.fire_threads)
            fire_sec = round(fire_sec + f2, 3)
            if ok2 and (qc2["crushed"] + qc2["stretched"] < qc["crushed"] + qc["stretched"] or not ok):
                os.replace(tmp_r, s3_p); qc, ok = qc2, ok2; rescued = "fire+10k"
            elif tmp_r.exists():
                tmp_r.unlink()
        if ((not ok) or (qc["crushed"] > 0) or (qc["stretched"] > 0)) and regime == "route_d":
            tmp_r2 = out_dir / "s3_fire" / f"{stem}_rescue2.gsd"
            f3, qc3, ok3 = run_fire(s0_p, r["lattice"], tmp_r2, steps=10000, threads=args.fire_threads)
            fire_sec = round(fire_sec + f3, 3)
            if ok3 and (qc3["crushed"] + qc3["stretched"] < qc["crushed"] + qc["stretched"] or not ok):
                os.replace(tmp_r2, s3_p); qc, ok = qc3, ok3; rescued = "s0_fire10k"
            elif tmp_r2.exists():
                tmp_r2.unlink()
        qc_pass = bool(ok and qc["crushed"] == 0 and qc["stretched"] == 0)
        return {
            "figure_index": r["figure_index"], "id": r["id"], "design_name": r["design_name"],
            "design_class": r["design_class"], "lattice": r["lattice"], "stem": stem,
            "regime": regime, "chained_routed": chained_routed, "n_bodies_s0": k0, "n_bodies_final": kf,
            "pick": pick, "nn_infer_ms": round(nn_ms, 2), "pose_sec": pose_sec, "fire_sec": fire_sec,
            "total_sec": round(pose_sec + fire_sec, 2), "s3_crushed": qc["crushed"],
            "s3_stretched": qc["stretched"], "s3_min_bond": qc["min_bond"], "s3_max_bond": qc["max_bond"],
            "qc_pass": qc_pass, "rescued": rescued,
            "fallback_to_uc3b": (args.mode == "auto") and (not qc_pass),
        }

    out_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.fire_workers) as ex:
        for rec in ex.map(_fire_and_qc, staged):
            out_rows.append(rec)
    axes = {}
    for rec in out_rows:
        s3_p = out_dir / "s3_fire" / f"{rec['stem']}.gsd"
        if s3_p.exists():
            axes[rec["id"]] = {"figure_index": rec["figure_index"], "stem": rec["stem"], "runs": extract_helix_runs(s3_p)}

    out_tsv = out_dir / f"unified_{args.mode}_summary.tsv"
    with out_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(out_rows)
    (out_dir / f"unified_{args.mode}_axes.json").write_text(json.dumps(axes))
    n_pass = sum(1 for x in out_rows if x["qc_pass"])
    med_t = float(np.median([x["total_sec"] for x in out_rows]))
    print(f"DONE {args.mode}: QC_PASS={n_pass}/{len(out_rows)} | med_total={med_t:.1f}s -> {out_tsv}", flush=True)


if __name__ == "__main__":
    main()
