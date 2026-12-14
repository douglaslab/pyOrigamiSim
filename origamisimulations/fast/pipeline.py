"""Per-design posing pipeline shared by both tracks."""
import numpy as np, torch, time, copy
from topo import Topo
import rbpose
from rbpose import Problem, solve, assemble, write_gsd, bond_qc, chunk_bodies, link_residuals, skin_weights, DEV, DT

OPT = dict(sat=20, mg_starts=1, starts=12, starts_kmax=64, resid_flag=1.2, intra_flag=6.0, intra_min=3, tiny=60, chunk_min=300, mg_resid=8.0, Lc=5.5, chunk_steps=400, chunk_huber=3.0, chunk_polish=150, chunk_steric_from=0.2, mg_steps=250, mg_polish=60)


NN = {}
NN_CKPT = 'neural/rbflownet.pt'


def warmup(track):
    x = torch.eye(3, dtype=DT, device=DEV)[None].requires_grad_(True)
    torch.matrix_exp(x).sum().backward()
    if track == 'neural':
        import nnpose
        try:
            ck = torch.load(NN_CKPT, map_location=DEV, weights_only=False)
        except TypeError:
            ck = torch.load(NN_CKPT, map_location=DEV)
        m = nnpose.RBFlowNet(hid=ck['hid']).to(DEV); m.load_state_dict(ck['state']); m.eval(); NN['model'] = m
        # warm the CUDA kernels with a dummy graph
        rng = np.random.default_rng(0); g = nnpose.synth_graph(rng)
        gb = nnpose.batch_graphs([g], DEV)
        with torch.no_grad(): m(gb, torch.as_tensor(g['t0'], dtype=torch.float32, device=DEV), torch.as_tensor(g['R0'], dtype=torch.float32, device=DEV), steps=2)


def random_starts(P, S, seed=0):
    """S start poses (S,K,3),(S,K,3,3): start 0 is the s0 layout, the others rotate every body about its centroid."""
    gen = torch.Generator(device='cpu').manual_seed(seed)
    t = P.t0[None].repeat(S, 1, 1).clone()
    w = torch.randn(S, P.K, 3, generator=gen, dtype=DT)
    w = w / w.norm(dim=-1, keepdim=True)
    ang = torch.rand(S, P.K, 1, generator=gen, dtype=DT) * torch.linspace(0, np.pi, S, dtype=DT)[:, None, None]
    R = rbpose.rot_exp((w * ang).to(DEV))
    return t, R


def neural_pose(P, steps=48, S=1):
    """RBFlowNet inference on the rigid-level constraint graph from S start poses (batched as S graph copies).
    Returns t (S,K,3), R (S,K,3,3) float64, inference ms, constraint energies before/after (S,)."""
    import nnpose
    g = nnpose.graph_from_problem(P); gb = nnpose.batch_graphs([g] * S, DEV)
    t0_, R0_ = random_starts(P, S)
    t = t0_.reshape(-1, 3).float(); R = R0_.reshape(-1, 3, 3).float()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        E0, _ = nnpose.energy(gb, t, R)
        t, R, _ = NN['model'](gb, t, R, steps=steps)
        E1, _ = nnpose.energy(gb, t, R)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.time() - t0) * 1e3
    U, _, Vh = torch.linalg.svd(R.double()); R = U @ Vh
    return t.double().reshape(S, P.K, 3), R.reshape(S, P.K, 3, 3), ms, E0.cpu().numpy(), E1.cpu().numpy()


def pick(E, tol=0.02):
    """Lowest-energy start; the s0-initialised start (index 0) wins ties within tol."""
    E = E.cpu().numpy(); b = int(np.argmin(E))
    if E[0] <= E[b] * (1 + tol) + 1e-3: b = 0
    return b


def intra_far_flag(T, body, thr=1.0, nmin=3, body_new=None):
    bg = T.bg
    bmap = body if body_new is None else body_new
    m = T.bfar & (body[bg[:, 0]] >= 0) & (body[bg[:, 0]] == body[bg[:, 1]]) & (T.bd0 > 0.68 + thr)
    if not m.any():
        return set()
    # Require genuine axial wrap-around along the body principal axis (filters out
    # transverse crossovers across wide 8HB/10HB bundles where |d_axial| ~= 0).
    dv = np.abs(T.pos[bg[:, 0]] - T.pos[bg[:, 1]])
    out = set()
    for bb in np.unique(bmap[bg[m, 0]]):
        if bb < 0:
            continue
        idx = np.where(bmap == bb)[0]
        span = T.pos[idx].max(0) - T.pos[idx].min(0)
        ax = int(np.argmax(span))
        if span[ax] < 10.0:
            continue
        mb = m & (bmap[bg[:, 0]] == bb) & (dv[:, ax] > max(10.0, 0.5 * span[ax]))
        if int(mb.sum()) >= nmin:
            out.add(int(bb))
    return out


def merge_satellites(T, body, chains, tiny=20):
    """Tiny duplex fragments (<tiny beads) whose every link goes to one single body ride rigidly with that body."""
    K = body.max() + 1; nb = np.bincount(body[body >= 0], minlength=K)
    partners = [set() for _ in range(K)]
    bg = T.bg; a, b = body[bg[:, 0]], body[bg[:, 1]]
    m = (a >= 0) & (b >= 0) & (a != b)
    for x, y in zip(a[m], b[m]): partners[x].add(y); partners[y].add(x)
    for c in chains:
        bs = {int(body[d]) for _, d in c['anchors']}
        for x in bs: partners[x] |= (bs - {x})
    out = body.copy(); merged = 0
    for k in range(K):
        if 0 < nb[k] < tiny and len(partners[k]) == 1:
            tgt = next(iter(partners[k]))
            if nb[tgt] >= tiny: out[body == k] = tgt; merged += 1
    if merged:
        _, inv = np.unique(out[out >= 0], return_inverse=True); out[out >= 0] = inv
    return out, merged


def map_chunks(body_new, body_old, Knew):
    """For each new chunk, the old chunk holding most of its beads."""
    ds = (body_new >= 0) & (body_old >= 0)
    pair = np.unique(np.stack([body_new[ds], body_old[ds]], 1), axis=0, return_counts=True)
    par = np.zeros(Knew, int); best = np.zeros(Knew)
    for (c2, c1), n in zip(*pair):
        if n > best[c2]: best[c2] = n; par[c2] = c1
    return par


def chunk_solve(T, body, flagged, P, t, R, o, multigrid=True, lr0=1.0, intra_only=False):
    """Split flagged bodies into axial chunks (coarse-to-fine if multigrid) and minimise from poses (t, R) of problem P."""
    axis = rbpose.helix_axis(T); s_ax = T.pos @ axis
    Lmax = max(np.ptp(s_ax[body == b]) for b in flagged)
    Ls = []; L = Lmax / 2.0
    while L > o['Lc'] * 1.3: Ls.append(L); L /= 2.0
    Ls.append(o['Lc'])
    if not multigrid: Ls = [o['Lc']]
    prev_body, Pp = body, P; nat = None; parent = np.arange(P.K); nlev = 0
    for li, L in enumerate(Ls):
        body2, parent, series = chunk_bodies(T, body, flagged, Lc=L)
        if body2.max() == prev_body.max() and li < len(Ls) - 1: continue
        T2 = copy.copy(T); nat = None
        if o.get('natural', True):
            T2.pos, nat = rbpose.natural_reference(T, body2, parent)
            T2.bd0 = np.linalg.norm(T2.pos[T.bg[:, 0]] - T2.pos[T.bg[:, 1]], axis=1)
        P2 = Problem(T2, body2, series=series, bd0_orig=T.bd0, opts=dict(asym=o.get('asym', True)), intra_parent=parent if intra_only else None)
        par = map_chunks(body2, prev_body, P2.K)
        part = torch.as_tensor(par, device=DEV)
        R2 = R[:, part]; dc = torch.as_tensor(P2.cent - Pp.cent[par], dtype=DT, device=DEV)
        t2 = torch.einsum('skij,kj->ski', R2, dc) + t[:, part]
        last = li == len(Ls) - 1
        t, R, E = solve(P2, t2, R2, lr0=lr0, steric_from=o['chunk_steric_from'], steps=o['chunk_steps'] if last else o['mg_steps'], huber=o['chunk_huber'], polish=o['chunk_polish'] if last else o['mg_polish'])
        lr0 = max(0.15, lr0 * 0.6); prev_body, Pp = body2, P2; nlev += 1
    return Pp, t, R, prev_body, parent, nat, nlev


def pose_design(row, out_path, track='classical', opt=None):
    o = dict(OPT); o.update(opt or {})
    T = Topo(row['s0_gsd'])
    body = T.components()
    if track == 'raw':
        write_gsd(T, T.pos.copy(), out_path); return dict(n_bodies=int(body.max()) + 1)
    body_orig = body
    body, nmerged = merge_satellites(T, body, rbpose.ss_chains(T), o['sat'])
    P = Problem(T, body)
    meta = dict(n_bodies=P.K)
    if (P.nb >= o['sat']).sum() <= 1 or (P.nB + P.nS + P.nA == 0 and not intra_far_flag(T, body_orig, o['intra_flag'], o['intra_min'], body)):
        X = T.pos.copy(); meta['msg'] = 'single domain / no inter-body terms; s0 kept'; meta['nn_infer_ms'] = 0.0
        write_gsd(T, X, out_path); return meta
    S = o['starts'] if P.K <= o['starts_kmax'] else 1
    if track == 'neural':
        t, R, ms, E0n, E1n = neural_pose(P, o.get('nn_steps', 48), S)
        if o.get('nn_project', True):
            t, R = rbpose.lbfgs(P, t, R, iters=o.get('nn_polish', 150))
        E = P.energy(P.points(t, R), P.steric_pairs(P.points(t, R), 0.5)).detach()
        b = pick(E); meta['nn_infer_ms'] = ms; meta['nn_E0'] = float(E0n[b]); meta['nn_E1'] = float(E1n[b]); meta['nn_Eproj'] = float(E[b])
    else:
        t0_, R0_ = random_starts(P, S)
        t, R, E = solve(P, t0_, R0_)
        b = pick(E)
    meta['starts_E'] = np.round(E.cpu().numpy(), 2).tolist(); meta['pick'] = b
    t, R = t[b:b + 1].contiguous(), R[b:b + 1].contiguous()
    # bodies that cannot satisfy their links rigidly -> axial chunks, re-solve from the rigid solution
    bi, bj, res = link_residuals(P, t, R)
    flagged = intra_far_flag(T, body_orig, o['intra_flag'], o['intra_min'], body)
    big = P.nb >= o['tiny']
    bad = (res > o['resid_flag']) & big[body[bi]] & big[body[bj]]
    flagged |= set(body[bi[bad]].tolist()) | set(body[bj[bad]].tolist())
    flagged = {b for b in flagged if P.nb[b] >= o['chunk_min']}
    resmax = float(res[bad].max()) if bad.any() else 0.0
    msg = ''; skin = None; pref = None
    ring = intra_far_flag(T, body_orig, o['intra_flag'], o['intra_min'], body)
    ring = {b for b in ring if P.nb[b] >= o['chunk_min']}
    rolled = False; Erig = float(E[b])
    if ring and o.get('hier', True):
        # --- stage A: roll every self-closing (ring-like) body analytically into a circle (chunk chain on a circle)
        bodyA, parA, seriesA = chunk_bodies(T, body, ring, Lc=o['Lc'])
        TA = copy.copy(T); TA.pos, natA = rbpose.natural_reference(T, bodyA, parA)
        TA.bd0 = np.linalg.norm(TA.pos[T.bg[:, 0]] - TA.pos[T.bg[:, 1]], axis=1)
        PA = Problem(TA, bodyA, series=seriesA, bd0_orig=T.bd0, intra_parent=parA)
        tA_np = PA.cent.copy(); RA_np = np.tile(np.eye(3), (PA.K, 1, 1))
        axis = rbpose.helix_axis(T); s_ax = T.pos @ axis
        proj = np.eye(3) - np.outer(axis, axis)
        bg = T.bg; la, lb = body[bg[:, 0]], body[bg[:, 1]]
        for rb_ in ring:
            mb = (body == rb_) & T.isbase
            cen = T.pos[mb].mean(0); lo_, hi_ = s_ax[mb].min(), s_ax[mb].max()
            Ltot = hi_ - lo_ + 0.34; rad = Ltot / (2 * np.pi); smid = 0.5 * (lo_ + hi_)
            # bend direction: perpendicular to the helix axis and to the in-sheet direction towards linked neighbour bodies
            nb_ = np.unique(np.concatenate([lb[(la == rb_) & (lb >= 0) & (lb != rb_)], la[(lb == rb_) & (la >= 0) & (la != rb_)]]))
            offs = np.array([proj @ (T.pos[(body == q) & T.isbase].mean(0) - cen) for q in nb_]) if len(nb_) else np.zeros((0, 3))
            if len(offs) and np.linalg.norm(offs, axis=1).max() > 1.0:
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
        tA = torch.as_tensor(tA_np, dtype=DT, device=DEV)[None]; RA = torch.as_tensor(RA_np, dtype=DT, device=DEV)[None]
        tA, RA = rbpose.lbfgs(PA, tA, RA, iters=90, w_st=0.0)
        nlev = 1
        skA = skin_weights(T, bodyA, parA)
        XA = assemble(PA, tA[0].cpu().numpy(), RA[0].cpu().numpy(), skin=skA, pref=rbpose.partner_reference(PA.T, skA, natA))
        # --- stage B: rigid multi-start assembly of the pre-shaped bodies
        T3 = copy.copy(T); T3.pos = XA
        P3 = Problem(T3, body, bd0_orig=T.bd0)
        S3 = o['starts'] if P3.K <= o['starts_kmax'] else 1
        t0_, R0_ = random_starts(P3, S3)
        if track == 'neural':
            t3, R3, ms3, _, _ = neural_pose(P3, o.get('nn_steps', 48), S3); meta['nn_infer_ms'] = meta.get('nn_infer_ms', 0) + ms3
            t3, R3 = rbpose.lbfgs(P3, t3, R3, iters=o.get('nn_polish', 150))
            E3 = P3.energy(P3.points(t3, R3), P3.steric_pairs(P3.points(t3, R3), 0.5)).detach()
        else:
            t3, R3, E3 = solve(P3, t0_, R0_)
        b3 = pick(E3); t3, R3 = t3[b3:b3 + 1], R3[b3:b3 + 1]
        # keep the rolled rings only if they make the rigid assembly easier than the flat s0 bodies did
        rolled = float(E3[b3]) < Erig
        if not rolled: msg = 'ring roll rejected (E %.1f >= %.1f) | ' % (float(E3[b3]), Erig)
    if rolled:
        bi, bj, res = link_residuals(P3, t3, R3)
        big = P3.nb >= o['tiny']
        bad = (res > o['resid_flag']) & big[body[bi]] & big[body[bj]]
        flagged = set(ring) | {b for b in (set(body[bi[bad]].tolist()) | set(body[bj[bad]].tolist())) if P3.nb[b] >= o['chunk_min']}
        # --- stage C: all terms on, chunk poses = (stage B rigid) o (stage A shape)
        body2, parent, series = chunk_bodies(T, body, flagged, Lc=o['Lc'])
        T2 = copy.copy(T); T2.pos, nat = rbpose.natural_reference(T, body2, parent)
        T2.bd0 = np.linalg.norm(T2.pos[T.bg[:, 0]] - T2.pos[T.bg[:, 1]], axis=1)
        P2 = Problem(T2, body2, series=series, bd0_orig=T.bd0, opts=dict(asym=o.get('asym', True)))
        parA_of = map_chunks(body2, bodyA, P2.K)
        pt = torch.as_tensor(parent, device=DEV); pa_ = torch.as_tensor(parA_of, device=DEV)
        RAc = RA[:, pa_]; dcA = torch.as_tensor(P2.cent - PA.cent[parA_of], dtype=DT, device=DEV)
        tAc = torch.einsum('skij,kj->ski', RAc, dcA) + tA[:, pa_]
        R = R3[:, pt] @ RAc
        t = torch.einsum('skij,skj->ski', R3[:, pt], tAc - torch.as_tensor(P3.cent[parent], dtype=DT, device=DEV)[None]) + t3[:, pt]
        t, R, E = solve(P2, t, R, lr0=0.3, steric_from=0.0, steps=o['chunk_steps'], huber=o['chunk_huber'], polish=o['chunk_polish'])
        P = P2; meta['n_bodies'] = P.K
        eA = [float(x[0]) for x in PA.energy(PA.points(tA, RA), None, parts=True)]
        msg = 'ring bodies %d rolled (closure E bond %.2f ang %.2f) -> rigid assembly E=%s pick %d -> K=%d | ' % (len(ring), eA[0], eA[2], np.round(E3.cpu().numpy(), 1).tolist()[:6], b3, P.K)
        skin = skin_weights(T, body2, parent); pref = rbpose.partner_reference(P.T, skin, nat)
    elif flagged:
        P, t, R, body2, parent, nat, nlev = chunk_solve(T, body, flagged, P, t, R, o, multigrid=(resmax >= o['mg_resid']), lr0=float(np.clip(max(resmax, 6.0) / 40.0, 0.1, 3.0)))
        msg += 'chunked %d bodies -> K=%d (%d levels) | ' % (len(flagged), P.K, nlev)
        meta['n_bodies'] = P.K
        if o.get('skin', True):
            skin = skin_weights(T, body2, parent); pref = rbpose.partner_reference(P.T, skin, nat)
    X = assemble(P, t[0].cpu().numpy(), R[0].cpu().numpy(), skin=skin, pref=pref)
    eb, es, ea, est = [float(x[0]) for x in P.energy(P.points(t, R), P.steric_pairs(P.points(t, R), 0.5), parts=True)]
    c, s, mx = bond_qc(T, X)
    if track == 'neural': msg = 'NN %.0fms E %.1f->%.2f proj %.2f | ' % (meta['nn_infer_ms'], meta['nn_E0'], meta['nn_E1'], meta['nn_Eproj']) + msg
    msg = 'starts %s pick %d | ' % (meta['starts_E'], meta['pick']) + msg
    meta['msg'] = msg + 'nB=%d nS=%d nA=%d | E bond %.3f slack %.3f ang %.3f steric %.3f | posed crushed=%d stretched=%d max=%.1f' % (P.nB, P.nS, P.nA, eb, es, ea, est, c, s, mx)
    write_gsd(T, X, out_path)
    return meta
