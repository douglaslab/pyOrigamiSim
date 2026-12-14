"""Rigid-body domain poser for UC3B s0 blueprints (original implementation, Claude bake-off entry).

Bodies are rigid groups of dsDNA beads. The poser minimises the *inter-body* part of the UC3B
energy (harmonic bonds + harmonic angles, constants recovered by black-box probing of the frozen
FIRE binary) plus slack springs for ssDNA linkers and a coarse steric term, over SE(3) poses.
"""
import numpy as np, torch, time, gsd.hoomd
from scipy.spatial import cKDTree
from topo import Topo, cc

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DT = torch.float64
SS_BOND = 0.68          # nm per ssDNA backbone bond (probed r0 = 0.6805)
BOND_K = {'p-p-rigid': 1.2, 'p-p-soft': 1.0, 'p-p-cross': 1.0, 'b-b': 1.0, 'p-b': 1.0, 'b-b-cross': 1.0}
ANGLE_K = {'axis-angle': 0.8, 'b-b-p-angle': 1.0, 'p-b-p-angle': 0.2, 'b-b-cross-angle': 1.0,
           'p-p-cross-angle-departure': 0.1, 'p-p-cross-angle-arrival': 0.1}
ANGLE_TH0 = {'axis-angle': 180.0, 'b-b-p-angle': 90.0}


def bond_k(name):
    for k, v in BOND_K.items():
        if name.startswith(k) and (k != 'b-b' or not name.startswith('b-b-cross')):
            return v
    return 1.0


def angle_k(name):
    nick = name.endswith('-nick')
    base = name.replace('-nick', '').replace('-near', '').replace('-far', '')
    k = ANGLE_K.get(base, 0.0)
    if nick:
        k = 0.08 if base == 'axis-angle' else 0.0
    return k, base


# ----------------------------------------------------------------------------- ssDNA chains
def ss_chains(T):
    """Return list of dicts: order (ss phosphate ids in backbone order), anchors [(pos_in_order, ds_bead)]."""
    N = T.N; bg = T.bg
    isP = ~T.isbase
    m = T.ss[bg[:, 0]] & T.ss[bg[:, 1]] & isP[bg[:, 0]] & isP[bg[:, 1]]
    adj = {}
    for a, b in bg[m]:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    ssP = np.where(T.ss & isP)[0]
    for p in ssP: adj.setdefault(p, [])
    seen = set(); chains = []
    for p in ssP:
        if p in seen: continue
        # collect component
        comp = [p]; seen.add(p); st = [p]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); comp.append(v); st.append(v)
        ends = [u for u in comp if len(adj[u]) <= 1]
        s = min(ends) if ends else min(comp)
        order = [s]; prev = -1; cur = s
        while True:
            nx = [v for v in adj[cur] if v != prev and v not in order[:1]]
            nx = [v for v in adj[cur] if v != prev]
            if not nx or nx[0] == s: break
            prev, cur = cur, nx[0]; order.append(cur)
            if len(order) > len(comp): break
        chains.append(dict(order=np.array(order), anchors=[]))
    where = {}
    for ci, c in enumerate(chains):
        for k, p in enumerate(c['order']): where[p] = (ci, k)
    ma = (T.ss[bg[:, 0]] ^ T.ss[bg[:, 1]])
    for a, b in bg[ma]:
        if T.ss[b]: a, b = b, a      # a is ss, b is ds
        if a in where:
            ci, k = where[a]; chains[ci]['anchors'].append((k, int(b)))
    for c in chains: c['anchors'].sort()
    # ss base bead of each ss phosphate
    return chains


# ----------------------------------------------------------------------------- problem assembly
class Problem:
    def __init__(self, T, body, opts=None, series=None, bd0_orig=None, intra_parent=None):
        """body: (N,) int body id for ds beads (>=0); ss beads ignored (assigned here).
        series: optional (N,) per-bead chunk length in bp used to soften near terms crossing chunk cuts.
        r0_adj: optional dict bond_index -> rest-length override."""
        o = dict(steric_D=2.0, steric_k=0.3, sphere_stride=6, max_spheres=5000, slack=1.0, small_beads=100, small_r=1.8, asym=True, k_ent=0.01, coil=1.5)
        o.update(opts or {}); self.o = o
        self.T = T; N = T.N
        self.bd0_orig = T.bd0 if bd0_orig is None else bd0_orig
        body = body.copy(); body[T.ss] = -1
        self.K = K = int(body.max()) + 1
        self.chains = ss_chains(T)
        # ss beads that ride rigidly on a body / are interpolated
        self.ss_body = np.full(N, -1)
        pb = T.bg[(T.bname == 'p-b')]
        self.base_of_P = {}
        for a, b in pb:
            if T.isbase[a]: a, b = b, a
            self.base_of_P[int(a)] = int(b)
        links = []      # (dsA, dsB, contour)
        for c in self.chains:
            an = c['anchors']; order = c['order']
            if len(an) == 0:
                continue
            # tails and single-anchor chains ride with the nearest anchor's body
            ks = np.array([k for k, _ in an])
            for idx, p in enumerate(order):
                j = np.argmin(np.abs(ks - idx))
                self.ss_body[p] = body[an[j][1]]
                if int(p) in self.base_of_P: self.ss_body[self.base_of_P[int(p)]] = self.ss_body[p]
            for (k1, a1), (k2, a2) in zip(an[:-1], an[1:]):
                nb = (k2 - k1) + 2
                links.append((a1, a2, nb * SS_BOND * o['slack'], SS_BOND * np.sqrt(nb) * o['coil']))
        # free chains (no anchors): ride with nearest body centroid
        self.full_body = body.copy()
        m = self.ss_body >= 0; self.full_body[m] = self.ss_body[m]
        cent = np.stack([T.pos[body == b].mean(0) for b in range(K)])
        free = np.where(self.full_body < 0)[0]
        if len(free):
            self.full_body[free] = cKDTree(cent).query(T.pos[free])[1]
        self.cent = cent
        self.nb = np.bincount(body[body >= 0], minlength=K).astype(float)
        self.rg = np.array([max(1.0, np.sqrt(((T.pos[body == b] - cent[b]) ** 2).sum(1).mean())) for b in range(K)])
        self.body = body
        # ---- inter-body bonds
        bg = T.bg; ba, bb = body[bg[:, 0]], body[bg[:, 1]]
        m = (ba >= 0) & (bb >= 0) & (ba != bb)
        if intra_parent is not None: m &= intra_parent[np.maximum(ba, 0)] == intra_parent[np.maximum(bb, 0)]
        bi = np.where(m)[0]
        nearref = {}
        for nm in ['p-p-rigid-near', 'b-b-near']:
            mm = T.bname == nm
            nearref[nm] = float(np.median(self.bd0_orig[mm])) if mm.any() else (0.655 if nm[0] == 'p' else 0.34)
        B = []
        for i in bi:
            nm = T.bname[i]; k = bond_k(nm)
            if 'far' in nm:
                r0 = nearref['b-b-near'] if nm == 'b-b-far' else (nearref['p-p-rigid-near'] if nm == 'p-p-rigid-far' else SS_BOND)
            else:
                r0 = self.bd0_orig[i]
                if nm in nearref and series is not None: r0 = nearref[nm]
                kc = k if o['asym'] else None
                if series is not None: k = k / max(1.0, 0.5 * (series[bg[i, 0]] + series[bg[i, 1]]))
                B.append((bg[i, 0], bg[i, 1], k, r0, k if kc is None else kc)); continue
            B.append((bg[i, 0], bg[i, 1], k, r0, k))
        self.bond_idx = bi
        # ---- ss linkers as slack springs
        S = [(a, b, L, c) for a, b, L, c in links if body[a] != body[b] and (intra_parent is None or intra_parent[body[a]] == intra_parent[body[b]])]
        self.links_all = links
        # ---- inter-body angles
        ag = T.ag; A = []
        if len(ag):
            fb = body[ag]
            m = (fb >= 0).all(1) & ((fb[:, 0] != fb[:, 1]) | (fb[:, 1] != fb[:, 2]))
            if intra_parent is not None:
                fp = intra_parent[np.maximum(fb, 0)]; m &= (fp[:, 0] == fp[:, 1]) & (fp[:, 1] == fp[:, 2])
            p = T.pos
            for i in np.where(m)[0]:
                nm = T.aname[i]; k, base = angle_k(nm)
                if k <= 0: continue
                if 'far' in nm and base in ANGLE_TH0: th0 = ANGLE_TH0[base]
                else:
                    a = p[ag[i, 0]] - p[ag[i, 1]]; b = p[ag[i, 2]] - p[ag[i, 1]]
                    th0 = np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
                    if 'far' in nm: th0 = {'p-b-p-angle': 120.0}.get(base, th0)
                    if series is not None: k = k / max(1.0, series[ag[i, 1]])
                A.append((ag[i, 0], ag[i, 1], ag[i, 2], k, np.radians(th0)))
        # ---- steric spheres: subsampled ds base beads
        dsb = np.where(T.isbase & ~T.ss)[0]
        stride = max(o['sphere_stride'], int(np.ceil(len(dsb) / o['max_spheres'])))
        sph = []
        for h in range(T.helix.max() + 1):
            idx = np.where(T.helix == h)[0]
            if len(idx) == 0: continue
            if len(idx) <= stride: sph.append(idx[len(idx) // 2]); continue
            off = (len(idx) - 1) % stride // 2
            sph.extend(idx[off::stride])
        sph = np.array(sph)
        self.sph = sph
        # ---- active points
        act = np.unique(np.concatenate([np.array([[x[0], x[1]] for x in B]).reshape(-1), np.array([[x[0], x[1]] for x in S]).reshape(-1),
                                        np.array([[x[0], x[1], x[2]] for x in A]).reshape(-1), sph]).astype(np.int64))
        self.act = act
        lut = np.full(N, -1); lut[act] = np.arange(len(act))
        tt = lambda x, dt=DT: torch.as_tensor(np.asarray(x), dtype=dt, device=DEV)
        self.act_body = torch.as_tensor(body[act], device=DEV)
        self.loc = tt(T.pos[act] - cent[body[act]])
        self.t0 = tt(cent); self.rg_t = tt(self.rg)
        def cols(L, ncol_idx):
            if not len(L): return [torch.zeros(0, dtype=torch.long, device=DEV)] * ncol_idx + [torch.zeros(0, dtype=DT, device=DEV)] * 2
            arr = np.array(L, dtype=float)
            return [torch.as_tensor(lut[arr[:, c].astype(int)], device=DEV) for c in range(ncol_idx)] + [tt(arr[:, c]) for c in range(ncol_idx, arr.shape[1])]
        self.b_i, self.b_j, self.b_k, self.b_r0, self.b_kc = cols(B, 2) if len(B) else (cols(B, 2) + [torch.zeros(0, dtype=DT, device=DEV)])
        self.s_i, self.s_j, self.s_L, self.s_c = cols(S, 2) if len(S) else (torch.zeros(0, dtype=torch.long, device=DEV),) * 2 + (torch.zeros(0, dtype=DT, device=DEV),) * 2
        self.a_i, self.a_j, self.a_l, self.a_k, self.a_th = cols(A, 3)
        self.sph_l = torch.as_tensor(lut[sph], device=DEV)
        self.sph_body = body[sph]
        self.sph_grp = None if intra_parent is None else intra_parent[self.sph_body]
        self.sph_r = np.where(self.nb[self.sph_body] < o['small_beads'], o['small_r'], 0.5 * o['steric_D'])
        # s0 near pairs among spheres get relaxed thresholds (bodies adjacent by construction)
        tree = cKDTree(T.pos[sph]); pr = tree.query_pairs(o['steric_D'] + 1.0, output_type='ndarray')
        self.s0_close = {}
        if len(pr):
            d = np.linalg.norm(T.pos[sph[pr[:, 0]]] - T.pos[sph[pr[:, 1]]], axis=1)
            for (a, b), dd in zip(pr, d):
                if self.sph_body[a] != self.sph_body[b] and (self.sph_grp is None or self.sph_grp[a] == self.sph_grp[b]): self.s0_close[(int(a), int(b))] = dd
        self.nB, self.nS, self.nA = len(B), len(S), len(A)
        self.max_stretch = float(max([abs(np.linalg.norm(T.pos[int(a)] - T.pos[int(b)]) - r) for a, b, _, r, _ in B] +
                                     [np.linalg.norm(T.pos[int(a)] - T.pos[int(b)]) - L for a, b, L, _ in S] + [0.0]))

    # ------------------------------------------------------------------ energy
    def points(self, t, R):
        """t (S,K,3), R (S,K,3,3) -> active point coords (S,P,3)."""
        return torch.einsum('spij,pj->spi', R[:, self.act_body], self.loc) + t[:, self.act_body]

    def energy(self, X, pairs=None, huber=None, w_st=1.0, w_ang=1.0, parts=False):
        """X (S,P,3). Returns (S,) energies (units of k=1000 UC3B energy / nm^2 -> 'kilo-units')."""
        d = (X[:, self.b_i] - X[:, self.b_j]).norm(dim=-1)
        r = d - self.b_r0
        kk = torch.where(r < 0, self.b_kc, self.b_k)
        if huber: eb = kk * huber * huber * (torch.sqrt(1 + (r / huber) ** 2) - 1)
        else: eb = 0.5 * kk * r * r
        eb = eb.sum(1)
        es = torch.zeros_like(eb)
        if self.nS:
            d = (X[:, self.s_i] - X[:, self.s_j]).norm(dim=-1)
            r = torch.relu(d - self.s_L)
            es = (huber * huber * (torch.sqrt(1 + (r / huber) ** 2) - 1) if huber else 0.5 * r * r).sum(1)
            # entropic coil attraction of the ssDNA linker (one-sided, weak)
            es = es + (0.5 * self.o['k_ent'] * torch.relu(d - self.s_c) ** 2).sum(1)
        ea = torch.zeros_like(eb)
        if self.nA and w_ang > 0:
            a = X[:, self.a_i] - X[:, self.a_j]; b = X[:, self.a_l] - X[:, self.a_j]
            cs = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-9)
            c0 = torch.cos(self.a_th); s0 = torch.sin(self.a_th)
            e_lin = torch.where(c0 < 0, 1 + cs, 1 - cs)                      # theta0 ~ 180 / 0
            e_gen = 0.5 * (cs - c0) ** 2 / (s0 ** 2).clamp_min(0.09)
            ea = (self.a_k * torch.where(s0.abs() < 0.3, e_lin, e_gen)).sum(1) * w_ang
        est = torch.zeros_like(eb)
        if pairs is not None and len(pairs[0]) and w_st > 0:
            si, pi, pj, D = pairs
            Xs = X[:, self.sph_l]
            d = (Xs[si, pi] - Xs[si, pj]).norm(dim=-1)
            e = self.o['steric_k'] * torch.relu(D - d) ** 2
            est = torch.zeros_like(eb).index_add_(0, si, e) * w_st
        if parts: return eb, es, ea, est
        return eb + es + ea + est

    def steric_pairs(self, X, margin=2.5):
        """Neighbour pairs between spheres of different bodies; X (S,P,3) tensor."""
        D0 = self.o['steric_D']
        Xg = X[:, self.sph_l].detach(); S_, Pn = Xg.shape[0], Xg.shape[1]
        if S_ * Pn * Pn <= 3e8 and Pn > 1:
            # GPU path: dense distances, thresholds from per-sphere radii and s0-adjacent exemptions
            if not hasattr(self, '_Dmat'):
                r = torch.as_tensor(self.sph_r, dtype=torch.float32, device=DEV)
                Dm = r[:, None] + r[None, :]
                for (a, b), v in self.s0_close.items():
                    Dm[a, b] = min(float(Dm[a, b]), v); Dm[b, a] = Dm[a, b]
                sb = torch.as_tensor(self.sph_body, device=DEV)
                Dm = torch.where(sb[:, None] != sb[None, :], Dm, torch.zeros_like(Dm))
                if self.sph_grp is not None:
                    sg = torch.as_tensor(self.sph_grp, device=DEV); Dm = torch.where(sg[:, None] == sg[None, :], Dm, torch.zeros_like(Dm))
                self._Dmat = torch.triu(Dm, diagonal=1)
            d = torch.cdist(Xg.float(), Xg.float())
            idx = torch.nonzero((d < self._Dmat[None] + margin) & (self._Dmat[None] > 0))
            return idx[:, 0], idx[:, 1], idx[:, 2], self._Dmat[idx[:, 1], idx[:, 2]].to(DT)
        Xs = Xg.cpu().numpy()
        out = [[], [], [], []]
        for s in range(Xs.shape[0]):
            pr = cKDTree(Xs[s]).query_pairs(max(D0, 2 * self.sph_r.max()) + margin, output_type='ndarray')
            if not len(pr): continue
            pr = pr[self.sph_body[pr[:, 0]] != self.sph_body[pr[:, 1]]]
            if self.sph_grp is not None: pr = pr[self.sph_grp[pr[:, 0]] == self.sph_grp[pr[:, 1]]]
            D = self.sph_r[pr[:, 0]] + self.sph_r[pr[:, 1]]
            if self.s0_close:
                for q, (a, b) in enumerate(pr):
                    v = self.s0_close.get((int(a), int(b)))
                    if v is not None: D[q] = min(D[q], v)
            out[0].append(np.full(len(pr), s)); out[1].append(pr[:, 0]); out[2].append(pr[:, 1]); out[3].append(D)
        if not out[0]: return (torch.zeros(0, dtype=torch.long, device=DEV),) * 3 + (torch.zeros(0, dtype=DT, device=DEV),)
        return tuple(torch.as_tensor(np.concatenate(o_), device=DEV) for o_ in out[:3]) + (torch.as_tensor(np.concatenate(out[3]), dtype=DT, device=DEV),)


def skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1), torch.stack([w[..., 2], z, -w[..., 0]], -1), torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def rot_exp(w):
    return torch.matrix_exp(skew(w))


def solve(P, t=None, R=None, steps=500, lr0=None, lr1=0.02, huber=3.0, steric_from=0.35, rebuild=10, polish=150, verbose=False, w_ang=1.0, freeze=None):
    """Adam in (translation, scaled rotation-vector) coordinates, batched over S starts, then L-BFGS polish.
    t (S,K,3), R (S,K,3,3) initial poses (default: s0 pose, S=1). Returns t, R, E (S,)."""
    K = P.K
    if t is None:
        t = P.t0[None].clone(); R = torch.eye(3, dtype=DT, device=DEV).expand(1, K, 3, 3).clone()
    S = t.shape[0]
    if lr0 is None: lr0 = float(np.clip(P.max_stretch / 120.0, 0.15, 3.0))
    rg = P.rg_t[None, :, None]
    m = [torch.zeros_like(t), torch.zeros_like(t)]; v = [torch.zeros_like(t), torch.zeros_like(t)]
    b1, b2 = 0.9, 0.99; pairs = None
    for it in range(steps):
        f = it / max(1, steps - 1)
        lr = lr0 * (lr1 / lr0) ** f
        w_st = 0.0 if f < steric_from else min(1.0, (f - steric_from) / 0.3)
        if w_st > 0 and (pairs is None or it % rebuild == 0):
            pairs = P.steric_pairs(P.points(t, R))
        tt = t.clone().requires_grad_(True); u = torch.zeros_like(t).requires_grad_(True)
        X = P.points(tt, rot_exp(u / rg) @ R)
        E = P.energy(X, pairs, huber=huber, w_st=w_st, w_ang=w_ang)
        g = torch.autograd.grad(E.sum(), [tt, u])
        upd = []
        for q in range(2):
            m[q] = b1 * m[q] + (1 - b1) * g[q]; v[q] = b2 * v[q] + (1 - b2) * g[q] ** 2
            mh = m[q] / (1 - b1 ** (it + 1)); vh = v[q] / (1 - b2 ** (it + 1))
            upd.append(-lr * mh / (vh.sqrt() + 1e-10))
        if freeze is not None: upd[0][:, freeze] = 0; upd[1][:, freeze] = 0
        t = t + upd[0]; R = rot_exp(upd[1] / rg) @ R
        if verbose and it % 100 == 0: print('  it %4d lr %.3f E %s' % (it, lr, np.round(E.detach().cpu().numpy(), 3)))
    if polish:
        t, R = lbfgs(P, t, R, iters=polish, freeze=freeze, w_ang=w_ang)
    pairs = P.steric_pairs(P.points(t, R), margin=0.5)
    E = P.energy(P.points(t, R), pairs, w_ang=w_ang)
    return t, R, E.detach()


def lbfgs(P, t, R, iters=150, freeze=None, w_ang=1.0, w_st=1.0):
    rg = P.rg_t[None, :, None]; t = t.contiguous(); R = R.contiguous()
    for outer in range(3):
        pairs = P.steric_pairs(P.points(t, R), margin=1.5)
        dt_ = torch.zeros(t.shape, dtype=DT, device=DEV, requires_grad=True); u = torch.zeros(t.shape, dtype=DT, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([dt_, u], max_iter=iters // 3, history_size=30, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)
        def closure():
            opt.zero_grad()
            E = P.energy(P.points(t + dt_, rot_exp(u / rg) @ R), pairs, w_ang=w_ang, w_st=w_st).sum()
            E.backward()
            if freeze is not None: dt_.grad[:, freeze] = 0; u.grad[:, freeze] = 0
            return E
        opt.step(closure)
        t = (t + dt_).detach(); R = (rot_exp(u / rg) @ R).detach()
    return t, R


# ----------------------------------------------------------------------------- output
def arc_path(a, b, n_bonds, away, bond=0.62):
    """n_bonds-1 interior points on a path from a to b with ~bond spacing (straight if taut, else circular arc)."""
    d = np.linalg.norm(b - a); L = n_bonds * bond
    fr = np.arange(1, n_bonds) / n_bonds
    if d >= 0.97 * L or n_bonds < 3:
        return a + fr[:, None] * (b - a)
    e = (b - a) / max(d, 1e-9) if d > 1e-6 else np.array([1.0, 0, 0])
    nrm = away - (away @ e) * e
    if np.linalg.norm(nrm) < 1e-6:
        nrm = np.cross(e, [1.0, 0, 0]);
        if np.linalg.norm(nrm) < 1e-6: nrm = np.cross(e, [0, 1.0, 0])
    nrm /= np.linalg.norm(nrm)
    # chord d = 2 r sin(phi/2), arc L = r phi
    lo, hi = 1e-4, 2 * np.pi - 1e-3
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 2 * np.sin(mid / 2) / mid > d / L: lo = mid
        else: hi = mid
    phi = 0.5 * (lo + hi); r = L / phi
    mid_pt = 0.5 * (a + b); c = mid_pt - nrm * r * np.cos(phi / 2)
    ang = -phi / 2 + fr * phi
    return c + r * (np.sin(ang)[:, None] * e + np.cos(ang)[:, None] * nrm)


def skin_weights(T, body, parent):
    """For chunked bodies: per-bead partner chunk and blend weight (linear along the helix axis, 0.5 at the cut)."""
    axis = helix_axis(T); s = T.pos @ axis
    partner = np.full(T.N, -1); w = np.zeros(T.N)
    K = body.max() + 1
    npar = np.bincount(parent); chunked = npar[parent] > 1          # per chunk: is its parent split
    ctr = np.zeros(K)
    dsb = np.where(T.isbase & ~T.ss)[0]
    lo = np.full(K, np.inf); hi = np.full(K, -np.inf)
    np.minimum.at(lo, body[dsb], s[dsb]); np.maximum.at(hi, body[dsb], s[dsb]); ctr = 0.5 * (lo + hi)
    for h in range(T.helix.max() + 1):
        idx = np.where(T.helix == h)[0]
        if len(idx) < 2 or not chunked[body[idx[0]]]: continue
        idx = idx[np.argsort(s[idx])]
        c = body[idx]
        brk = np.where(c[1:] != c[:-1])[0]
        if not len(brk): continue
        starts = np.concatenate([[0], brk + 1]); ends = np.concatenate([brk + 1, [len(idx)]])
        for r, (a, b) in enumerate(zip(starts, ends)):
            cc_ = c[a]; ii = idx[a:b]
            up = c[ends[r]] if r + 1 < len(starts) else -1
            dn = c[starts[r] - 1] if r > 0 else -1
            # only blend across contiguous stacking (no gap in the helix at the cut)
            if up >= 0 and abs(s[idx[ends[r]]] - s[idx[b - 1]]) > 0.8: up = -1
            if dn >= 0 and abs(s[idx[a]] - s[idx[a - 1]]) > 0.8: dn = -1
            sc = s[ii]
            if up >= 0 and ctr[up] > ctr[cc_] + 1e-6:
                m = sc >= ctr[cc_]; partner[ii[m]] = up; w[ii[m]] = np.clip((sc[m] - ctr[cc_]) / (ctr[up] - ctr[cc_]), 0, 1)
            if dn >= 0 and ctr[dn] < ctr[cc_] - 1e-6:
                m = sc < ctr[cc_]; partner[ii[m]] = dn; w[ii[m]] = np.clip((ctr[cc_] - sc[m]) / (ctr[cc_] - ctr[dn]), 0, 1)
    # phosphates follow their base
    isP = ~T.isbase & ~T.ss
    partner[isP] = partner[T.base_of[isP]]; w[isP] = w[T.base_of[isP]]
    return partner, w


def partner_reference(T, skin, nat):
    """Reference position of each blended bead expressed in its partner chunk's natural spacing."""
    partner, w = skin; ref = T.pos.copy()      # T.pos here is the own-chunk natural reference
    if nat is None: return ref
    axis, s, kidx, runref, rise = nat['axis'], nat['s'], nat['kidx'], nat['runref'], nat['rise']
    own = ref @ axis
    for i in np.where((partner >= 0) & T.isbase & ~T.ss)[0]:
        rr = runref.get((int(T.helix[i]), int(partner[i])))
        if rr is None: continue
        ref[i] += ((rr[0] + rise * (kidx[i] - rr[1])) - own[i]) * axis
    isP = ~T.isbase & ~T.ss
    ref[isP] = T.pos[isP] + (ref[T.base_of[isP]] - T.pos[T.base_of[isP]])
    return ref


def assemble(P, t, R, Xfull=None, skin=None, pref=None):
    """Full bead coordinates from body poses (numpy t (K,3), R (K,3,3)); ss linkers re-laid along arcs."""
    T = P.T; fb = P.full_body
    if Xfull is None:
        X = np.einsum('nij,nj->ni', R[fb], T.pos - P.cent[fb]) + t[fb]
        if skin is not None:
            partner, w = skin; m = (partner >= 0) & (w > 0)
            pp = partner[m]
            X2 = np.einsum('nij,nj->ni', R[pp], (T.pos if pref is None else pref)[m] - P.cent[pp]) + t[pp]
            X[m] = (1 - w[m, None]) * X[m] + w[m, None] * X2
    else:
        X = Xfull.copy()
    cen = X[~T.ss].mean(0)
    for c in P.chains:
        an = c['anchors']; order = c['order']
        for (k1, a1), (k2, a2) in zip(an[:-1], an[1:]):
            nb = (k2 - k1) + 2
            pa, pb_ = X[a1], X[a2]
            away = 0.5 * (pa + pb_) - cen
            pts = arc_path(pa, pb_, nb, away)
            for q, k in enumerate(range(k1, k2 + 1)):
                p = int(order[k]); new = pts[q]
                bb = P.base_of_P.get(p)
                if bb is not None:
                    off = T.pos[bb] - T.pos[p]
                    # point the base away from the local path axis
                    X[bb] = new + R[fb[p]] @ off
                X[p] = new
    return X


def write_gsd(T, X, path):
    f = T.frame
    fr = gsd.hoomd.Frame()
    fr.configuration.box = f.configuration.box; fr.configuration.step = 0
    Xc = X - X.mean(0)
    ext = float(np.abs(Xc).max()) * 2 + 20
    if ext > fr.configuration.box[0]:
        fr.configuration.box = [ext, ext, ext, 0, 0, 0]
    fr.particles.N = T.N; fr.particles.position = Xc.astype(np.float32)
    for nm in ['types', 'typeid', 'mass', 'charge', 'diameter', 'body', 'orientation', 'moment_inertia', 'velocity', 'image']:
        v = getattr(f.particles, nm, None)
        if v is not None: setattr(fr.particles, nm, v)
    for g in ['bonds', 'angles', 'dihedrals', 'impropers', 'pairs']:
        g0 = getattr(f, g); g1 = getattr(fr, g)
        g1.N = g0.N
        if g0.N:
            g1.types = g0.types; g1.typeid = g0.typeid; g1.group = g0.group
        elif g0.types: g1.types = g0.types
    with gsd.hoomd.open(path, 'w') as h: h.append(fr)


def bond_qc(T, X):
    d = np.linalg.norm(X[T.bg[:, 0]] - X[T.bg[:, 1]], axis=1)
    return int((d < 0.15).sum()), int((d > 5.0).sum()), float(d.max())


# ----------------------------------------------------------------------------- chunking of non-rigid bodies
def helix_axis(T):
    m = T.bname == 'b-b-near'
    v = T.pos[T.bg[m, 1]] - T.pos[T.bg[m, 0]]
    v = v[np.abs(np.linalg.norm(v, axis=1) - 0.34) < 0.05]
    ax = np.argmax(np.abs(v).mean(0)); v = v * np.sign(v[:, ax:ax + 1])
    a = v.mean(0); return a / np.linalg.norm(a)


def chunk_bodies(T, body, flagged, Lc=5.5, min_beads=30):
    """Split flagged bodies into axial slabs of ~Lc nm (connected pieces). Returns new body ids, parent ids, series (bp per chunk)."""
    axis = helix_axis(T)
    s = T.pos @ axis
    new = np.full(T.N, -1); parent = []; nxt = 0
    series = np.ones(T.N)
    ds = ~T.ss
    base_of = T.base_of
    for b in range(body.max() + 1):
        idx = np.where((body == b) & ds)[0]
        if b not in flagged:
            new[idx] = nxt; parent.append(b); nxt += 1; continue
        sb = s[base_of[idx]]
        lo, hi = sb.min(), sb.max()
        n = max(1, int(round((hi - lo) / Lc)))
        if n == 1:
            new[idx] = nxt; parent.append(b); nxt += 1; continue
        binid = np.minimum(((sb - lo) / (hi - lo + 1e-9) * n).astype(int), n - 1)
        # connected pieces within each slab
        lab = np.full(T.N, -1); lab[idx] = binid
        bg = T.bg; m = (lab[bg[:, 0]] >= 0) & (lab[bg[:, 0]] == lab[bg[:, 1]]) & ~T.bfar
        _, comp = cc(T.N, bg[m])
        ids, inv, cnt = np.unique(comp[idx], return_inverse=True, return_counts=True)
        piece = inv.copy()
        # merge tiny pieces into the neighbour sharing most near bonds
        loc = np.full(T.N, -1); loc[idx] = piece
        mm = (loc[bg[:, 0]] >= 0) & (loc[bg[:, 1]] >= 0) & (loc[bg[:, 0]] != loc[bg[:, 1]]) & ~T.bfar
        for _ in range(5):
            cnt = np.bincount(loc[idx], minlength=len(ids))
            small = np.where((cnt > 0) & (cnt < min_beads))[0]
            if not len(small): break
            pa, pb_ = loc[bg[mm, 0]], loc[bg[mm, 1]]
            changed = False
            for sm in small:
                nbrs = np.concatenate([pb_[pa == sm], pa[pb_ == sm]])
                nbrs = nbrs[nbrs != sm]
                if len(nbrs):
                    tgt = np.bincount(nbrs).argmax(); loc[loc == sm] = tgt; changed = True
                    pa, pb_ = loc[bg[mm, 0]], loc[bg[mm, 1]]
            if not changed: break
        u, inv = np.unique(loc[idx], return_inverse=True)
        new[idx] = nxt + inv; parent.extend([b] * len(u)); nxt += len(u)
        series[idx] = max(1.0, (hi - lo) / n / 0.34)
    return new, np.array(parent), series


def natural_reference(T, body, parent, rise=0.34):
    """Reference coordinates in which every helix run inside a chunk of a split body is re-spaced to the natural
    rise about the chunk's centre plane (so insertions/deletions create the designed end-face mismatch -> bend)."""
    axis = helix_axis(T); s = T.pos @ axis
    shift = np.zeros(T.N); kidx = np.zeros(T.N, int); runref = {}
    K = body.max() + 1
    chunked = (np.bincount(parent)[parent] > 1)
    dsb = np.where(T.isbase & ~T.ss)[0]
    lo = np.full(K, np.inf); hi = np.full(K, -np.inf)
    np.minimum.at(lo, body[dsb], s[dsb]); np.maximum.at(hi, body[dsb], s[dsb]); ctr = 0.5 * (lo + hi)
    # helix backbone order from b-b-near bonds
    m = T.bname == 'b-b-near'
    nxt_ = {}; 
    for a, b in T.bg[m]:
        nxt_.setdefault(int(a), []).append(int(b)); nxt_.setdefault(int(b), []).append(int(a))
    for h in range(T.helix.max() + 1):
        idx = np.where(T.helix == h)[0]
        if len(idx) < 2 or not chunked[body[idx[0]]]: continue
        ends = [i for i in idx if len(nxt_.get(int(i), [])) == 1]
        if not ends: continue
        st = min(ends, key=lambda i: s[i]); order = [int(st)]; prev = -1
        while True:
            nb = [v for v in nxt_[order[-1]] if v != prev]
            if not nb: break
            prev = order[-1]; order.append(nb[0])
        order = np.array(order); c = body[order]
        brk = np.where(c[1:] != c[:-1])[0]
        starts = np.concatenate([[0], brk + 1]); ends_ = np.concatenate([brk + 1, [len(order)]])
        for a, b in zip(starts, ends_):
            ii = order[a:b]; sc = s[ii]
            kc = np.argmin(np.abs(sc - ctr[c[a]]))
            shift[ii] = (sc[kc] + rise * (np.arange(len(ii)) - kc)) - sc
            kidx[ii] = np.arange(a, b); runref[(h, int(c[a]))] = (sc[kc], a + kc)
    isP = ~T.isbase & ~T.ss
    shift[isP] = shift[T.base_of[isP]]
    return T.pos + shift[:, None] * axis[None], dict(kidx=kidx, runref=runref, rise=rise, axis=axis, s=s)


def link_residuals(P, t, R):
    """Per-term residuals (nm) of bonds and slack links at poses (first start). Returns (bead_i, bead_j, resid) arrays."""
    X = P.points(t, R)[0]
    out = []
    if P.nB:
        d = (X[P.b_i] - X[P.b_j]).norm(dim=-1); out.append((P.act[P.b_i.cpu().numpy()], P.act[P.b_j.cpu().numpy()], (d - P.b_r0).abs().cpu().numpy()))
    if P.nS:
        d = (X[P.s_i] - X[P.s_j]).norm(dim=-1); out.append((P.act[P.s_i.cpu().numpy()], P.act[P.s_j.cpu().numpy()], torch.relu(d - P.s_L).cpu().numpy()))
    if not out: return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return tuple(np.concatenate([o[k] for o in out]) for k in range(3))
