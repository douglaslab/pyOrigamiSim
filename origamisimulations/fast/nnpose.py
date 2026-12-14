"""Neural rigid-body poser (Track 2): SE(3)-equivariant recurrent graph network ("RBFlowNet").

Nodes = rigid bodies, edges = inter-body constraints (far bonds / ssDNA slack links) with attachment points
in body-local coordinates. Every iteration the network reads each constraint in the local frame of the body
it acts on (invariant features) and emits, per body, a translation and a rotation update expressed in that
local frame (-> equivariant). Trained without any target structures: the loss is the constraint energy of the
unrolled poses on synthetic assemblies and unlabeled s0 constraint graphs.
"""
import math, numpy as np, torch, torch.nn as nn

DT = torch.float32


def skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1), torch.stack([w[..., 2], z, -w[..., 0]], -1), torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def rot_exp(w):
    """Rodrigues, safe at 0."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)[..., None]
    K = skew(w) / th
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def mlp(i, h, o, n=2):
    L = []; d = i
    for _ in range(n): L += [nn.Linear(d, h), nn.SiLU()]; d = h
    L.append(nn.Linear(d, o)); return nn.Sequential(*L)


SCALES = (1.0, 5.0, 25.0, 125.0)


def ms(x):
    """multi-scale squashing of lengths/vectors in nm."""
    return torch.cat([torch.tanh(x / s) for s in SCALES], -1)


class RBFlowNet(nn.Module):
    def __init__(self, hid=96, n_kind=4):
        super().__init__()
        self.hid = hid
        ef = 3 * 4 + 4 + 3 * 2 + 3 * 2 + n_kind + 4 + 2     # delta(ms) resid(ms) pa pb_rel kind |pa|,|pb| ...
        self.edge = mlp(ef + hid * 2, hid, hid)
        self.att = mlp(hid, hid // 2, 1, 1)
        self.node_in = mlp(4 + 4 + 2, hid, hid, 1)
        self.gru = nn.GRUCell(hid * 3 + 12 * 2 + 8, hid)
        self.gate = mlp(hid, hid, 1 + 2 + 2, 1)                # per-edge weight handled by att; gains per node
        self.out = mlp(hid, hid, 6 + 4, 1)
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, g, t, R, h=None, steps=1, record=None):
        """g: graph dict (see batch_graphs). t (K,3), R (K,3,3). Returns t, R, h."""
        a, b = g['ea'], g['eb']                      # directed edges: constraint acting on body a, partner b
        pa, pb = g['pa'], g['pb']                    # local attachment coords (nm)
        K = t.shape[0]
        rg = g['rg'][:, None]
        if h is None:
            h = self.node_in(torch.cat([ms(rg), ms(g['deg'][:, None] * 1.0), g['nfeat']], -1))
        dega = g['deg'][:, None].clamp_min(1.0)
        for _ in range(steps):
            Ra = R[a]; Rb = R[b]
            xa = torch.einsum('eij,ej->ei', Ra, pa) + t[a]; xb = torch.einsum('eij,ej->ei', Rb, pb) + t[b]
            dw = xb - xa                                              # world displacement to partner point
            d = dw.norm(dim=-1, keepdim=True)
            u = dw / d.clamp_min(1e-6)
            # residual: bonds want d = r0 ; slack links want d <= r0
            resid = torch.where(g['slack'][:, None] > 0, torch.relu(d - g['r0'][:, None]), d - g['r0'][:, None])
            dl = torch.einsum('eji,ej->ei', Ra, dw)                    # in a's frame (invariant)
            ul = dl / d.clamp_min(1e-6)
            pbl = torch.einsum('eji,ej->ei', Ra, torch.einsum('eij,ej->ei', Rb, pb))   # partner lever arm seen from a
            ef = torch.cat([ms(dl), ms(resid), ul, ul * torch.tanh(resid / 10), pa / rg[a], pbl / rg[b], g['kind'],
                            ms(pa.norm(dim=-1, keepdim=True)), torch.log1p(d) / 5, torch.log1p(g['r0'][:, None]) / 3], -1)
            m = self.edge(torch.cat([ef, h[a], h[b]], -1))
            w = torch.nn.functional.softplus(self.att(m)) * g['ew'][:, None]            # (E,1) positive weights
            # physics-structured aggregates in the local frame: weighted residual "force" and "torque"
            f = w * resid * ul                                                          # (E,3) local
            tq = torch.cross(pa, f, dim=-1)
            W = torch.zeros(K, 1, dtype=t.dtype, device=t.device).index_add_(0, a, w)
            F = torch.zeros(K, 3, dtype=t.dtype, device=t.device).index_add_(0, a, f) / W.clamp_min(1e-6)
            Tq = torch.zeros(K, 3, dtype=t.dtype, device=t.device).index_add_(0, a, tq) / torch.zeros(K, 1, dtype=t.dtype, device=t.device).index_add_(0, a, w * (pa ** 2).sum(-1, keepdim=True)).clamp_min(1e-6)
            msum = torch.zeros(K, self.hid, dtype=t.dtype, device=t.device).index_add_(0, a, m * w) / W.clamp_min(1e-6)
            mmean = torch.zeros(K, self.hid, dtype=t.dtype, device=t.device).index_add_(0, a, m) / dega
            mmax = torch.full((K, self.hid), -1e4, dtype=t.dtype, device=t.device).scatter_reduce(0, a[:, None].expand(-1, self.hid), m, 'amax', include_self=True)
            mmax = torch.where(mmax < -1e3, torch.zeros_like(mmax), mmax)
            rmax = torch.zeros(K, 1, dtype=t.dtype, device=t.device).scatter_reduce(0, a[:, None], resid.abs(), 'amax', include_self=True)
            h = self.gru(torch.cat([msum, mmean, mmax, ms(F), ms(Tq * rg), ms(rmax), ms(rg)], -1), h)
            o = self.out(h)
            gains = torch.sigmoid(o[:, 6:8] + 1.0)                                      # GN-like gains for force/torque path
            dt_l = gains[:, :1] * F + o[:, :3] * torch.tanh(rmax / 5) * 2.0             # nm, local frame
            dr_l = gains[:, 1:2] * Tq + o[:, 3:6] * torch.tanh(rmax / 5) * 0.2 / 1.0    # rad, local frame
            dr_l = dr_l * (0.6 / dr_l.norm(dim=-1, keepdim=True).clamp_min(0.6))        # cap rotation per step
            # rotate about the body centroid; translation in world
            t = t + torch.einsum('kij,kj->ki', R, dt_l)
            R = R @ rot_exp(dr_l)
            if record is not None: record.append((t, R))
        return t, R, h


def energy(g, t, R, huber=None):
    """Constraint energy per graph (sum over undirected constraints, half of directed)."""
    a, b = g['ea'], g['eb']
    xa = torch.einsum('eij,ej->ei', R[a], g['pa']) + t[a]; xb = torch.einsum('eij,ej->ei', R[b], g['pb']) + t[b]
    d = (xb - xa).norm(dim=-1)
    r = torch.where(g['slack'] > 0, torch.relu(d - g['r0']), d - g['r0'])
    e = 0.5 * g['ew'] * r * r if huber is None else g['ew'] * huber * huber * (torch.sqrt(1 + (r / huber) ** 2) - 1)
    return 0.5 * torch.zeros(g['ng'], dtype=t.dtype, device=t.device).index_add_(0, g['egraph'], e), r


def steric_energy(g, t, R, D=2.4):
    """Coarse body-sphere overlap energy per graph (spheres only compared within a graph)."""
    if g['sb'].numel() == 0: return torch.zeros(g['ng'], dtype=t.dtype, device=t.device)
    X = torch.einsum('sij,sj->si', R[g['sb']], g['sp']) + t[g['sb']]
    out = torch.zeros(g['ng'], dtype=t.dtype, device=t.device)
    for gi in range(g['ng']):
        m = g['sgraph'] == gi
        if m.sum() < 2: continue
        x = X[m]; bb = g['sb'][m]
        d = torch.cdist(x, x)
        ok = (bb[:, None] != bb[None, :])
        e = (torch.relu(D - d) ** 2) * ok
        out[gi] = 0.25 * e.sum()
    return out


def batch_graphs(graphs, device):
    """graphs: list of dicts with numpy arrays: rg (K,), links: ia, ib (L,), pa, pb (L,3), r0 (L,), slack (L,), kind (L,), w (L,),
    optional spheres sb (S,), sp (S,3). Builds a batched directed graph on device."""
    off = 0; keys = dict(ea=[], eb=[], pa=[], pb=[], r0=[], slack=[], kind=[], ew=[], egraph=[], rg=[], ngraph=[], sb=[], sp=[], sgraph=[], nb=[])
    for gi, q in enumerate(graphs):
        K = len(q['rg'])
        ia, ib = q['ia'], q['ib']
        keys['ea'] += [ia + off, ib + off]; keys['eb'] += [ib + off, ia + off]
        keys['pa'] += [q['pa'], q['pb']]; keys['pb'] += [q['pb'], q['pa']]
        for k_, s_ in [('r0', 'r0'), ('slack', 'slack'), ('ew', 'w')]: keys[k_] += [q[s_], q[s_]]
        keys['kind'] += [q['kind'], q['kind']]
        keys['egraph'] += [np.full(2 * len(ia), gi)]
        keys['rg'].append(q['rg']); keys['ngraph'].append(np.full(K, gi)); keys['nb'].append(q.get('nb', np.ones(K)))
        if 'sb' in q and len(q['sb']):
            keys['sb'].append(q['sb'] + off); keys['sp'].append(q['sp']); keys['sgraph'].append(np.full(len(q['sb']), gi))
        off += K
    cat = lambda L, dt: torch.as_tensor(np.concatenate(L) if len(L) else np.zeros((0,)), dtype=dt, device=device)
    g = dict(ea=cat(keys['ea'], torch.long), eb=cat(keys['eb'], torch.long), pa=cat(keys['pa'], DT), pb=cat(keys['pb'], DT),
             r0=cat(keys['r0'], DT), slack=cat(keys['slack'], DT), ew=cat(keys['ew'], DT), egraph=cat(keys['egraph'], torch.long),
             rg=cat(keys['rg'], DT), ngraph=cat(keys['ngraph'], torch.long), ng=len(graphs))
    kind = cat(keys['kind'], torch.long); g['kind'] = torch.nn.functional.one_hot(kind, 4).to(DT)
    K = g['rg'].shape[0]
    g['deg'] = torch.zeros(K, dtype=DT, device=device).index_add_(0, g['ea'], torch.ones_like(g['r0']))
    nb = cat(keys['nb'], DT)
    g['nfeat'] = torch.stack([torch.log1p(nb) / 10, torch.log1p(g['deg']) / 5], -1)
    if keys['sb']:
        g['sb'] = cat(keys['sb'], torch.long); g['sp'] = torch.as_tensor(np.concatenate(keys['sp']), dtype=DT, device=device); g['sgraph'] = cat(keys['sgraph'], torch.long)
    else:
        g['sb'] = torch.zeros(0, dtype=torch.long, device=device); g['sp'] = torch.zeros(0, 3, dtype=DT, device=device); g['sgraph'] = torch.zeros(0, dtype=torch.long, device=device)
    return g


def graph_from_problem(P, max_sph=24):
    """Constraint graph of a classical rbpose.Problem (rigid level)."""
    T = P.T; body = P.body; cent = P.cent
    act = P.act
    def side(ix):
        beads = act[ix.cpu().numpy()]; return beads, body[beads], T.pos[beads] - cent[body[beads]]
    ia = []; ib = []; pa = []; pb = []; r0 = []; sl = []; kind = []; w = []
    if P.nB:
        bi, Bi, pi = side(P.b_i); bj, Bj, pj = side(P.b_j)
        ia.append(Bi); ib.append(Bj); pa.append(pi); pb.append(pj); r0.append(P.b_r0.cpu().numpy()); sl.append(np.zeros(P.nB)); w.append(P.b_k.cpu().numpy())
        kind.append(np.zeros(P.nB, int))
    if P.nS:
        bi, Bi, pi = side(P.s_i); bj, Bj, pj = side(P.s_j)
        ia.append(Bi); ib.append(Bj); pa.append(pi); pb.append(pj); r0.append(np.minimum(P.s_L.cpu().numpy(), 1.5 * P.s_c.cpu().numpy())); sl.append(np.ones(P.nS)); w.append(np.ones(P.nS))
        kind.append(np.ones(P.nS, int))
    c = lambda L, sh=(0,): np.concatenate(L) if L else np.zeros(sh)
    g = dict(rg=P.rg.copy(), nb=P.nb.copy(), ia=c(ia).astype(int), ib=c(ib).astype(int), pa=c(pa, (0, 3)), pb=c(pb, (0, 3)), r0=c(r0), slack=c(sl), kind=c(kind).astype(int), w=c(w))
    # coarse steric spheres (subsample)
    sb = P.sph_body; sp = T.pos[P.sph] - cent[sb]
    keep = []
    for b_ in range(P.K):
        idx = np.where(sb == b_)[0]
        if len(idx) > max_sph: idx = idx[np.linspace(0, len(idx) - 1, max_sph).astype(int)]
        keep.extend(idx)
    keep = np.array(keep, int)
    g['sb'] = sb[keep]; g['sp'] = sp[keep]
    g['t0'] = cent.copy()
    return g


# ----------------------------------------------------------------------------- synthetic assemblies
def _rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _body_points(rng, dims, n):
    """n points on the surface of a box with half-dims `dims` (local frame, long axis z)."""
    p = rng.uniform(-1, 1, size=(n, 3)) * dims
    ax = rng.integers(0, 3, size=n); sgn = rng.choice([-1, 1], size=n)
    # bias to the z-ends (helix ends) half of the time
    ax = np.where(rng.random(n) < 0.5, 2, ax)
    p[np.arange(n), ax] = sgn * dims[ax]
    return p


def synth_graph(rng, kmax=24):
    """Random assembled multi-body structure -> constraints consistent with it -> cadnano-like scrambled start."""
    fam = rng.choice(['wire', 'chain', 'cluster', 'tiling'], p=[0.35, 0.2, 0.3, 0.15])
    bodies = []      # (half-dims, R_gt, t_gt)
    if fam == 'wire':
        # rods on edges of a random convex polyhedron / planar polygon mesh
        nv = int(rng.integers(4, 9)); V = rng.normal(size=(nv, 3)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        if rng.random() < 0.25: V[:, 2] *= 0.05
        from scipy.spatial import ConvexHull
        try: hull = ConvexHull(V + 1e-3 * rng.normal(size=V.shape))
        except Exception: return synth_graph(rng, kmax)
        E = set()
        for s in hull.simplices:
            for i in range(3): E.add(tuple(sorted((s[i], s[(i + 1) % 3]))))
        E = list(E); rng.shuffle(E); E = E[:kmax]
        scale = rng.uniform(20, 60); rad = rng.uniform(1.2, 4.0); gap = rng.uniform(1.0, 4.0)
        for i, j in E:
            a, b = V[i] * scale, V[j] * scale; L = np.linalg.norm(b - a)
            z = (b - a) / L; x = np.cross(z, rng.normal(size=3)); x /= np.linalg.norm(x); y = np.cross(z, x)
            bodies.append((np.array([rad, rad, max(2.0, L / 2 - gap)]), np.stack([x, y, z], 1), 0.5 * (a + b)))
    elif fam == 'chain':
        k = int(rng.integers(2, 10)); t = np.zeros(3); R = _rand_rot(rng)
        for i in range(k):
            d = np.array([rng.uniform(1.2, 6), rng.uniform(1.2, 8), rng.uniform(6, 35)])
            if i:
                R = R @ _rand_rot(rng) if rng.random() < 0.7 else R
                t = t + prevR[:, 2] * prevd[2] + R[:, 2] * d[2] + rng.normal(size=3) * 1.0
            bodies.append((d, R.copy(), t.copy())); prevR, prevd = R.copy(), d
    elif fam == 'cluster':
        k = int(rng.integers(2, 9))
        for i in range(k):
            d = np.array([rng.uniform(1.2, 8), rng.uniform(1.2, 12), rng.uniform(5, 35)])
            R = _rand_rot(rng) if rng.random() < 0.6 else np.eye(3)
            if i == 0: t = np.zeros(3)
            else:
                j = int(rng.integers(0, i)); dj, Rj, tj = bodies[j]
                ax = int(rng.integers(0, 3)); sg = rng.choice([-1, 1])
                nrm = Rj[:, ax] * sg
                t = tj + nrm * (dj[ax] + np.abs(R.T @ nrm) @ d + rng.uniform(0.5, 2.5)) + Rj @ (rng.uniform(-0.5, 0.5, 3) * dj * (np.arange(3) != ax))
            bodies.append((d, R, t))
    else:
        # planar tiling of plates (triangle / hexagon like)
        n = int(rng.integers(3, 8)); r = rng.uniform(15, 45); thick = rng.uniform(1.2, 3)
        for i in range(n):
            ang = 2 * np.pi * i / n
            c = np.array([np.cos(ang), np.sin(ang), 0]) * r
            z = np.array([-np.sin(ang), np.cos(ang), 0]); x = np.array([0, 0, 1.0]); y = np.cross(z, x)
            bodies.append((np.array([thick, rng.uniform(4, 12), r * np.tan(np.pi / n) * rng.uniform(0.75, 0.98)]), np.stack([x, y, z], 1), c))
    K = len(bodies)
    if K < 2: return synth_graph(rng, kmax)
    # surface samples and links between close points of different bodies
    pts = []; own = []
    for bi, (d, R, t) in enumerate(bodies):
        p = _body_points(rng, d, int(rng.integers(40, 160))); pts.append(p); own.append(np.full(len(p), bi))
    own = np.concatenate(own); loc = np.concatenate(pts)
    Rg = np.stack([b[1] for b in bodies]); tg = np.stack([b[2] for b in bodies])
    world = np.einsum('nij,nj->ni', Rg[own], loc) + tg[own]
    from scipy.spatial import cKDTree
    cut = rng.uniform(2.5, 7.0)
    pr = cKDTree(world).query_pairs(cut, output_type='ndarray')
    if len(pr): pr = pr[own[pr[:, 0]] != own[pr[:, 1]]]
    if len(pr) == 0: return synth_graph(rng, kmax)
    # keep a random subset, each point used once
    rng.shuffle(pr); used = set(); keep = []
    maxl = int(rng.integers(K, 6 * K + 4))
    for i, j in pr:
        if i in used or j in used: continue
        used.add(i); used.add(j); keep.append((i, j))
        if len(keep) >= maxl: break
    keep = np.array(keep)
    # connectivity: require a connected constraint graph (else drop stragglers by retry)
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    nc, lab = connected_components(coo_matrix((np.ones(len(keep)), (own[keep[:, 0]], own[keep[:, 1]])), shape=(K, K)), directed=False)
    if nc > 1: return synth_graph(rng, kmax)
    dgt = np.linalg.norm(world[keep[:, 0]] - world[keep[:, 1]], axis=1)
    slack = (rng.random(len(keep)) < rng.choice([0.0, 0.3, 1.0])).astype(float)
    r0 = np.where(slack > 0, dgt * rng.uniform(1.0, 1.6, len(keep)) + 0.7, np.minimum(dgt, rng.choice([0.34, 0.68], len(keep))))
    # bonds get a tight rest length: move one attachment point so the GT is (nearly) exactly feasible
    pa = loc[keep[:, 0]].copy(); pb = loc[keep[:, 1]].copy()
    tight = slack == 0
    if tight.any():
        ib_ = own[keep[tight, 1]]; wa = world[keep[tight, 0]]; wb = world[keep[tight, 1]]
        dirv = (wb - wa) / np.maximum(dgt[tight, None], 1e-6)
        wb_new = wa + dirv * r0[tight, None]
        pb[tight] = np.einsum('nji,nj->ni', Rg[ib_], wb_new - tg[ib_])
    # cadnano-like start: bodies axis-aligned, laid out in a row/grid with gaps, random flips
    order = rng.permutation(K); t0 = np.zeros((K, 3)); R0 = np.zeros((K, 3, 3)); y = 0.0
    for o in order:
        d = bodies[o][0]
        Rz = np.eye(3)
        if rng.random() < 0.3: Rz = np.diag([1.0, -1.0, -1.0])
        if rng.random() < 0.3: Rz = Rz @ np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1]])
        R0[o] = Rz; y += d[1] + rng.uniform(2, 30)
        t0[o] = [rng.normal() * 2, y, rng.normal() * rng.uniform(0, 30)]; y += d[1]
    rg = np.array([np.sqrt((b[0] ** 2).sum() / 3) for b in bodies])
    # steric spheres: a few per body
    sb = []; sp = []
    for bi, (d, R, t) in enumerate(bodies):
        n = int(np.clip(d[2] / 2.5, 2, 12)); zs = np.linspace(-d[2] + 1, d[2] - 1, n)
        for z_ in zs: sb.append(bi); sp.append([0, 0, z_])
    return dict(rg=rg, nb=rg ** 3, ia=own[keep[:, 0]], ib=own[keep[:, 1]], pa=pa, pb=pb, r0=r0, slack=slack, kind=slack.astype(int), w=np.ones(len(keep)),
                sb=np.array(sb), sp=np.array(sp, float), t0=t0, R0=R0, tgt=tg, Rgt=Rg)
