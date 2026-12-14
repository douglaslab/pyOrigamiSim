"""Topology loader for UC3B s0 GSDs: beads, helices, rigid components."""
import csv, numpy as np, gsd.hoomd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
MANIFEST = ''
def manifest():
    return list(csv.DictReader(open(MANIFEST), delimiter='\t'))
def cc(n, e):
    e = np.asarray(e).reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
class Topo:
    def __init__(self, path):
        self.path = path
        f = gsd.hoomd.open(path, 'r')[0]
        self.frame = f
        self.pos = np.asarray(f.particles.position, dtype=np.float64); N = self.N = len(self.pos)
        self.ptypes = list(f.particles.types); self.typeid = np.asarray(f.particles.typeid)
        pt = np.array(self.ptypes)[self.typeid]
        self.ss = np.char.endswith(pt, '.-1.-1'); self.isbase = np.char.startswith(pt, 'base')
        self.bg = np.asarray(f.bonds.group).astype(np.int64); self.btypes = list(f.bonds.types)
        self.bname = np.array(self.btypes)[np.asarray(f.bonds.typeid)]
        self.bfar = np.char.find(self.bname, 'far') >= 0
        self.bd0 = np.linalg.norm(self.pos[self.bg[:, 0]] - self.pos[self.bg[:, 1]], axis=1)
        self.ag = np.asarray(f.angles.group).astype(np.int64); self.aname = np.array(list(f.angles.types))[np.asarray(f.angles.typeid)]
        self.dg = np.asarray(f.dihedrals.group).astype(np.int64); self.dname = np.array(list(f.dihedrals.types))[np.asarray(f.dihedrals.typeid)]
        # helices: chains of ds base beads via b-b-near
        m = self.bname == 'b-b-near'
        nh, hl = cc(N, self.bg[m]); hl[~(self.isbase & ~self.ss)] = -1
        _, self.helix = np.unique(hl, return_inverse=True); self.helix -= 1 if (hl < 0).any() else 0
        # base of each phosphate
        self.base_of = np.arange(N)
        pb = self.bg[self.bname == 'p-b']
        for a, b in pb:
            if self.isbase[a]: a, b = b, a
            self.base_of[a] = b
    def components(self, max_near=1e9):
        """ds beads joined by non-far bonds."""
        bg = self.bg
        m = (~self.ss[bg[:, 0]]) & (~self.ss[bg[:, 1]]) & ~self.bfar & (self.bd0 < max_near)
        nc, lab = cc(self.N, bg[m]); lab[self.ss] = -1
        ids, inv, cnt = np.unique(lab[~self.ss], return_inverse=True, return_counts=True)
        order = np.argsort(-cnt); rank = np.empty(len(ids), int); rank[order] = np.arange(len(ids))
        out = np.full(self.N, -1); out[~self.ss] = rank[inv]
        return out
