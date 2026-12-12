"""origami_ctypes.py — ctypes binding for liborigami.so

Loads the shared library and provides Python wrappers around the C API
defined in src/origami.h.  The two main entry points are:

    build_uc3b(json_path) -> dict
    build_rb(json_path)   -> dict

Each returns a dict of numpy arrays ready for use with HOOMD-blue.
"""

import ctypes
import os
import numpy as np

# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------

# bindings/ lives one level below liborigami/, so the .so is at ../liborigami.so
_BINDINGS_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_BINDINGS_DIR, '..', 'liborigami.so')
_LIB_PATH = os.path.normpath(_LIB_PATH)

_lib = ctypes.CDLL(_LIB_PATH)

# ---------------------------------------------------------------------------
# ctypes Structure definitions
# ---------------------------------------------------------------------------

class ParticleArrays(ctypes.Structure):
    _fields_ = [
        ('num_particles',    ctypes.c_int),
        ('positions',        ctypes.POINTER(ctypes.c_double)),   # [N*3]
        ('type_ids',         ctypes.POINTER(ctypes.c_int)),      # [N]
        ('charges',          ctypes.POINTER(ctypes.c_double)),   # [N]
        ('diameters',        ctypes.POINTER(ctypes.c_double)),   # [N]
        ('moment_inertia',   ctypes.POINTER(ctypes.c_double)),   # [N*3]
        ('type_names',       ctypes.POINTER(ctypes.c_char_p)),   # char**
        ('num_types',        ctypes.c_int),
    ]


class InteractionArrays(ctypes.Structure):
    _fields_ = [
        ('count',       ctypes.c_int),
        ('group_size',  ctypes.c_int),         # 2=bonds, 3=angles, 4=dihedrals
        ('groups',      ctypes.POINTER(ctypes.c_int)),    # [count * group_size]
        ('type_ids',    ctypes.POINTER(ctypes.c_int)),    # [count]
        ('type_names',  ctypes.POINTER(ctypes.c_char_p)),
        ('num_types',   ctypes.c_int),
    ]


# Anonymous struct for LJ pairs: struct { char *type_a, *type_b; }
class LJPair(ctypes.Structure):
    _fields_ = [
        ('type_a', ctypes.c_char_p),
        ('type_b', ctypes.c_char_p),
    ]


class HoomdSnapshot(ctypes.Structure):
    _fields_ = [
        ('particles',   ParticleArrays),
        ('bonds',       InteractionArrays),
        ('angles',      InteractionArrays),
        ('dihedrals',   InteractionArrays),
        ('box',         ctypes.c_double * 3),

        # UC3B-specific
        ('crossover_particles',     ctypes.POINTER(ctypes.c_int)),
        ('num_crossover_particles', ctypes.c_int),
        ('soft_particles',          ctypes.POINTER(ctypes.c_int)),
        ('num_soft_particles',      ctypes.c_int),

        # LJ interaction map
        ('lj_pairs',    ctypes.POINTER(LJPair)),
        ('lj_category', ctypes.POINTER(ctypes.c_int)),
        ('num_lj_pairs', ctypes.c_int),
    ]


# Opaque pointer types (we never inspect their internals from Python)
CadnanoDesign  = ctypes.c_void_p
LatticeCoords  = ctypes.c_void_p
OrigamiTopology = ctypes.c_void_p

# ---------------------------------------------------------------------------
# Function signatures
# ---------------------------------------------------------------------------

# Phase 1: Parse cadnano JSON
_lib.origami_parse_json.argtypes  = [ctypes.c_char_p]
_lib.origami_parse_json.restype   = ctypes.c_void_p   # CadnanoDesign*

_lib.origami_free_design.argtypes = [ctypes.c_void_p]
_lib.origami_free_design.restype  = None

# Phase 1: Compute lattice coordinates
_lib.origami_compute_coords.argtypes = [ctypes.c_void_p]
_lib.origami_compute_coords.restype  = ctypes.c_void_p  # LatticeCoords*

_lib.origami_free_coords.argtypes = [ctypes.c_void_p]
_lib.origami_free_coords.restype  = None

# Phase 2+3: Build full topology
_lib.origami_build_topology.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.origami_build_topology.restype  = ctypes.c_void_p  # OrigamiTopology*

_lib.origami_free_topology.argtypes = [ctypes.c_void_p]
_lib.origami_free_topology.restype  = None

# Phase 4: Generate HOOMD arrays
_lib.origami_build_rb_snapshot.argtypes   = [ctypes.c_void_p]
_lib.origami_build_rb_snapshot.restype    = ctypes.POINTER(HoomdSnapshot)

_lib.origami_build_uc3b_snapshot.argtypes = [ctypes.c_void_p]
_lib.origami_build_uc3b_snapshot.restype  = ctypes.POINTER(HoomdSnapshot)

_lib.origami_free_snapshot.argtypes = [ctypes.POINTER(HoomdSnapshot)]
_lib.origami_free_snapshot.restype  = None

# Convenience: full pipeline
_lib.origami_from_json_rb.argtypes   = [ctypes.c_char_p]
_lib.origami_from_json_rb.restype    = ctypes.POINTER(HoomdSnapshot)

_lib.origami_from_json_uc3b.argtypes = [ctypes.c_char_p]
_lib.origami_from_json_uc3b.restype  = ctypes.POINTER(HoomdSnapshot)

# ---------------------------------------------------------------------------
# Helper: convert HoomdSnapshot* → Python dict of numpy arrays
# ---------------------------------------------------------------------------

def _snapshot_to_dict(snap_ptr):
    """Convert a HoomdSnapshot pointer to a Python dict.

    All C arrays are copied into owned numpy arrays before the snapshot is
    freed by the caller.
    """
    if not snap_ptr:
        raise RuntimeError("liborigami returned NULL snapshot")

    s = snap_ptr.contents

    # --- particles ---
    p = s.particles
    N = p.num_particles

    positions    = np.ctypeslib.as_array(p.positions,    shape=(N * 3,)).copy().reshape(N, 3)
    type_ids_p   = np.ctypeslib.as_array(p.type_ids,     shape=(N,)).copy()
    charges      = np.ctypeslib.as_array(p.charges,      shape=(N,)).copy()
    diameters    = np.ctypeslib.as_array(p.diameters,    shape=(N,)).copy()
    type_names_p = [p.type_names[i].decode() for i in range(p.num_types)]

    particles_dict = {
        'positions':   positions,
        'type_ids':    type_ids_p,
        'charges':     charges,
        'diameters':   diameters,
        'type_names':  type_names_p,
    }

    # --- interaction helper ---
    def _interaction(ia):
        count = ia.count
        gsz   = ia.group_size
        if count == 0:
            groups   = np.empty((0, gsz), dtype=np.int32)
            type_ids = np.empty((0,),     dtype=np.int32)
        else:
            groups   = np.ctypeslib.as_array(ia.groups,   shape=(count * gsz,)).copy().reshape(count, gsz)
            type_ids = np.ctypeslib.as_array(ia.type_ids, shape=(count,)).copy()
        tnames = [ia.type_names[i].decode() for i in range(ia.num_types)]
        return {'groups': groups, 'type_ids': type_ids, 'type_names': tnames}

    bonds_dict     = _interaction(s.bonds)
    angles_dict    = _interaction(s.angles)
    dihedrals_dict = _interaction(s.dihedrals)

    # --- box ---
    box = np.array([s.box[0], s.box[1], s.box[2]], dtype=np.float64)

    # --- UC3B-specific arrays ---
    nc = s.num_crossover_particles
    crossover_particles = (
        np.ctypeslib.as_array(s.crossover_particles, shape=(nc,)).copy()
        if nc > 0 else np.empty((0,), dtype=np.int32)
    )

    ns = s.num_soft_particles
    soft_particles = (
        np.ctypeslib.as_array(s.soft_particles, shape=(ns,)).copy()
        if ns > 0 else np.empty((0,), dtype=np.int32)
    )

    # --- LJ pairs ---
    nlj = s.num_lj_pairs
    lj_pairs = []
    for i in range(nlj):
        pair = s.lj_pairs[i]
        cat  = s.lj_category[i]
        lj_pairs.append((
            pair.type_a.decode() if pair.type_a else '',
            pair.type_b.decode() if pair.type_b else '',
            cat,
        ))

    return {
        'particles':           particles_dict,
        'bonds':               bonds_dict,
        'angles':              angles_dict,
        'dihedrals':           dihedrals_dict,
        'box':                 box,
        'crossover_particles': crossover_particles,
        'soft_particles':      soft_particles,
        'lj_pairs':            lj_pairs,
    }

# ---------------------------------------------------------------------------
# Public convenience functions
# ---------------------------------------------------------------------------

def build_uc3b(json_path):
    """Full pipeline: cadnano JSON → UC3B snapshot as Python dict of numpy arrays.

    Parameters
    ----------
    json_path : str
        Path to a cadnano JSON design file.

    Returns
    -------
    dict with keys:
        particles, bonds, angles, dihedrals, box,
        crossover_particles, soft_particles, lj_pairs
    """
    path_bytes = os.fsencode(os.path.abspath(json_path))
    snap_ptr = _lib.origami_from_json_uc3b(path_bytes)
    try:
        result = _snapshot_to_dict(snap_ptr)
    finally:
        _lib.origami_free_snapshot(snap_ptr)
    return result


def build_rb(json_path):
    """Full pipeline: cadnano JSON → RB snapshot as Python dict of numpy arrays.

    Parameters
    ----------
    json_path : str
        Path to a cadnano JSON design file.

    Returns
    -------
    dict with keys:
        particles, bonds, angles, dihedrals, box,
        crossover_particles, soft_particles, lj_pairs
    """
    path_bytes = os.fsencode(os.path.abspath(json_path))
    snap_ptr = _lib.origami_from_json_rb(path_bytes)
    try:
        result = _snapshot_to_dict(snap_ptr)
    finally:
        _lib.origami_free_snapshot(snap_ptr)
    return result


# ---------------------------------------------------------------------------
# Step-by-step pipeline (for users who need intermediate data)
# ---------------------------------------------------------------------------

def parse_json(json_path):
    """Parse cadnano JSON → opaque CadnanoDesign pointer (c_void_p).

    Caller is responsible for calling free_design() when done.
    """
    path_bytes = os.fsencode(os.path.abspath(json_path))
    ptr = _lib.origami_parse_json(path_bytes)
    if not ptr:
        raise RuntimeError(f"origami_parse_json returned NULL for {json_path!r}")
    return ptr


def compute_coords(design_ptr):
    """CadnanoDesign → LatticeCoords opaque pointer.

    Caller is responsible for calling free_coords() when done.
    """
    ptr = _lib.origami_compute_coords(design_ptr)
    if not ptr:
        raise RuntimeError("origami_compute_coords returned NULL")
    return ptr


def build_topology(design_ptr, coords_ptr):
    """(CadnanoDesign, LatticeCoords) → OrigamiTopology opaque pointer.

    Caller is responsible for calling free_topology() when done.
    """
    ptr = _lib.origami_build_topology(design_ptr, coords_ptr)
    if not ptr:
        raise RuntimeError("origami_build_topology returned NULL")
    return ptr


def free_design(ptr):
    _lib.origami_free_design(ptr)


def free_coords(ptr):
    _lib.origami_free_coords(ptr)


def free_topology(ptr):
    _lib.origami_free_topology(ptr)


def free_snapshot(snap_ptr):
    _lib.origami_free_snapshot(snap_ptr)
