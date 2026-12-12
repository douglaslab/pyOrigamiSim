/* origami.h — liborigami public API */
#ifndef ORIGAMI_H
#define ORIGAMI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Constants ────────────────────────────────────────────────── */

#define ORIGAMI_LATTICE_SQUARE    0
#define ORIGAMI_LATTICE_HONEYCOMB 1

#define ORIGAMI_DIR_REV  (-1)
#define ORIGAMI_DIR_FWD  (+1)

/* Connection codes */
#define CONN_CODE_BACKBONE   1   /* short-range, same VH */
#define CONN_CODE_CROSSOVER  2   /* crossover between VHs */
#define CONN_CODE_LONGRANGE  3   /* long-range */

/* Connection types */
#define CONN_TYPE_RIGID  0
#define CONN_TYPE_CROSS  1
#define CONN_TYPE_SOFT   2

/* ── VStrand (parsed from JSON) ───────────────────────────────── */

typedef struct {
    int num;            /* virtual helix ID */
    int row, col;       /* lattice grid position */
    int num_bases;      /* length of scaf/stap/skip/loop arrays */
    int (*scaf)[4];     /* [num_bases][4]: 5p_vh, 5p_idx, 3p_vh, 3p_idx */
    int (*stap)[4];     /* [num_bases][4] */
    int *skip;          /* [num_bases]: -1 = deletion, 0 = normal */
    int *loop;          /* [num_bases]: >0 = insertion count */
} VStrand;

typedef struct {
    VStrand *vstrands;
    int num_vstrands;
    int num_bases;      /* bases per helix (all same) */
    int lattice_type;   /* ORIGAMI_LATTICE_SQUARE or _HONEYCOMB */
} CadnanoDesign;

/* ── Lattice coordinates ──────────────────────────────────────── */

typedef struct {
    double axis[3];     /* helix axis position (nm) */
    double fwd[3];      /* forward phosphate position (nm) */
    double rev[3];      /* reverse phosphate position (nm) */
} LatticePoint;

typedef struct {
    LatticePoint *points;   /* [num_vstrands * num_bases] */
    int num_vstrands;
    int num_bases;
    int *vh_to_index;       /* vh_num → index in points array (sparse→dense) */
    int max_vh;             /* max virtual helix ID */
} LatticeCoords;

/* ── Nucleotide ───────────────────────────────────────────────── */

typedef struct {
    int vh, idx, direction; /* +1 forward, -1 reverse */
    double pos_base[3];
    double pos_phosphate[3];
    int next_nuc, prev_nuc;     /* indices into Nucleotide array (-1 = end) */
    int pair_nuc;               /* base-paired partner (-1 = none) */
    int group_id;               /* NucGroup index */
    int rigid_body_id;          /* RigidBody index (-1 = soft body) */
    int oligo_id;
    int insert_count;           /* 0=normal, >0=insertion, -1=skip */
    int skips_to_next;          /* consecutive skips before next valid nuc */
    uint8_t is_scaffold;
    uint8_t valid;
    int fwd_conn;               /* index into conns[] (-1 = none) */
    int rev_conn;               /* index into conns[] (-1 = none) */
    int rb_pid_phosphate, rb_pid_base;      /* RB stage particle IDs */
    int uc3b_pid_phosphate, uc3b_pid_base;  /* UC3B stage particle IDs */
} Nucleotide;

/* ── NucGroup (base-pair unit) ────────────────────────────────── */

typedef struct {
    int vh, idx;
    int nuc_fwd, nuc_rev;       /* nucleotide indices (-1 if absent) */
    uint8_t is_dsdna;
    uint8_t valid;
    uint8_t visited;
    int rigid_body_id;          /* index into rigid[] or soft[] (-1 if unassigned) */
    double base_coord[3];
} NucGroup;

/* ── Connection ───────────────────────────────────────────────── */

typedef struct {
    int from_nuc, to_nuc;       /* nucleotide indices */
    int from_group, to_group;   /* NucGroup indices */
    int code;                   /* CONN_CODE_BACKBONE/CROSSOVER/LONGRANGE */
    int type;                   /* CONN_TYPE_RIGID/CROSS/SOFT */
    int skip_difference;
    double pp_distance;         /* phosphate-phosphate distance (nm) */
    uint8_t is_nick;
    uint8_t is_forward;         /* 1=forward (5'→3'), 0=reverse */
} Connection;

/* ── RigidBody ────────────────────────────────────────────────── */

typedef struct {
    int id;
    int *group_ids;
    int num_groups;
    double com[3];              /* center of mass */
    double moment_inertia[3];
    uint8_t is_rigid;           /* 1=rigid (multi-group), 0=soft (single-group) */
} OrigamiBody;

/* ── Oligo (strand chain) ─────────────────────────────────────── */

typedef struct {
    int first_nuc;              /* index of first nucleotide (5' end) */
    int last_nuc;               /* index of last nucleotide (3' end) */
    uint8_t is_scaffold;
    uint8_t is_circular;
} Oligo;

/* ── Main topology structure ──────────────────────────────────── */

typedef struct {
    /* Nucleotides */
    Nucleotide *nucs;       int num_nucs;       int cap_nucs;
    /* Groups */
    NucGroup *groups;        int num_groups;     int cap_groups;
    /* Connections */
    Connection *conns;       int num_conns;      int cap_conns;
    /* Bodies */
    OrigamiBody *rigid;      int num_rigid;
    OrigamiBody *soft;       int num_soft;
    /* Oligos */
    Oligo *oligos;           int num_oligos;

    /* Design metadata */
    int lattice_type;
    int max_vh, max_idx;
    double rise_per_bp;         /* 1.0 nm */
    double angle_per_bp;        /* 2*PI/10.5 rad */
    double soft_far_distance_cutoff; /* 5.0 nm */

    /* Borrowed reference to lattice coordinates (caller-owned).
     * Used by the geometric crossover predicate in determine_connection_code.
     * Lifetime: must outlive the topology. */
    const LatticeCoords *coords;

    /* Box dimensions */
    double box[3];              /* Lx, Ly, Lz */
} OrigamiTopology;

/* ── HOOMD output types ───────────────────────────────────────── */

typedef struct {
    int num_particles;
    double *positions;          /* [N*3] */
    int *type_ids;              /* [N] */
    double *charges;            /* [N] */
    double *diameters;          /* [N] */
    double *moment_inertia;     /* [N*3] */
    char **type_names;          /* unique type strings */
    int num_types;
} ParticleArrays;

typedef struct {
    int count;
    int group_size;             /* 2=bonds, 3=angles, 4=dihedrals */
    int *groups;                /* [count * group_size] particle IDs */
    int *type_ids;              /* [count] */
    char **type_names;
    int num_types;
} InteractionArrays;

typedef struct {
    ParticleArrays particles;
    InteractionArrays bonds, angles, dihedrals;
    double box[3];

    /* UC3B-specific */
    int *crossover_particles;   int num_crossover_particles;
    int *soft_particles;        int num_soft_particles;

    /* LJ interaction map */
    struct {
        char *type_a, *type_b;
    } *lj_pairs;
    int *lj_category;           /* 0=h-h, 1=p-p-intrin, 2=p-p-inter, 3=p-b, 4=b-b */
    int num_lj_pairs;
} HoomdSnapshot;

/* ── Public API ───────────────────────────────────────────────── */

/* Phase 1: Parse cadnano JSON */
CadnanoDesign *origami_parse_json(const char *filename);
void origami_free_design(CadnanoDesign *design);

/* Phase 1: Compute lattice coordinates */
LatticeCoords *origami_compute_coords(const CadnanoDesign *design);
void origami_free_coords(LatticeCoords *coords);

/* Phase 2+3: Build full topology */
OrigamiTopology *origami_build_topology(const CadnanoDesign *design,
                                         const LatticeCoords *coords);
void origami_free_topology(OrigamiTopology *topo);

/* Phase 4: Generate HOOMD arrays */
HoomdSnapshot *origami_build_rb_snapshot(OrigamiTopology *topo);
HoomdSnapshot *origami_build_uc3b_snapshot(OrigamiTopology *topo);
void origami_free_snapshot(HoomdSnapshot *snap);

/* Convenience: full pipeline */
HoomdSnapshot *origami_from_json_rb(const char *filename);
HoomdSnapshot *origami_from_json_uc3b(const char *filename);

#ifdef __cplusplus
}
#endif

#endif /* ORIGAMI_H */
