/* sim_prep.c — Generate HOOMD snapshots from topology */

#define _POSIX_C_SOURCE 200809L

#include "origami.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ── Dynamic array helpers ───────────────────────────────────── */

typedef struct {
    int *data;
    int count, cap;
} IntVec;

static void ivec_init(IntVec *v) { v->data = NULL; v->count = v->cap = 0; }
static void ivec_push(IntVec *v, int val) {
    if (v->count >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        v->data = realloc(v->data, (size_t)v->cap * sizeof(int));
    }
    v->data[v->count++] = val;
}
static void ivec_free(IntVec *v) { free(v->data); v->data = NULL; v->count = v->cap = 0; }

typedef struct {
    double *data;
    int count, cap;
} DblVec;

static void dvec_init(DblVec *v) { v->data = NULL; v->count = v->cap = 0; }
static void dvec_push(DblVec *v, double val) {
    if (v->count >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 256;
        v->data = realloc(v->data, (size_t)v->cap * sizeof(double));
    }
    v->data[v->count++] = val;
}
static void dvec_free(DblVec *v) { free(v->data); v->data = NULL; v->count = v->cap = 0; }

/* String vector for type names */
typedef struct {
    char **data;
    int count, cap;
} StrVec;

static void svec_init(StrVec *v) { v->data = NULL; v->count = v->cap = 0; }
static int svec_find_or_add(StrVec *v, const char *s) {
    for (int i = 0; i < v->count; i++) {
        if (strcmp(v->data[i], s) == 0) return i;
    }
    if (v->count >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 32;
        v->data = realloc(v->data, (size_t)v->cap * sizeof(char *));
    }
    v->data[v->count] = strdup(s);
    return v->count++;
}
static void svec_free(StrVec *v) {
    if (v->data) {
        for (int i = 0; i < v->count; i++) free(v->data[i]);
        free(v->data);
    }
    v->data = NULL; v->count = v->cap = 0;
}

/* ── Tuple-keyed hash map for angle/dihedral deduplication ────── */
/* Mimics Python dict semantics: last-write-wins on tuple key.
   The ORDER of the tuple is significant — (a,b,c) != (c,b,a). */

typedef struct {
    int64_t key;     /* hash of tuple */
    int k0, k1, k2, k3; /* actual values for collision check (k3 unused for angles) */
    int index;       /* index into the groups vec (div group_size for element idx) */
    uint8_t used;
    uint8_t tuple_len; /* 3 or 4 */
} TupleMapEntry;

typedef struct {
    TupleMapEntry *entries;
    int cap;         /* power of 2 */
    int count;
    int tuple_len;
} TupleMap;

static void tmap_init(TupleMap *m, int tuple_len) {
    m->cap = 1024;
    m->count = 0;
    m->tuple_len = tuple_len;
    m->entries = calloc((size_t)m->cap, sizeof(TupleMapEntry));
}

static void tmap_free(TupleMap *m) {
    free(m->entries);
    m->entries = NULL;
    m->cap = m->count = 0;
}

static int64_t tmap_hash(int a, int b, int c, int d, int tuple_len) {
    /* FNV-1a-ish mix */
    uint64_t h = 1469598103934665603ULL;
    h ^= (uint32_t)a; h *= 1099511628211ULL;
    h ^= (uint32_t)b; h *= 1099511628211ULL;
    h ^= (uint32_t)c; h *= 1099511628211ULL;
    if (tuple_len == 4) {
        h ^= (uint32_t)d; h *= 1099511628211ULL;
    }
    /* Avoid zero as "unused" marker */
    if (h == 0) h = 1;
    return (int64_t)h;
}

static void tmap_rehash(TupleMap *m);

/* Returns index of entry (always >=0). Sets *is_new = 1 if newly inserted. */
static int tmap_upsert(TupleMap *m, int a, int b, int c, int d, int *is_new) {
    if (m->count * 2 >= m->cap) tmap_rehash(m);

    int64_t key = tmap_hash(a, b, c, d, m->tuple_len);
    uint32_t mask = (uint32_t)m->cap - 1;
    uint32_t slot = (uint32_t)key & mask;

    while (m->entries[slot].used) {
        TupleMapEntry *e = &m->entries[slot];
        if (e->key == key &&
            e->k0 == a && e->k1 == b && e->k2 == c &&
            (m->tuple_len == 3 || e->k3 == d)) {
            *is_new = 0;
            return e->index;
        }
        slot = (slot + 1) & mask;
    }

    /* New entry */
    m->entries[slot].used = 1;
    m->entries[slot].key = key;
    m->entries[slot].k0 = a;
    m->entries[slot].k1 = b;
    m->entries[slot].k2 = c;
    m->entries[slot].k3 = d;
    m->entries[slot].tuple_len = (uint8_t)m->tuple_len;
    m->entries[slot].index = m->count;
    m->count++;
    *is_new = 1;
    return m->entries[slot].index;
}

static void tmap_rehash(TupleMap *m) {
    int old_cap = m->cap;
    TupleMapEntry *old = m->entries;
    m->cap *= 2;
    m->entries = calloc((size_t)m->cap, sizeof(TupleMapEntry));
    uint32_t mask = (uint32_t)m->cap - 1;
    for (int i = 0; i < old_cap; i++) {
        if (!old[i].used) continue;
        uint32_t slot = (uint32_t)old[i].key & mask;
        while (m->entries[slot].used) slot = (slot + 1) & mask;
        m->entries[slot] = old[i];
    }
    free(old);
}

/* Add an angle or dihedral with dedup semantics matching Python dict.
   On duplicate: the type_id at the existing index is overwritten.
   On new: appended to groups+type_ids vecs. */
static void add_angle_dedup(TupleMap *m, IntVec *groups, IntVec *type_ids,
                            int a, int b, int c, int tid) {
    int is_new;
    int idx = tmap_upsert(m, a, b, c, 0, &is_new);
    if (is_new) {
        ivec_push(groups, a);
        ivec_push(groups, b);
        ivec_push(groups, c);
        ivec_push(type_ids, tid);
    } else {
        type_ids->data[idx] = tid;
    }
}

static void add_dihedral_dedup(TupleMap *m, IntVec *groups, IntVec *type_ids,
                               int a, int b, int c, int d, int tid) {
    int is_new;
    int idx = tmap_upsert(m, a, b, c, d, &is_new);
    if (is_new) {
        ivec_push(groups, a);
        ivec_push(groups, b);
        ivec_push(groups, c);
        ivec_push(groups, d);
        ivec_push(type_ids, tid);
    } else {
        type_ids->data[idx] = tid;
    }
}

/* ── Connection classification helpers ───────────────────────── */

/* Python's nucleotide chain has a null sentinel: null → first → ... → last → None.
   C closes circular oligos: last.next_nuc == first_nuc, first.prev_nuc == last_nuc.
   These helpers recover Python's "trace" semantics regardless of cycle closure. */
static int trace_prev(const OrigamiTopology *topo, int nuc_id) {
    if (nuc_id < 0) return -1;
    const Nucleotide *n = &topo->nucs[nuc_id];
    if (n->oligo_id >= 0 && topo->oligos[n->oligo_id].first_nuc == nuc_id)
        return -1;  /* first real nuc — Python prev is the null sentinel */
    return n->prev_nuc;
}

static int trace_next(const OrigamiTopology *topo, int nuc_id) {
    if (nuc_id < 0) return -1;
    const Nucleotide *n = &topo->nucs[nuc_id];
    if (n->oligo_id >= 0 && topo->oligos[n->oligo_id].last_nuc == nuc_id)
        return -1;  /* last real nuc — Python next is None */
    return n->next_nuc;
}

/* is_near_dsDNA_connection: type == CONN_TYPE_RIGID */
static int conn_is_near_dsdna(const Connection *c) {
    return c->type == CONN_TYPE_RIGID;
}

/* is_crossover: type == CONN_TYPE_CROSS */
static int conn_is_crossover(const Connection *c) {
    return c->type == CONN_TYPE_CROSS;
}

/* is_far_dsDNA_connection: matches models.py:158-188.

   A soft connection between two dsDNA groups where the partner nucleotides
   (opposite-strand bases at the same positions) satisfy one of:
     1. cur_partner is the first real nuc of its oligo trace AND
        next_partner is the last real nuc of its oligo trace
        (Python: cur_partner.prev.prev is None AND next_partner.next is None)
     2. cur_partner's trace-prev IS next_partner
        (Python: cur_partner.prev == next_partner — directly linked on the other strand)
     3. cur_partner has a reverse_connection that is a crossover
*/
static int conn_is_far_dsdna(const OrigamiTopology *topo, const Connection *c) {
    if (c->type != CONN_TYPE_SOFT) return 0;

    int fg = c->from_group, tg = c->to_group;
    if (fg < 0 || tg < 0) return 0;
    if (!topo->groups[fg].is_dsdna || !topo->groups[tg].is_dsdna) return 0;

    const Nucleotide *cur_nuc = &topo->nucs[c->from_nuc];
    const Nucleotide *next_nuc = &topo->nucs[c->to_nuc];

    const NucGroup *cur_grp = &topo->groups[fg];
    const NucGroup *next_grp = &topo->groups[tg];

    int cur_partner_id = (cur_nuc->direction == +1) ? cur_grp->nuc_rev : cur_grp->nuc_fwd;
    int next_partner_id = (next_nuc->direction == +1) ? next_grp->nuc_rev : next_grp->nuc_fwd;

    if (cur_partner_id < 0 || next_partner_id < 0) return 0;

    const Nucleotide *cur_partner = &topo->nucs[cur_partner_id];

    /* Condition 1: cur_partner is trace-first AND next_partner is trace-last */
    int cur_is_trace_first = (cur_partner->oligo_id >= 0 &&
        topo->oligos[cur_partner->oligo_id].first_nuc == cur_partner_id);
    int next_is_trace_last = (trace_next(topo, next_partner_id) < 0);
    if (cur_is_trace_first && next_is_trace_last)
        return 1;

    /* Condition 2: cur_partner's trace-prev IS next_partner */
    if (trace_prev(topo, cur_partner_id) == next_partner_id)
        return 1;

    /* Condition 3: cur_partner has a reverse connection that is a crossover */
    if (cur_partner->rev_conn >= 0 &&
        topo->conns[cur_partner->rev_conn].type == CONN_TYPE_CROSS)
        return 1;

    return 0;
}

static int conn_is_dsdna(const OrigamiTopology *topo, const Connection *c) {
    return conn_is_near_dsdna(c) || conn_is_far_dsdna(topo, c);
}

/* is_nick: dsDNA connection AND pair nucleotide of current has no reverse connection */
static int conn_is_nick(const OrigamiTopology *topo, const Connection *c) {
    if (!conn_is_dsdna(topo, c)) return 0;
    int pair_id = topo->nucs[c->from_nuc].pair_nuc;
    if (pair_id < 0) return 0;
    return topo->nucs[pair_id].rev_conn < 0;
}

/* ── RB Snapshot ─────────────────────────────────────────────── */

HoomdSnapshot *origami_build_rb_snapshot(OrigamiTopology *topo) {
    HoomdSnapshot *snap = calloc(1, sizeof(HoomdSnapshot));

    /* --- Particle arrays (built incrementally) --- */
    DblVec positions, charges, diameters, moment_inertia;
    IntVec type_ids;
    StrVec type_names;

    dvec_init(&positions);
    dvec_init(&charges);
    dvec_init(&diameters);
    dvec_init(&moment_inertia);
    ivec_init(&type_ids);
    svec_init(&type_names);

    int particle_id = 0;

    /* 1. Rigid body centers */
    for (int ri = 0; ri < topo->num_rigid; ri++) {
        OrigamiBody *rb = &topo->rigid[ri];
        char tname[64];
        snprintf(tname, sizeof(tname), "rigidbody.%d", particle_id);
        int tid = svec_find_or_add(&type_names, tname);

        dvec_push(&positions, rb->com[0]);
        dvec_push(&positions, rb->com[1]);
        dvec_push(&positions, rb->com[2]);
        ivec_push(&type_ids, tid);
        dvec_push(&charges, 1.0);
        dvec_push(&diameters, 2.0);
        dvec_push(&moment_inertia, rb->moment_inertia[0]);
        dvec_push(&moment_inertia, rb->moment_inertia[1]);
        dvec_push(&moment_inertia, rb->moment_inertia[2]);

        particle_id++;
    }

    /* Add phosphate, base, dummy type names */
    int phosphate_tid = svec_find_or_add(&type_names, "phosphate");
    int base_tid = svec_find_or_add(&type_names, "base");
    int dummy_tid = svec_find_or_add(&type_names, "dummy");

    /* 2. Soft body particles (phosphate + base per soft body) */
    for (int si = 0; si < topo->num_soft; si++) {
        OrigamiBody *sb = &topo->soft[si];
        int gi = sb->group_ids[0];
        NucGroup *g = &topo->groups[gi];

        /* Get the nucleotide: prefer rev, then fwd (matches Python: nucleotides[-1] or nucleotides[+1]) */
        int nuc_id = (g->nuc_rev >= 0) ? g->nuc_rev : g->nuc_fwd;
        if (nuc_id < 0) continue;

        Nucleotide *nuc = &topo->nucs[nuc_id];

        /* Phosphate particle */
        nuc->rb_pid_phosphate = particle_id;
        dvec_push(&positions, nuc->pos_phosphate[0]);
        dvec_push(&positions, nuc->pos_phosphate[1]);
        dvec_push(&positions, nuc->pos_phosphate[2]);
        ivec_push(&type_ids, phosphate_tid);
        dvec_push(&charges, 0.0);
        dvec_push(&diameters, 0.6);
        dvec_push(&moment_inertia, 1.0);
        dvec_push(&moment_inertia, 1.0);
        dvec_push(&moment_inertia, 1.0);
        particle_id++;

        /* Base particle */
        nuc->rb_pid_base = particle_id;
        dvec_push(&positions, nuc->pos_base[0]);
        dvec_push(&positions, nuc->pos_base[1]);
        dvec_push(&positions, nuc->pos_base[2]);
        ivec_push(&type_ids, base_tid);
        dvec_push(&charges, 0.0);
        dvec_push(&diameters, 0.3);
        dvec_push(&moment_inertia, 1.0);
        dvec_push(&moment_inertia, 1.0);
        dvec_push(&moment_inertia, 1.0);
        particle_id++;
    }

    /* 3. Dummy particle at origin */
    dvec_push(&positions, 0.0);
    dvec_push(&positions, 0.0);
    dvec_push(&positions, 0.0);
    ivec_push(&type_ids, dummy_tid);
    dvec_push(&charges, 0.0);
    dvec_push(&diameters, 1.0);
    dvec_push(&moment_inertia, 1.0);
    dvec_push(&moment_inertia, 1.0);
    dvec_push(&moment_inertia, 1.0);
    particle_id++;

    /* 4. Constituent particles for rigid bodies */
    for (int ri = 0; ri < topo->num_rigid; ri++) {
        OrigamiBody *rb = &topo->rigid[ri];

        for (int j = 0; j < rb->num_groups; j++) {
            int gi = rb->group_ids[j];
            NucGroup *g = &topo->groups[gi];

            int directions[] = {-1, +1};
            for (int di = 0; di < 2; di++) {
                int nuc_id = (directions[di] == -1) ? g->nuc_rev : g->nuc_fwd;
                if (nuc_id < 0) continue;

                Nucleotide *nuc = &topo->nucs[nuc_id];
                nuc->rb_pid_phosphate = particle_id;

                dvec_push(&positions, nuc->pos_phosphate[0]);
                dvec_push(&positions, nuc->pos_phosphate[1]);
                dvec_push(&positions, nuc->pos_phosphate[2]);
                /* Note: constituent particles don't need type_ids in main array,
                   but we track them for consistency. They use phosphate type. */
                ivec_push(&type_ids, phosphate_tid);
                dvec_push(&charges, 0.0);
                dvec_push(&diameters, 0.6);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);

                particle_id++;
            }

            /* Base particle for this group */
            int base_nuc_id = (g->nuc_rev >= 0) ? g->nuc_rev : g->nuc_fwd;
            if (base_nuc_id >= 0) {
                Nucleotide *base_nuc = &topo->nucs[base_nuc_id];
                /* Set base pid for all nucleotides in this group */
                if (g->nuc_rev >= 0) topo->nucs[g->nuc_rev].rb_pid_base = particle_id;
                if (g->nuc_fwd >= 0) topo->nucs[g->nuc_fwd].rb_pid_base = particle_id;

                dvec_push(&positions, base_nuc->pos_base[0]);
                dvec_push(&positions, base_nuc->pos_base[1]);
                dvec_push(&positions, base_nuc->pos_base[2]);
                ivec_push(&type_ids, base_tid);
                dvec_push(&charges, 0.0);
                dvec_push(&diameters, 0.3);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);

                particle_id++;
            }
        }
    }

    /* --- Fill particle arrays --- */
    snap->particles.num_particles = particle_id;
    snap->particles.positions = positions.data; positions.data = NULL;
    snap->particles.type_ids = type_ids.data; type_ids.data = NULL;
    snap->particles.charges = charges.data; charges.data = NULL;
    snap->particles.diameters = diameters.data; diameters.data = NULL;
    snap->particles.moment_inertia = moment_inertia.data; moment_inertia.data = NULL;
    snap->particles.type_names = type_names.data; type_names.data = NULL;
    snap->particles.num_types = type_names.count;

    /* --- Bonds --- */
    IntVec bond_groups, bond_type_ids;
    StrVec bond_type_names;
    ivec_init(&bond_groups);
    ivec_init(&bond_type_ids);
    svec_init(&bond_type_names);

    /* Interbody bonds: for each forward connection where type==SOFT and
       the two nucleotides belong to different rigid bodies */
    for (int ci = 0; ci < topo->num_conns; ci++) {
        Connection *c = &topo->conns[ci];
        if (!c->is_forward) continue;
        if (c->type != CONN_TYPE_SOFT) continue;

        Nucleotide *cur = &topo->nucs[c->from_nuc];
        Nucleotide *next = &topo->nucs[c->to_nuc];

        int cur_rb = cur->rigid_body_id;
        int next_rb = next->rigid_body_id;

        /* Check if connecting different bodies (rigid body IDs differ,
           or one is soft i.e. -1) */
        if (cur_rb != next_rb) {
            int cur_pid = cur->rb_pid_phosphate;
            int next_pid = next->rb_pid_phosphate;
            if (cur_pid >= 0 && next_pid >= 0) {
                int tid = svec_find_or_add(&bond_type_names, "interbody");
                ivec_push(&bond_groups, cur_pid);
                ivec_push(&bond_groups, next_pid);
                ivec_push(&bond_type_ids, tid);
            }
        }
    }

    /* P-B bonds for soft bodies */
    for (int si = 0; si < topo->num_soft; si++) {
        OrigamiBody *sb = &topo->soft[si];
        int gi = sb->group_ids[0];
        NucGroup *g = &topo->groups[gi];

        int nuc_id = (g->nuc_rev >= 0) ? g->nuc_rev : g->nuc_fwd;
        if (nuc_id < 0) continue;

        Nucleotide *nuc = &topo->nucs[nuc_id];
        int p_id = nuc->rb_pid_phosphate;
        int b_id = nuc->rb_pid_base;

        if (p_id >= 0 && b_id >= 0) {
            int tid = svec_find_or_add(&bond_type_names, "p-b");
            ivec_push(&bond_groups, p_id);
            ivec_push(&bond_groups, b_id);
            ivec_push(&bond_type_ids, tid);
        }
    }

    snap->bonds.count = bond_type_ids.count;
    snap->bonds.group_size = 2;
    snap->bonds.groups = bond_groups.data; bond_groups.data = NULL;
    snap->bonds.type_ids = bond_type_ids.data; bond_type_ids.data = NULL;
    snap->bonds.type_names = bond_type_names.data; bond_type_names.data = NULL;
    snap->bonds.num_types = bond_type_names.count;

    /* No angles or dihedrals for RB snapshot */
    snap->angles.count = 0;
    snap->angles.group_size = 3;
    snap->dihedrals.count = 0;
    snap->dihedrals.group_size = 4;

    /* Box */
    snap->box[0] = topo->box[0];
    snap->box[1] = topo->box[1];
    snap->box[2] = topo->box[2];

    /* No UC3B-specific data */
    snap->crossover_particles = NULL;
    snap->num_crossover_particles = 0;
    snap->soft_particles = NULL;
    snap->num_soft_particles = 0;
    snap->lj_pairs = NULL;
    snap->lj_category = NULL;
    snap->num_lj_pairs = 0;

    /* Cleanup any leftover vecs */
    ivec_free(&type_ids);
    dvec_free(&positions);
    dvec_free(&charges);
    dvec_free(&diameters);
    dvec_free(&moment_inertia);
    svec_free(&type_names);
    ivec_free(&bond_groups);
    ivec_free(&bond_type_ids);
    svec_free(&bond_type_names);

    return snap;
}

/* ── UC3B Snapshot ───────────────────────────────────────────── */

HoomdSnapshot *origami_build_uc3b_snapshot(OrigamiTopology *topo) {
    HoomdSnapshot *snap = calloc(1, sizeof(HoomdSnapshot));

    /* --- Phase 1: Particles (prepare_uc3b_particles) --- */
    DblVec positions, charges, diameters, moment_inertia;
    IntVec type_ids;
    StrVec type_names;

    dvec_init(&positions);
    dvec_init(&charges);
    dvec_init(&diameters);
    dvec_init(&moment_inertia);
    ivec_init(&type_ids);
    svec_init(&type_names);

    int particle_id = 0;

    /* Iterate over all bodies: rigid then soft (matches Python: rigid_bodies + soft_bodies) */
    int total_bodies = topo->num_rigid + topo->num_soft;
    for (int bi = 0; bi < total_bodies; bi++) {
        OrigamiBody *body;
        if (bi < topo->num_rigid)
            body = &topo->rigid[bi];
        else
            body = &topo->soft[bi - topo->num_rigid];

        for (int j = 0; j < body->num_groups; j++) {
            int gi = body->group_ids[j];
            NucGroup *g = &topo->groups[gi];
            if (!g->valid) continue;

            int vh_id = g->vh;

            /* Determine type names */
            char phosphate_type[64], base_type[64];

            if (g->is_dsdna) {
                /* dsDNA: use body 0 as placeholder (matches Python line 417-418) */
                snprintf(phosphate_type, sizeof(phosphate_type), "phosphate.0.-1");
                snprintf(base_type, sizeof(base_type), "base.0.%d", vh_id % 2);
            } else {
                /* ssDNA */
                snprintf(phosphate_type, sizeof(phosphate_type), "phosphate.-1.-1");
                snprintf(base_type, sizeof(base_type), "base.-1.-1");
            }

            int p_tid = svec_find_or_add(&type_names, phosphate_type);
            int b_tid = svec_find_or_add(&type_names, base_type);

            /* Create phosphate particles for each direction */
            int last_nuc_id = -1; /* track last nucleotide for base coord fallback */
            int directions[] = {-1, +1};
            for (int di = 0; di < 2; di++) {
                int nuc_id = (directions[di] == -1) ? g->nuc_rev : g->nuc_fwd;
                if (nuc_id < 0) continue;

                Nucleotide *nuc = &topo->nucs[nuc_id];
                nuc->uc3b_pid_phosphate = particle_id;

                dvec_push(&positions, nuc->pos_phosphate[0]);
                dvec_push(&positions, nuc->pos_phosphate[1]);
                dvec_push(&positions, nuc->pos_phosphate[2]);
                ivec_push(&type_ids, p_tid);
                dvec_push(&charges, -1.0);
                dvec_push(&diameters, 0.6);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);

                last_nuc_id = nuc_id;
                particle_id++;
            }

            /* Base particle (one per group) - use last nucleotide's base coord */
            if (last_nuc_id >= 0) {
                Nucleotide *base_nuc = &topo->nucs[last_nuc_id];

                dvec_push(&positions, base_nuc->pos_base[0]);
                dvec_push(&positions, base_nuc->pos_base[1]);
                dvec_push(&positions, base_nuc->pos_base[2]);
                ivec_push(&type_ids, b_tid);
                dvec_push(&charges, 0.0);
                dvec_push(&diameters, 0.3);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);
                dvec_push(&moment_inertia, 1.0);

                /* Set uc3b_pid_base for all nucleotides in this group */
                if (g->nuc_rev >= 0) topo->nucs[g->nuc_rev].uc3b_pid_base = particle_id;
                if (g->nuc_fwd >= 0) topo->nucs[g->nuc_fwd].uc3b_pid_base = particle_id;

                particle_id++;
            }
        }
    }

    snap->particles.num_particles = particle_id;
    snap->particles.positions = positions.data; positions.data = NULL;
    snap->particles.type_ids = type_ids.data; type_ids.data = NULL;
    snap->particles.charges = charges.data; charges.data = NULL;
    snap->particles.diameters = diameters.data; diameters.data = NULL;
    snap->particles.moment_inertia = moment_inertia.data; moment_inertia.data = NULL;
    snap->particles.type_names = type_names.data; type_names.data = NULL;
    snap->particles.num_types = type_names.count;

    /* --- Phase 2: Bonds (prepare_uc3b_harmonic_bonds) --- */
    IntVec bond_groups, bond_type_ids;
    StrVec bond_type_names;
    ivec_init(&bond_groups);
    ivec_init(&bond_type_ids);
    svec_init(&bond_type_names);

    IntVec crossover_particles, soft_particles_vec;
    ivec_init(&crossover_particles);
    ivec_init(&soft_particles_vec);

    /* Walk all oligos */
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int cur = ol->first_nuc;
        int steps = 0;
        int max_steps = topo->num_nucs + 1;

        while (cur >= 0 && steps < max_steps) {
            Nucleotide *cn = &topo->nucs[cur];
            if (!cn->valid) {
                cur = cn->next_nuc;
                if (ol->is_circular && cur == ol->first_nuc) break;
                steps++;
                continue;
            }

            /* 1. Forward connection bonds */
            if (cn->fwd_conn >= 0) {
                Connection *fc = &topo->conns[cn->fwd_conn];
                if (fc->is_forward) {
                    int cur_p = cn->uc3b_pid_phosphate;
                    int next_p = topo->nucs[fc->to_nuc].uc3b_pid_phosphate;
                    int cur_b = cn->uc3b_pid_base;
                    int next_b = topo->nucs[fc->to_nuc].uc3b_pid_base;

                    const char *pp_type = NULL;
                    const char *bb_type = NULL;

                    if (conn_is_near_dsdna(fc)) {
                        pp_type = "p-p-rigid-near";
                        bb_type = "b-b-near";
                    } else if (conn_is_far_dsdna(topo, fc)) {
                        pp_type = "p-p-rigid-far";
                        bb_type = "b-b-far";
                    } else if (conn_is_crossover(fc)) {
                        pp_type = "p-p-cross";
                        bb_type = "b-b-cross";
                        ivec_push(&crossover_particles, cur_p);
                        ivec_push(&crossover_particles, next_p);
                    } else {
                        /* Soft connection */
                        if (fc->pp_distance > topo->soft_far_distance_cutoff)
                            pp_type = "p-p-soft-far";
                        else
                            pp_type = "p-p-soft-near";

                        ivec_push(&soft_particles_vec, cur_p);
                        ivec_push(&soft_particles_vec, next_p);
                    }

                    if (pp_type && cur_p >= 0 && next_p >= 0) {
                        int tid = svec_find_or_add(&bond_type_names, pp_type);
                        ivec_push(&bond_groups, cur_p);
                        ivec_push(&bond_groups, next_p);
                        ivec_push(&bond_type_ids, tid);
                    }

                    if (bb_type && cur_b >= 0 && next_b >= 0) {
                        int tid = svec_find_or_add(&bond_type_names, bb_type);
                        ivec_push(&bond_groups, cur_b);
                        ivec_push(&bond_groups, next_b);
                        ivec_push(&bond_type_ids, tid);
                    }
                }
            }

            /* 2. P-B bond for this nucleotide */
            {
                int p_id = cn->uc3b_pid_phosphate;
                int b_id = cn->uc3b_pid_base;
                if (p_id >= 0 && b_id >= 0) {
                    int tid = svec_find_or_add(&bond_type_names, "p-b");
                    ivec_push(&bond_groups, p_id);
                    ivec_push(&bond_groups, b_id);
                    ivec_push(&bond_type_ids, tid);
                }
            }

            /* Advance */
            int next = cn->next_nuc;
            if (ol->is_circular && next == ol->first_nuc) break;
            cur = next;
            steps++;
        }
    }

    snap->bonds.count = bond_type_ids.count;
    snap->bonds.group_size = 2;
    snap->bonds.groups = bond_groups.data; bond_groups.data = NULL;
    snap->bonds.type_ids = bond_type_ids.data; bond_type_ids.data = NULL;
    snap->bonds.type_names = bond_type_names.data; bond_type_names.data = NULL;
    snap->bonds.num_types = bond_type_names.count;

    snap->crossover_particles = crossover_particles.data; crossover_particles.data = NULL;
    snap->num_crossover_particles = crossover_particles.count;
    snap->soft_particles = soft_particles_vec.data; soft_particles_vec.data = NULL;
    snap->num_soft_particles = soft_particles_vec.count;

    /* --- Phase 3: Dihedrals + angles from dihedrals (prepare_uc3b_harmonic_dihedrals) --- */
    /* NOTE: Python calls dihedrals FIRST (which also initializes angles), then angles.
       We follow the same order. */

    IntVec dih_groups, dih_type_ids;
    StrVec dih_type_names;
    ivec_init(&dih_groups);
    ivec_init(&dih_type_ids);
    svec_init(&dih_type_names);

    IntVec ang_groups, ang_type_ids;
    StrVec ang_type_names;
    ivec_init(&ang_groups);
    ivec_init(&ang_type_ids);
    svec_init(&ang_type_names);

    /* Dedup maps: mirror Python dict semantics (last-write-wins on tuple key) */
    TupleMap ang_map, dih_map;
    tmap_init(&ang_map, 3);
    tmap_init(&dih_map, 4);

    /* Walk all oligos for dihedrals */
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int cur = ol->first_nuc;
        int steps = 0;
        int max_steps = topo->num_nucs + 1;

        while (cur >= 0 && steps < max_steps) {
            Nucleotide *cn = &topo->nucs[cur];
            if (!cn->valid) {
                cur = cn->next_nuc;
                if (ol->is_circular && cur == ol->first_nuc) break;
                steps++;
                continue;
            }

            if (cn->fwd_conn >= 0) {
                Connection *fc = &topo->conns[cn->fwd_conn];
                if (fc->is_forward) {
                    int next_nuc_id = fc->to_nuc;
                    Nucleotide *nn = &topo->nucs[next_nuc_id];

                    int cur_p = cn->uc3b_pid_phosphate;
                    int cur_b = cn->uc3b_pid_base;
                    int next_p = nn->uc3b_pid_phosphate;
                    int next_b = nn->uc3b_pid_base;

                    /* Both groups must be dsDNA for dihedrals */
                    int cur_gi = cn->group_id;
                    int next_gi = nn->group_id;

                    if (cur_gi >= 0 && next_gi >= 0 &&
                        topo->groups[cur_gi].is_dsdna && topo->groups[next_gi].is_dsdna) {

                        /* Get pair nucleotides */
                        int cur_pair_id = cn->pair_nuc;
                        int next_pair_id = nn->pair_nuc;

                        int cur_pair_p = -1, next_pair_p = -1;
                        if (cur_pair_id >= 0)
                            cur_pair_p = topo->nucs[cur_pair_id].uc3b_pid_phosphate;
                        if (next_pair_id >= 0)
                            next_pair_p = topo->nucs[next_pair_id].uc3b_pid_phosphate;

                        const char *dih_type = NULL;
                        const char *ang_type = NULL;
                        int nick = conn_is_nick(topo, fc);

                        if (conn_is_near_dsdna(fc)) {
                            dih_type = nick ? "backbone-dihedral-near-nick" : "backbone-dihedral-near";
                            ang_type = nick ? "b-b-p-angle-near-nick" : "b-b-p-angle-near";
                        } else if (conn_is_far_dsdna(topo, fc)) {
                            dih_type = nick ? "backbone-dihedral-far-nick" : "backbone-dihedral-far";
                            ang_type = nick ? "b-b-p-angle-far-nick" : "b-b-p-angle-far";
                        } else if (conn_is_crossover(fc)) {
                            dih_type = "b-b-cross-dihedral";
                        }

                        /* Near/far backbone dihedrals */
                        if (dih_type && strcmp(dih_type, "b-b-cross-dihedral") != 0) {
                            /* Two dihedrals */
                            int tid = svec_find_or_add(&dih_type_names, dih_type);

                            add_dihedral_dedup(&dih_map, &dih_groups, &dih_type_ids,
                                               cur_p, cur_b, next_b, next_p, tid);

                            if (next_pair_p >= 0 && cur_pair_p >= 0) {
                                add_dihedral_dedup(&dih_map, &dih_groups, &dih_type_ids,
                                                   next_pair_p, next_b, cur_b, cur_pair_p, tid);
                            }

                            /* Four b-b-p angles */
                            if (ang_type) {
                                int atid = svec_find_or_add(&ang_type_names, ang_type);

                                /* (cur_b, next_b, next_p) */
                                add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                cur_b, next_b, next_p, atid);

                                /* (next_b, cur_b, cur_p) */
                                add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                next_b, cur_b, cur_p, atid);

                                /* (cur_b, next_b, next_pair_p) */
                                if (next_pair_p >= 0) {
                                    add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                    cur_b, next_b, next_pair_p, atid);
                                }

                                /* (next_b, cur_b, cur_pair_p) */
                                if (cur_pair_p >= 0) {
                                    add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                    next_b, cur_b, cur_pair_p, atid);
                                }
                            }
                        } else if (dih_type && strcmp(dih_type, "b-b-cross-dihedral") == 0) {
                            /* Cross-over dihedral */
                            /* Need previous base (from reverse connection) and next2 base */
                            int prev_b = -1, next2_b = -1;
                            if (cn->rev_conn >= 0) {
                                Connection *rc = &topo->conns[cn->rev_conn];
                                int prev_nuc = rc->to_nuc;
                                if (prev_nuc >= 0)
                                    prev_b = topo->nucs[prev_nuc].uc3b_pid_base;
                            }
                            if (nn->fwd_conn >= 0) {
                                Connection *nfc = &topo->conns[nn->fwd_conn];
                                int next2_nuc = nfc->to_nuc;
                                if (next2_nuc >= 0)
                                    next2_b = topo->nucs[next2_nuc].uc3b_pid_base;
                            }

                            /* Departure angle: (cur_p, cur_b, next_p) */
                            {
                                int atid = svec_find_or_add(&ang_type_names, "p-p-cross-angle-departure");
                                add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                cur_p, cur_b, next_p, atid);
                            }

                            /* Arrival angle: (cur_p, next_b, next_p) */
                            {
                                int atid = svec_find_or_add(&ang_type_names, "p-p-cross-angle-arrival");
                                add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                                cur_p, next_b, next_p, atid);
                            }

                            /* Cross dihedral: (prev_b, cur_b, next_b, next2_b) */
                            if (prev_b >= 0 && next2_b >= 0) {
                                int tid = svec_find_or_add(&dih_type_names, dih_type);
                                add_dihedral_dedup(&dih_map, &dih_groups, &dih_type_ids,
                                                   prev_b, cur_b, next_b, next2_b, tid);
                            }
                        }
                    }
                }
            }

            int next = cn->next_nuc;
            if (ol->is_circular && next == ol->first_nuc) break;
            cur = next;
            steps++;
        }
    }

    /* --- Phase 4: Angles (prepare_uc3b_harmonic_angles) --- */

    /* 4a. Axis angles (base-base-base) */
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int cur = ol->first_nuc;
        int steps = 0;
        int max_steps = topo->num_nucs + 1;

        while (cur >= 0 && steps < max_steps) {
            Nucleotide *cn = &topo->nucs[cur];
            if (!cn->valid) {
                cur = cn->next_nuc;
                if (ol->is_circular && cur == ol->first_nuc) break;
                steps++;
                continue;
            }

            if (cn->fwd_conn >= 0 && cn->rev_conn >= 0) {
                Connection *fc = &topo->conns[cn->fwd_conn];
                Connection *rc = &topo->conns[cn->rev_conn];

                if (fc->is_forward) {
                    /* Reverse connection goes to_nuc (the source of reverse) */
                    int prev_nuc_id = rc->to_nuc;
                    int next_nuc_id = fc->to_nuc;

                    if (prev_nuc_id >= 0 && next_nuc_id >= 0) {
                        int prev_b = topo->nucs[prev_nuc_id].uc3b_pid_base;
                        int cur_b = cn->uc3b_pid_base;
                        int next_b = topo->nucs[next_nuc_id].uc3b_pid_base;

                        const char *axis_type = NULL;

                        if (conn_is_near_dsdna(fc) && conn_is_near_dsdna(rc)) {
                            axis_type = "axis-angle-near";
                            if (conn_is_nick(topo, fc) || conn_is_nick(topo, rc))
                                axis_type = "axis-angle-near-nick";
                        } else if (conn_is_dsdna(topo, fc) && conn_is_dsdna(topo, rc)) {
                            axis_type = "axis-angle-far";
                            if (conn_is_nick(topo, fc) || conn_is_nick(topo, rc))
                                axis_type = "axis-angle-far-nick";
                        } else if (conn_is_crossover(fc)) {
                            /* Check if reverse target's group is dsDNA */
                            int rev_target_group = topo->nucs[prev_nuc_id].group_id;
                            if (rev_target_group >= 0 && topo->groups[rev_target_group].is_dsdna)
                                axis_type = "b-b-cross-angle";
                        }

                        if (axis_type && prev_b >= 0 && cur_b >= 0 && next_b >= 0) {
                            int tid = svec_find_or_add(&ang_type_names, axis_type);
                            add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                            prev_b, cur_b, next_b, tid);
                        }
                    }
                }
            }

            int next = cn->next_nuc;
            if (ol->is_circular && next == ol->first_nuc) break;
            cur = next;
            steps++;
        }
    }

    /* 4b. P-B-P angles for dsDNA groups in rigid bodies */
    for (int ri = 0; ri < topo->num_rigid; ri++) {
        OrigamiBody *rb = &topo->rigid[ri];
        for (int j = 0; j < rb->num_groups; j++) {
            int gi = rb->group_ids[j];
            NucGroup *g = &topo->groups[gi];
            if (!g->valid || !g->is_dsdna) continue;
            if (g->nuc_fwd < 0 || g->nuc_rev < 0) continue;

            int fwd_p = topo->nucs[g->nuc_fwd].uc3b_pid_phosphate;
            int rev_p = topo->nucs[g->nuc_rev].uc3b_pid_phosphate;
            int b = topo->nucs[g->nuc_fwd].uc3b_pid_base;

            if (fwd_p >= 0 && rev_p >= 0 && b >= 0) {
                int tid = svec_find_or_add(&ang_type_names, "p-b-p-angle");
                add_angle_dedup(&ang_map, &ang_groups, &ang_type_ids,
                                fwd_p, b, rev_p, tid);
            }
        }
    }

    snap->angles.count = ang_type_ids.count;
    snap->angles.group_size = 3;
    snap->angles.groups = ang_groups.data; ang_groups.data = NULL;
    snap->angles.type_ids = ang_type_ids.data; ang_type_ids.data = NULL;
    snap->angles.type_names = ang_type_names.data; ang_type_names.data = NULL;
    snap->angles.num_types = ang_type_names.count;

    snap->dihedrals.count = dih_type_ids.count;
    snap->dihedrals.group_size = 4;
    snap->dihedrals.groups = dih_groups.data; dih_groups.data = NULL;
    snap->dihedrals.type_ids = dih_type_ids.data; dih_type_ids.data = NULL;
    snap->dihedrals.type_names = dih_type_names.data; dih_type_names.data = NULL;
    snap->dihedrals.num_types = dih_type_names.count;

    /* --- Phase 5: LJ map (prepare_uc3b_lj_map) --- */
    /* Parse particle type names and classify pairwise interactions */
    int ntypes = snap->particles.num_types;

    /* Count max possible pairs: ntypes*(ntypes+1)/2 + 3 (soft self-interactions) */
    int max_pairs = ntypes * (ntypes + 1) / 2 + 4;
    snap->lj_pairs = calloc((size_t)max_pairs, sizeof(*snap->lj_pairs));
    snap->lj_category = calloc((size_t)max_pairs, sizeof(int));
    int num_lj = 0;

    /* Parse type names into components */
    typedef struct { char atom[16]; int rb_id; int vh_id; } ParsedType;
    ParsedType *parsed = calloc((size_t)ntypes, sizeof(ParsedType));

    for (int i = 0; i < ntypes; i++) {
        const char *name = snap->particles.type_names[i];
        /* Format: "atom.rb_id.vh_id" */
        char atom[16] = {0};
        int rb = -2, vh = -2;
        /* Manual parse: split on '.' */
        const char *p1 = strchr(name, '.');
        if (p1) {
            int alen = (int)(p1 - name);
            if (alen > 15) alen = 15;
            memcpy(atom, name, (size_t)alen);
            atom[alen] = '\0';
            rb = atoi(p1 + 1);
            const char *p2 = strchr(p1 + 1, '.');
            if (p2) vh = atoi(p2 + 1);
        } else {
            strncpy(atom, name, 15);
            atom[15] = '\0';
        }
        memcpy(parsed[i].atom, atom, 16);
        parsed[i].rb_id = rb;
        parsed[i].vh_id = vh;
    }

    /* Self phosphate-phosphate interactions (p-p-intrin) */
    for (int i = 0; i < ntypes; i++) {
        if (strcmp(parsed[i].atom, "phosphate") == 0) {
            snap->lj_pairs[num_lj].type_a = strdup(snap->particles.type_names[i]);
            snap->lj_pairs[num_lj].type_b = strdup(snap->particles.type_names[i]);
            snap->lj_category[num_lj] = 1; /* p-p-intrin */
            num_lj++;
        }
    }

    /* Pairwise interactions */
    for (int i = 0; i < ntypes; i++) {
        for (int j = i + 1; j < ntypes; j++) {
            /* Both base, same rigid body (rb >= 0 and equal) → h-h */
            if (strcmp(parsed[i].atom, "base") == 0 && strcmp(parsed[j].atom, "base") == 0 &&
                parsed[i].rb_id >= 0 && parsed[j].rb_id >= 0 &&
                parsed[i].rb_id == parsed[j].rb_id) {
                snap->lj_pairs[num_lj].type_a = strdup(snap->particles.type_names[i]);
                snap->lj_pairs[num_lj].type_b = strdup(snap->particles.type_names[j]);
                snap->lj_category[num_lj] = 0; /* h-h */
                num_lj++;
            }
            /* Both phosphate → p-p-inter */
            else if (strcmp(parsed[i].atom, "phosphate") == 0 && strcmp(parsed[j].atom, "phosphate") == 0) {
                snap->lj_pairs[num_lj].type_a = strdup(snap->particles.type_names[i]);
                snap->lj_pairs[num_lj].type_b = strdup(snap->particles.type_names[j]);
                snap->lj_category[num_lj] = 2; /* p-p-inter */
                num_lj++;
            }
            /* One phosphate, one base → p-b */
            else if ((strcmp(parsed[i].atom, "phosphate") == 0 && strcmp(parsed[j].atom, "base") == 0) ||
                     (strcmp(parsed[i].atom, "base") == 0 && strcmp(parsed[j].atom, "phosphate") == 0)) {
                snap->lj_pairs[num_lj].type_a = strdup(snap->particles.type_names[i]);
                snap->lj_pairs[num_lj].type_b = strdup(snap->particles.type_names[j]);
                snap->lj_category[num_lj] = 3; /* p-b */
                num_lj++;
            }
        }
    }

    /* Finally add soft body self-interactions */
    /* phosphate.-1.-1 self → p-p-inter */
    snap->lj_pairs[num_lj].type_a = strdup("phosphate.-1.-1");
    snap->lj_pairs[num_lj].type_b = strdup("phosphate.-1.-1");
    snap->lj_category[num_lj] = 2; /* p-p-inter */
    num_lj++;

    /* phosphate.-1.-1 with base.-1.-1 → p-b */
    snap->lj_pairs[num_lj].type_a = strdup("phosphate.-1.-1");
    snap->lj_pairs[num_lj].type_b = strdup("base.-1.-1");
    snap->lj_category[num_lj] = 3; /* p-b */
    num_lj++;

    /* base.-1.-1 self → b-b */
    snap->lj_pairs[num_lj].type_a = strdup("base.-1.-1");
    snap->lj_pairs[num_lj].type_b = strdup("base.-1.-1");
    snap->lj_category[num_lj] = 4; /* b-b */
    num_lj++;

    snap->num_lj_pairs = num_lj;

    free(parsed);

    /* Box */
    snap->box[0] = topo->box[0];
    snap->box[1] = topo->box[1];
    snap->box[2] = topo->box[2];

    /* Cleanup */
    ivec_free(&bond_groups);
    ivec_free(&bond_type_ids);
    svec_free(&bond_type_names);
    ivec_free(&ang_groups);
    ivec_free(&ang_type_ids);
    svec_free(&ang_type_names);
    ivec_free(&dih_groups);
    ivec_free(&dih_type_ids);
    svec_free(&dih_type_names);
    tmap_free(&ang_map);
    tmap_free(&dih_map);
    ivec_free(&crossover_particles);
    ivec_free(&soft_particles_vec);
    dvec_free(&positions);
    dvec_free(&charges);
    dvec_free(&diameters);
    dvec_free(&moment_inertia);
    ivec_free(&type_ids);
    svec_free(&type_names);

    return snap;
}

/* ── Free snapshot ───────────────────────────────────────────── */

static void free_particle_arrays(ParticleArrays *p) {
    free(p->positions);
    free(p->type_ids);
    free(p->charges);
    free(p->diameters);
    free(p->moment_inertia);
    for (int i = 0; i < p->num_types; i++)
        free(p->type_names[i]);
    free(p->type_names);
}

static void free_interaction_arrays(InteractionArrays *ia) {
    free(ia->groups);
    free(ia->type_ids);
    for (int i = 0; i < ia->num_types; i++)
        free(ia->type_names[i]);
    free(ia->type_names);
}

void origami_free_snapshot(HoomdSnapshot *snap) {
    if (!snap) return;
    free_particle_arrays(&snap->particles);
    free_interaction_arrays(&snap->bonds);
    free_interaction_arrays(&snap->angles);
    free_interaction_arrays(&snap->dihedrals);
    free(snap->crossover_particles);
    free(snap->soft_particles);
    for (int i = 0; i < snap->num_lj_pairs; i++) {
        free(snap->lj_pairs[i].type_a);
        free(snap->lj_pairs[i].type_b);
    }
    free(snap->lj_pairs);
    free(snap->lj_category);
    free(snap);
}

/* ── Convenience functions ───────────────────────────────────── */

HoomdSnapshot *origami_from_json_rb(const char *filename) {
    CadnanoDesign *d = origami_parse_json(filename);
    if (!d) return NULL;
    LatticeCoords *lc = origami_compute_coords(d);
    if (!lc) { origami_free_design(d); return NULL; }
    OrigamiTopology *topo = origami_build_topology(d, lc);
    if (!topo) { origami_free_coords(lc); origami_free_design(d); return NULL; }
    HoomdSnapshot *snap = origami_build_rb_snapshot(topo);
    origami_free_topology(topo);
    origami_free_coords(lc);
    origami_free_design(d);
    return snap;
}

HoomdSnapshot *origami_from_json_uc3b(const char *filename) {
    CadnanoDesign *d = origami_parse_json(filename);
    if (!d) return NULL;
    LatticeCoords *lc = origami_compute_coords(d);
    if (!lc) { origami_free_design(d); return NULL; }
    OrigamiTopology *topo = origami_build_topology(d, lc);
    if (!topo) { origami_free_coords(lc); origami_free_design(d); return NULL; }
    HoomdSnapshot *snap = origami_build_uc3b_snapshot(topo);
    origami_free_topology(topo);
    origami_free_coords(lc);
    origami_free_design(d);
    return snap;
}
