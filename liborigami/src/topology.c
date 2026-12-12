/* topology.c — Build OrigamiTopology from design + coordinates
 *
 * Implements Phase 2 (oligo tracing, groups, skips, inserts) and
 * Phase 3 (connections, pair assignment, shrink, center, DFS clustering,
 *          soft body merging, box dimensions).
 */

#include "origami.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── Hash map for (vh, idx) → group_id ────────────────────────── */

typedef struct {
    int key_vh, key_idx, key_insert_id;  /* insert_id=0 for regular groups */
    int group_id;                         /* index into topo->groups */
    int occupied;
} GroupMapEntry;

typedef struct {
    GroupMapEntry *entries;
    int capacity;
} GroupMap;

static GroupMap *gmap_create(int capacity) {
    GroupMap *m = calloc(1, sizeof(GroupMap));
    if (!m) return NULL;
    m->capacity = capacity;
    m->entries = calloc((size_t)capacity, sizeof(GroupMapEntry));
    if (!m->entries) { free(m); return NULL; }
    return m;
}

static void gmap_free(GroupMap *m) {
    if (!m) return;
    free(m->entries);
    free(m);
}

static unsigned gmap_hash(int vh, int idx, int insert_id, int cap) {
    unsigned h = (unsigned)(vh * 100003 + idx * 1009 + insert_id * 37);
    return h % (unsigned)cap;
}

/* Returns group_id or -1 if not found */
static int gmap_get(GroupMap *m, int vh, int idx, int insert_id) {
    unsigned h = gmap_hash(vh, idx, insert_id, m->capacity);
    for (int i = 0; i < m->capacity; i++) {
        unsigned slot = (h + (unsigned)i) % (unsigned)m->capacity;
        GroupMapEntry *e = &m->entries[slot];
        if (!e->occupied) return -1;
        if (e->key_vh == vh && e->key_idx == idx && e->key_insert_id == insert_id)
            return e->group_id;
    }
    return -1;
}

static void gmap_put(GroupMap *m, int vh, int idx, int insert_id, int group_id) {
    unsigned h = gmap_hash(vh, idx, insert_id, m->capacity);
    for (int i = 0; i < m->capacity; i++) {
        unsigned slot = (h + (unsigned)i) % (unsigned)m->capacity;
        GroupMapEntry *e = &m->entries[slot];
        if (!e->occupied) {
            e->key_vh = vh;
            e->key_idx = idx;
            e->key_insert_id = insert_id;
            e->group_id = group_id;
            e->occupied = 1;
            return;
        }
        if (e->key_vh == vh && e->key_idx == idx && e->key_insert_id == insert_id) {
            e->group_id = group_id;
            return;
        }
    }
    /* Should not happen if capacity is sufficient */
    fprintf(stderr, "topology: group map full\n");
}

/* ── Dynamic array helpers ────────────────────────────────────── */

static void ensure_nucs(OrigamiTopology *t, int need) {
    if (t->num_nucs + need <= t->cap_nucs) return;
    int newcap = t->cap_nucs * 2;
    if (newcap < t->num_nucs + need) newcap = t->num_nucs + need;
    t->nucs = realloc(t->nucs, (size_t)newcap * sizeof(Nucleotide));
    t->cap_nucs = newcap;
}

static void ensure_groups(OrigamiTopology *t, int need) {
    if (t->num_groups + need <= t->cap_groups) return;
    int newcap = t->cap_groups * 2;
    if (newcap < t->num_groups + need) newcap = t->num_groups + need;
    t->groups = realloc(t->groups, (size_t)newcap * sizeof(NucGroup));
    t->cap_groups = newcap;
}

static void ensure_conns(OrigamiTopology *t, int need) {
    if (t->num_conns + need <= t->cap_conns) return;
    int newcap = t->cap_conns * 2;
    if (newcap < t->num_conns + need) newcap = t->num_conns + need;
    t->conns = realloc(t->conns, (size_t)newcap * sizeof(Connection));
    t->cap_conns = newcap;
}

/* ── Euclidean distance ───────────────────────────────────────── */

static double dist3(const double *a, const double *b) {
    double dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
    return sqrt(dx*dx + dy*dy + dz*dz);
}

/* ── Add a nucleotide ─────────────────────────────────────────── */

static int add_nuc(OrigamiTopology *t) {
    ensure_nucs(t, 1);
    int id = t->num_nucs++;
    Nucleotide *n = &t->nucs[id];
    memset(n, 0, sizeof(Nucleotide));
    n->next_nuc = -1;
    n->prev_nuc = -1;
    n->pair_nuc = -1;
    n->group_id = -1;
    n->rigid_body_id = -1;
    n->oligo_id = -1;
    n->fwd_conn = -1;
    n->rev_conn = -1;
    n->rb_pid_phosphate = -1;
    n->rb_pid_base = -1;
    n->uc3b_pid_phosphate = -1;
    n->uc3b_pid_base = -1;
    n->valid = 1;
    n->skips_to_next = 0;
    return id;
}

/* ── Add a group ──────────────────────────────────────────────── */

static int add_group(OrigamiTopology *t) {
    ensure_groups(t, 1);
    int id = t->num_groups++;
    NucGroup *g = &t->groups[id];
    memset(g, 0, sizeof(NucGroup));
    g->nuc_fwd = -1;
    g->nuc_rev = -1;
    g->rigid_body_id = -1;
    g->valid = 1;
    return id;
}

/* ── Lookup LatticePoint ──────────────────────────────────────── */

static const LatticePoint *get_lattice_pt(const LatticeCoords *coords, int vh, int idx) {
    if (vh < 0 || vh > coords->max_vh) return NULL;
    int vi = coords->vh_to_index[vh];
    if (vi < 0) return NULL;
    if (idx < 0 || idx >= coords->num_bases) return NULL;
    return &coords->points[vi * coords->num_bases + idx];
}

/* ── Determine scaffold direction ─────────────────────────────── */
/* Even VH: scaffold goes forward (+1). Odd VH: scaffold goes reverse (-1). */

static int scaffold_direction(int vh) {
    return (vh % 2 == 0) ? +1 : -1;
}

/* ── VStrand lookup by vh num ─────────────────────────────────── */

static const VStrand *find_vstrand(const CadnanoDesign *d, int vh_num) {
    for (int i = 0; i < d->num_vstrands; i++) {
        if (d->vstrands[i].num == vh_num)
            return &d->vstrands[i];
    }
    return NULL;
}

/* ── Phase 2a: Trace oligos ───────────────────────────────────── */

/* We trace directly from scaf/stap arrays rather than using cadnano library.
 * For each strand type, find 5' starts and follow 3' connections. */

typedef struct {
    int vh, idx;
} StrandPos;

/* Check if a vstrand index has strand data at this position */
static int has_strand(int (*arr)[4], int idx) {
    /* A position is occupied if it has a 5' or 3' connection (not all -1) */
    return (arr[idx][0] != -1 || arr[idx][2] != -1);
}

/* visited map for circular oligo detection */
typedef struct {
    uint8_t *bits; /* one bit per (vstrand_index * num_bases + idx) */
    int nv, nb;
} VisitMap;

static VisitMap *vmap_create(int nv, int nb) {
    VisitMap *v = calloc(1, sizeof(VisitMap));
    v->nv = nv;
    v->nb = nb;
    int nbytes = (nv * nb + 7) / 8;
    v->bits = calloc((size_t)nbytes, 1);
    return v;
}
static void vmap_free(VisitMap *v) {
    if (!v) return;
    free(v->bits);
    free(v);
}
static void vmap_set(VisitMap *v, int vi, int idx) {
    int bit = vi * v->nb + idx;
    v->bits[bit / 8] |= (uint8_t)(1 << (bit % 8));
}
static int vmap_get(VisitMap *v, int vi, int idx) {
    int bit = vi * v->nb + idx;
    return (v->bits[bit / 8] >> (bit % 8)) & 1;
}

/* Trace one oligo starting from (start_vh, start_idx) in the given strand array.
 * Returns number of nucleotides added. */
static int trace_oligo(OrigamiTopology *topo,
                       const CadnanoDesign *design,
                       const LatticeCoords *coords,
                       int start_vh, int start_idx,
                       const int is_scaffold_strand,
                       VisitMap *visited,
                       int oligo_id) {
    int count = 0;
    int prev_nuc_id = -1;
    int first_nuc_id = -1;

    int cur_vh = start_vh;
    int cur_idx = start_idx;

    /* Determine if this is a circular trace */
    int is_first = 1;

    while (cur_vh >= 0 && cur_idx >= 0) {
        const VStrand *vs = find_vstrand(design, cur_vh);
        if (!vs) break;

        int vi = coords->vh_to_index[cur_vh];
        if (vi < 0) break;

        /* Check if already visited (circular detection) */
        if (!is_first && vmap_get(visited, vi, cur_idx)) break;

        int (*strand)[4]; if (is_scaffold_strand) strand = vs->scaf; else strand = vs->stap;
        if (!has_strand(strand, cur_idx)) break;

        vmap_set(visited, vi, cur_idx);

        /* Determine direction */
        int scaf_dir = scaffold_direction(cur_vh);
        int direction;
        if (is_scaffold_strand)
            direction = scaf_dir;
        else
            direction = -scaf_dir;  /* staples go opposite to scaffold */

        /* Get lattice coordinates */
        const LatticePoint *lp = get_lattice_pt(coords, cur_vh, cur_idx);
        if (!lp) break;

        /* Create nucleotide */
        int nuc_id = add_nuc(topo);
        Nucleotide *n = &topo->nucs[nuc_id];
        n->vh = cur_vh;
        n->idx = cur_idx;
        n->direction = direction;
        n->is_scaffold = (uint8_t)is_scaffold_strand;
        n->oligo_id = oligo_id;

        /* Coordinates */
        n->pos_base[0] = lp->axis[0];
        n->pos_base[1] = lp->axis[1];
        n->pos_base[2] = lp->axis[2];

        if (direction == +1) {
            n->pos_phosphate[0] = lp->fwd[0];
            n->pos_phosphate[1] = lp->fwd[1];
            n->pos_phosphate[2] = lp->fwd[2];
        } else {
            n->pos_phosphate[0] = lp->rev[0];
            n->pos_phosphate[1] = lp->rev[1];
            n->pos_phosphate[2] = lp->rev[2];
        }

        /* Insert/skip info */
        if (vs->skip[cur_idx] == -1) {
            n->insert_count = -1;
        } else {
            n->insert_count = vs->loop[cur_idx];
        }

        /* Link chain */
        if (prev_nuc_id >= 0) {
            topo->nucs[prev_nuc_id].next_nuc = nuc_id;
            n->prev_nuc = prev_nuc_id;
        }
        if (first_nuc_id < 0) first_nuc_id = nuc_id;

        prev_nuc_id = nuc_id;
        count++;
        is_first = 0;

        /* Track max vh/idx */
        if (cur_vh > topo->max_vh) topo->max_vh = cur_vh;
        if (cur_idx > topo->max_idx) topo->max_idx = cur_idx;

        /* Follow 3' connection */
        int next_vh = strand[cur_idx][2];
        int next_idx = strand[cur_idx][3];
        cur_vh = next_vh;
        cur_idx = next_idx;
    }

    return count;
}

/* ── Phase 2b: Create nucleotide groups ───────────────────────── */

static void create_nucleotide_groups(OrigamiTopology *topo, GroupMap *gmap) {
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;

        int gid = gmap_get(gmap, n->vh, n->idx, 0);
        if (gid >= 0) {
            /* Group already exists — mark as dsDNA */
            NucGroup *g = &topo->groups[gid];
            g->is_dsdna = 1;
            if (n->direction == +1)
                g->nuc_fwd = ni;
            else
                g->nuc_rev = ni;
        } else {
            /* Create new group */
            gid = add_group(topo);
            NucGroup *g = &topo->groups[gid];
            g->vh = n->vh;
            g->idx = n->idx;
            g->is_dsdna = 0;
            g->base_coord[0] = n->pos_base[0];
            g->base_coord[1] = n->pos_base[1];
            g->base_coord[2] = n->pos_base[2];

            if (n->direction == +1)
                g->nuc_fwd = ni;
            else
                g->nuc_rev = ni;

            gmap_put(gmap, n->vh, n->idx, 0, gid);
        }
        n->group_id = gid;
    }
}

/* ── Phase 2c: Handle skips ───────────────────────────────────── */

static void incorporate_skips(OrigamiTopology *topo) {
    /* For each oligo, walk the chain and remove skip nucleotides */
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int cur = ol->first_nuc;
        int last_valid = -1;
        int skip_count = 0;
        int steps = 0;
        int first = ol->first_nuc;

        while (cur >= 0) {
            Nucleotide *n = &topo->nucs[cur];
            int next = n->next_nuc;

            if (n->insert_count != -1) {
                /* Not a skip — store as last valid */
                if (last_valid >= 0) {
                    topo->nucs[last_valid].skips_to_next = skip_count;
                }
                last_valid = cur;
                skip_count = 0;
            } else {
                /* This is a skip */
                skip_count++;

                /* Mark invalid */
                n->valid = 0;
                if (n->group_id >= 0)
                    topo->groups[n->group_id].valid = 0;

                /* Bypass in chain */
                if (last_valid >= 0) {
                    topo->nucs[last_valid].next_nuc = next;
                }
                if (next >= 0) {
                    topo->nucs[next].prev_nuc = (last_valid >= 0) ? last_valid : -1;
                }

                /* Update oligo first_nuc if needed */
                if (cur == ol->first_nuc) {
                    ol->first_nuc = next;
                    first = next;
                }
            }

            steps++;
            /* For circular oligos, stop when we've come back to the start */
            if (ol->is_circular && next == first) break;
            /* For linear oligos, stop at end of chain */
            if (!ol->is_circular && next < 0) break;
            cur = next;
        }

        /* Final skip count for last valid nucleotide */
        if (last_valid >= 0)
            topo->nucs[last_valid].skips_to_next = skip_count;

        /* Update oligo last_nuc */
        if (last_valid >= 0)
            ol->last_nuc = last_valid;
    }
}

/* ── Phase 2d: Handle inserts ─────────────────────────────────── */

/* Match Python's origami.py:877-997 chain semantics.

   Forward (direction == +1): inserts appear AFTER the original nucleotide in
   the 5'→3' chain. New chain: orig → new_1 → new_2 → ... → new_K → orig_next.

   Reverse (direction == -1): inserts appear BEFORE the original nucleotide in
   the 5'→3' chain (because a reverse strand traverses idx in decreasing order,
   and a physical insert at an idx is encountered BEFORE the base at that idx
   when reading the reverse strand). New chain:
   orig_prev → new_K → new_K-1 → ... → new_1 → orig.

   Python's read_oligo does NOT close circular oligo chains (last.next = None),
   but C trace_oligos DOES (last.next_nuc = first_nuc). When prepending inserts
   for reverse direction, if orig is the trace-first, its prev_nuc may be
   last_nuc due to cycle closure — we must update the oligo's first_nuc and
   last_nuc to track the new ends. */

static void incorporate_inserts(OrigamiTopology *topo, GroupMap *gmap) {
    int orig_num = topo->num_nucs;

    for (int ni = 0; ni < orig_num; ni++) {
        Nucleotide *n0 = &topo->nucs[ni];
        if (!n0->valid || n0->insert_count <= 0) continue;

        int direction = n0->direction;
        int cur_vh = n0->vh;
        int cur_idx = n0->idx;
        int insert_count = n0->insert_count;
        int oligo_id = n0->oligo_id;
        uint8_t is_scaffold = n0->is_scaffold;

        /* Snapshot orig's coordinates and chain links BEFORE modification */
        double orig_base[3] = {n0->pos_base[0], n0->pos_base[1], n0->pos_base[2]};
        double orig_phos[3] = {n0->pos_phosphate[0], n0->pos_phosphate[1], n0->pos_phosphate[2]};
        int orig_next = n0->next_nuc;
        int orig_prev = n0->prev_nuc;

        /* current_id tracks the nucleotide we link new inserts to on each iter.
           Forward: current_id starts at orig, new nucs extend forward from it.
           Reverse: current_id starts at orig, new nucs prepend before it. */
        int current_id = ni;

        for (int ins = 1; ins <= insert_count; ins++) {
            int new_id = add_nuc(topo);
            Nucleotide *new_n = &topo->nucs[new_id];

            new_n->vh = cur_vh;
            new_n->idx = cur_idx;
            new_n->direction = direction;
            new_n->is_scaffold = is_scaffold;
            new_n->oligo_id = oligo_id;
            new_n->insert_count = 0;
            new_n->valid = 1;

            /* Z-shifted coordinates */
            new_n->pos_phosphate[0] = orig_phos[0];
            new_n->pos_phosphate[1] = orig_phos[1];
            new_n->pos_phosphate[2] = orig_phos[2] + topo->rise_per_bp * ins;

            new_n->pos_base[0] = orig_base[0];
            new_n->pos_base[1] = orig_base[1];
            new_n->pos_base[2] = orig_base[2] + topo->rise_per_bp * ins;

            /* Create or find insert group (keyed by vh, idx, insert_id) */
            int gid = gmap_get(gmap, cur_vh, cur_idx, ins);
            if (gid >= 0) {
                NucGroup *g = &topo->groups[gid];
                g->is_dsdna = 1;
                if (direction == +1)
                    g->nuc_fwd = new_id;
                else
                    g->nuc_rev = new_id;
            } else {
                gid = add_group(topo);
                NucGroup *g = &topo->groups[gid];
                g->vh = cur_vh;
                g->idx = cur_idx;
                g->is_dsdna = 0;
                g->base_coord[0] = new_n->pos_base[0];
                g->base_coord[1] = new_n->pos_base[1];
                g->base_coord[2] = new_n->pos_base[2];
                if (direction == +1)
                    g->nuc_fwd = new_id;
                else
                    g->nuc_rev = new_id;
                gmap_put(gmap, cur_vh, cur_idx, ins, gid);
            }
            new_n->group_id = gid;

            if (direction == +1) {
                /* Append: current_id → new_id */
                topo->nucs[current_id].next_nuc = new_id;
                topo->nucs[new_id].prev_nuc = current_id;
            } else {
                /* Prepend: new_id → current_id (chain order) */
                topo->nucs[current_id].prev_nuc = new_id;
                topo->nucs[new_id].next_nuc = current_id;
            }
            current_id = new_id;
        }

        /* current_id is now the "tail" of the insert chain:
           - Forward: the last insert created (closest to orig_next)
           - Reverse: the last insert created (closest to orig_prev) */
        if (direction == +1) {
            topo->nucs[current_id].next_nuc = orig_next;
            if (orig_next >= 0)
                topo->nucs[orig_next].prev_nuc = current_id;

            /* If orig was the oligo's trace-last, the new trace-last is the
               last insert (current_id). Python's read_oligo does not close
               circular oligo cycles, so its last_nuc is always the final
               trace step regardless of circularity. */
            if (oligo_id >= 0 && topo->oligos[oligo_id].last_nuc == ni)
                topo->oligos[oligo_id].last_nuc = current_id;
        } else {
            topo->nucs[current_id].prev_nuc = orig_prev;
            if (orig_prev >= 0)
                topo->nucs[orig_prev].next_nuc = current_id;

            /* If orig was the oligo's trace-first, the new trace-first is the
               last-prepended insert (current_id). */
            if (oligo_id >= 0 && topo->oligos[oligo_id].first_nuc == ni)
                topo->oligos[oligo_id].first_nuc = current_id;
        }
    }
}

/* ── Phase 2e: Cumulative z-shift ─────────────────────────────── */

/* Match Python's origami.py:882-883 and origami.py:1010:

    self.insert_shift_vector[current_idx] = current_nucleotide.insert
    ...
    current_nucleotide.shift_z = np.sum(self.insert_shift_vector[:current_nucleotide.idx]) * self.rise_per_bp

   Python iterates nucleotides via self.null_nucleotides_list, which is
   populated by get_oligos() sorted by (strand5p.idNum, strand5p.idx5Prime,
   isForward). Within each oligo, nucleotides are walked 5'→3'. For each with
   insert > 0, it OVERWRITES insert_shift_vector[idx]. Last-write-wins.

   We must iterate oligos in the same sort order for the shift values to match
   exactly when different vstrands have different loop values at the same idx
   (e.g. ht3p.v2.json idx=73 has loops {1, 2, 3}). */

static int cmp_oligo_sort(const void *a, const void *b, void *ctx) {
    const int *ia = (const int *)a;
    const int *ib = (const int *)b;
    const OrigamiTopology *topo = (const OrigamiTopology *)ctx;
    const Oligo *oa = &topo->oligos[*ia];
    const Oligo *ob = &topo->oligos[*ib];
    const Nucleotide *na = &topo->nucs[oa->first_nuc];
    const Nucleotide *nb = &topo->nucs[ob->first_nuc];
    if (na->vh != nb->vh) return na->vh - nb->vh;
    if (na->idx != nb->idx) return na->idx - nb->idx;
    /* isForward: +1 (fwd) → 1, -1 (rev) → 0 in Python's int(isForward()) sort */
    int af = (na->direction == +1) ? 1 : 0;
    int bf = (nb->direction == +1) ? 1 : 0;
    return af - bf;
}

/* Bubble sort wrapper for portability (qsort_r has different signatures across
   platforms). Oligo count is small (~200 typical) so O(n^2) is fine. */
static void sort_oligo_indices(int *arr, int n, const OrigamiTopology *topo) {
    for (int i = 0; i < n - 1; i++) {
        for (int j = 0; j < n - 1 - i; j++) {
            if (cmp_oligo_sort(&arr[j], &arr[j+1], (void *)topo) > 0) {
                int tmp = arr[j]; arr[j] = arr[j+1]; arr[j+1] = tmp;
            }
        }
    }
}

static void apply_cumulative_z_shift(OrigamiTopology *topo) {
    int max_idx = topo->max_idx + 1;
    double *shift_vec = calloc((size_t)max_idx, sizeof(double));

    /* Sort oligo indices by (vh_5p, idx_5p, isForward) to match Python */
    int *sorted_oligos = malloc((size_t)topo->num_oligos * sizeof(int));
    for (int i = 0; i < topo->num_oligos; i++) sorted_oligos[i] = i;
    sort_oligo_indices(sorted_oligos, topo->num_oligos, topo);

    /* Walk each oligo's chain in sort order, last-write-wins on shift_vec.
       Skip insert nucleotides (insert_count == 0 for those, so the check is
       implicit). Bypassed skip nucs are invalid and their old chain links
       point over them, so we must follow next_nuc carefully. */
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        const Oligo *ol = &topo->oligos[sorted_oligos[oi]];
        int cur = ol->first_nuc;
        int steps = 0;
        int max_steps = topo->num_nucs + 1;
        while (cur >= 0 && steps < max_steps) {
            const Nucleotide *n = &topo->nucs[cur];
            if (n->valid && n->insert_count > 0 &&
                n->idx >= 0 && n->idx < max_idx) {
                shift_vec[n->idx] = n->insert_count;
            }
            int next = n->next_nuc;
            if (ol->is_circular && next == ol->first_nuc) break;
            cur = next;
            steps++;
        }
    }
    free(sorted_oligos);

    /* Apply cumulative z-shift to all valid nucleotides (including inserts) */
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;

        double cumul = 0;
        for (int j = 0; j < n->idx && j < max_idx; j++)
            cumul += shift_vec[j];

        double z_shift = cumul * topo->rise_per_bp;
        n->pos_base[2] += z_shift;
        n->pos_phosphate[2] += z_shift;
    }

    free(shift_vec);
}

/* ── Geometric crossover predicate ────────────────────────────── */
/*
 * Mirrors cadnano2.5 nucleicacidpart.py:queryIdNumNeighbor (1999-2187),
 * the function backing NucleicAcidPart.potentialCrossoverMap. Python's
 * Origami.is_crossover (origamimodels/origami.py:1075-1112) consumes that
 * map to decide whether an oligo connection is a true crossover. Both
 * directions of the call only consider antiparallel pairs (`current_dir
 * == -neighbor_dir`); parallel and same-direction pairs are rejected
 * unconditionally (origami.py:1088-1095).
 *
 * The geometric rule is a phosphate distance check using lattice
 * constants derived from the helical pitch (RADIUS=1.0 nm, BW=0.34 nm,
 * `ma_f = 2.55` from nucleicacidpart.py:2071):
 *
 *     half_twist = pi / (bases_per_repeat / turns_per_repeat)
 *     r2_radial  = (R*((1-cos(h)) + (1-cos(ma_f*h))))^2
 *     r2_tangent = (R*(sin(h) + sin(ma_f*h)))^2
 *     r2_axial   = BW^2
 *
 * Antiparallel acceptance: 0 < d^2 < r2_tangent + r2_radial AND
 *                          dz^2 < 0.3 * r2_axial
 *
 * The phosphate positions come from `LatticeCoords` (computed once in
 * lattice.c using the same RADIUS and BW), so no additional geometry is
 * needed here — we just look up the right strand point and run the
 * distance check.
 */
static int is_potential_crossover(const OrigamiTopology *topo,
                                  int vh1, int idx1, int dir1,
                                  int vh2, int idx2, int dir2) {
    /* Only antiparallel pairs are valid crossovers (origami.py:1088-1095). */
    if (dir1 + dir2 != 0) return 0;

    const LatticeCoords *coords = topo->coords;
    if (!coords) return 0;
    if (vh1 < 0 || vh1 > coords->max_vh) return 0;
    if (vh2 < 0 || vh2 > coords->max_vh) return 0;
    int vi1 = coords->vh_to_index[vh1];
    int vi2 = coords->vh_to_index[vh2];
    if (vi1 < 0 || vi2 < 0) return 0;
    if (idx1 < 0 || idx1 >= coords->num_bases) return 0;
    if (idx2 < 0 || idx2 >= coords->num_bases) return 0;

    const LatticePoint *p1 = &coords->points[vi1 * coords->num_bases + idx1];
    const LatticePoint *p2 = &coords->points[vi2 * coords->num_bases + idx2];
    const double *q1 = (dir1 == +1) ? p1->fwd : p1->rev;
    const double *q2 = (dir2 == +1) ? p2->fwd : p2->rev;

    double dx = q1[0] - q2[0];
    double dy = q1[1] - q2[1];
    double dz = q1[2] - q2[2];
    double d2 = dx*dx + dy*dy + dz*dz;
    double zd2 = dz*dz;

    /* Lattice-dependent constants. Honeycomb: bpr=21, tpr=2 → 10.5 bp/turn.
     * Square: bpr=32, tpr=3 → ~10.667 bp/turn. Matches lattice.c:16-23. */
    double bpr = (topo->lattice_type == ORIGAMI_LATTICE_HONEYCOMB) ? 21.0 : 32.0;
    double tpr = (topo->lattice_type == ORIGAMI_LATTICE_HONEYCOMB) ? 2.0 : 3.0;
    double bases_per_turn = bpr / tpr;
    double half_twist = M_PI / bases_per_turn;
    const double ma_f = 2.55;        /* nucleicacidpart.py:2071 */
    const double radius = 1.0;       /* DEFAULT_RADIUS, lattice.c:11 */
    const double bw = 0.34;          /* BASE_WIDTH, lattice.c:12 */

    double r = radius * ((1.0 - cos(half_twist)) +
                         (1.0 - cos(ma_f * half_twist)));
    double r2_radial = r * r;
    double t = radius * (sin(half_twist) + sin(ma_f * half_twist));
    double r2_tangent = t * t;
    double r2_axial = bw * bw;

    double rsquared_ap_max = r2_tangent + r2_radial;

    return (d2 > 0.0) && (d2 < rsquared_ap_max) && (zd2 < 0.3 * r2_axial);
}

/* ── Phase 3a: Create connections ─────────────────────────────── */

static void create_connections(OrigamiTopology *topo) {
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int first_nuc = ol->first_nuc;
        int cur = first_nuc;
        int is_first_step = 1;

        while (cur >= 0) {
            /* For circular oligos, stop when we wrap back to start (except first step) */
            if (ol->is_circular && !is_first_step && cur == first_nuc) break;
            is_first_step = 0;

            Nucleotide *cn = &topo->nucs[cur];
            if (!cn->valid) {
                cur = cn->next_nuc;
                continue;
            }

            int next = cn->next_nuc;

            /* For circular oligos at last nuc, the next_nuc already wraps.
             * For linear oligos with no next, check if circular and connect back. */
            if (next < 0 && ol->is_circular) {
                next = first_nuc;
            }

            if (next < 0 || next == cur) {
                cur = cn->next_nuc;
                continue;
            }

            Nucleotide *nn = &topo->nucs[next];
            if (!nn->valid) {
                cur = cn->next_nuc;
                continue;
            }

            int cg = cn->group_id;
            int ng = nn->group_id;
            if (cg < 0 || ng < 0) {
                cur = cn->next_nuc;
                continue;
            }

            NucGroup *cgrp = &topo->groups[cg];
            NucGroup *ngrp = &topo->groups[ng];

            /* Determine connection code */
            int abs_vh_diff = abs(nn->vh - cn->vh);
            int idx_diff = nn->idx - cn->idx;
            int abs_idx_diff = abs(abs(idx_diff) - cn->skips_to_next);
            int abs_dir_diff = abs(nn->direction - cn->direction);

            int code;
            if (abs_vh_diff == 0 && abs_idx_diff <= 1 && abs_dir_diff == 0) {
                code = CONN_CODE_BACKBONE;
            } else if (abs_idx_diff == 0 && abs_dir_diff == 2 &&
                       is_potential_crossover(topo,
                                              cn->vh, cn->idx, cn->direction,
                                              nn->vh, nn->idx, nn->direction)) {
                code = CONN_CODE_CROSSOVER;
            } else {
                code = CONN_CODE_LONGRANGE;
            }

            /* Determine connection type */
            int type;
            if (code == CONN_CODE_BACKBONE && cgrp->is_dsdna && ngrp->is_dsdna) {
                type = CONN_TYPE_RIGID;
            } else if (code == CONN_CODE_CROSSOVER && cgrp->is_dsdna && ngrp->is_dsdna) {
                type = CONN_TYPE_CROSS;
            } else {
                type = CONN_TYPE_SOFT;
            }

            double pp_dist = dist3(cn->pos_phosphate, nn->pos_phosphate);

            /* Create forward connection */
            ensure_conns(topo, 2);
            int fwd_id = topo->num_conns++;
            Connection *fc = &topo->conns[fwd_id];
            memset(fc, 0, sizeof(Connection));
            fc->from_nuc = cur;
            fc->to_nuc = next;
            fc->from_group = cg;
            fc->to_group = ng;
            fc->code = code;
            fc->type = type;
            fc->skip_difference = cn->skips_to_next;
            fc->pp_distance = pp_dist;
            fc->is_forward = 1;

            /* Create reverse connection */
            int rev_id = topo->num_conns++;
            Connection *rc = &topo->conns[rev_id];
            memset(rc, 0, sizeof(Connection));
            rc->from_nuc = next;
            rc->to_nuc = cur;
            rc->from_group = ng;
            rc->to_group = cg;
            rc->code = code;
            rc->type = type;
            rc->skip_difference = cn->skips_to_next;
            rc->pp_distance = pp_dist;
            rc->is_forward = 0;

            /* Assign to nucleotides */
            topo->nucs[cur].fwd_conn = fwd_id;
            topo->nucs[next].rev_conn = rev_id;

            /* Move to next nucleotide in chain */
            cur = cn->next_nuc;
        }
    }
}

/* ── Phase 3b: Assign pair nucleotides ────────────────────────── */

static void assign_pair_nucleotides(OrigamiTopology *topo) {
    for (int gi = 0; gi < topo->num_groups; gi++) {
        NucGroup *g = &topo->groups[gi];
        if (!g->valid || !g->is_dsdna) continue;
        if (g->nuc_fwd >= 0 && g->nuc_rev >= 0) {
            topo->nucs[g->nuc_fwd].pair_nuc = g->nuc_rev;
            topo->nucs[g->nuc_rev].pair_nuc = g->nuc_fwd;
        }
    }
}

/* ── Phase 3c: Shrink helices ─────────────────────────────────── */

static void shrink_helices(OrigamiTopology *topo) {
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;
        for (int d = 0; d < 3; d++) {
            n->pos_phosphate[d] = n->pos_base[d] +
                0.95 * (n->pos_phosphate[d] - n->pos_base[d]);
        }
    }
}

/* ── Phase 3d: Center origami ─────────────────────────────────── */

static void center_origami(OrigamiTopology *topo) {
    double com[3] = {0, 0, 0};
    int count = 0;
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;
        for (int d = 0; d < 3; d++) {
            com[d] += n->pos_base[d] + n->pos_phosphate[d];
        }
        count += 2;
    }
    if (count > 0) {
        for (int d = 0; d < 3; d++)
            com[d] /= count;
    }
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;
        for (int d = 0; d < 3; d++) {
            n->pos_base[d] -= com[d];
            n->pos_phosphate[d] -= com[d];
        }
    }
}

/* ── Phase 3e: DFS clustering ─────────────────────────────────── */

/* Build adjacency for groups connected by rigid or cross connections.
 * Uses connections array. */

typedef struct {
    int *adj;       /* flattened adjacency list */
    int *offsets;   /* offsets[g] = start of g's neighbors in adj */
    int *counts;    /* counts[g] = number of neighbors */
    int num_groups;
} GroupAdj;

static GroupAdj *build_group_adjacency(const OrigamiTopology *topo) {
    int ng = topo->num_groups;
    GroupAdj *ga = calloc(1, sizeof(GroupAdj));
    ga->num_groups = ng;
    ga->counts = calloc((size_t)ng, sizeof(int));

    /* Count neighbors */
    for (int ci = 0; ci < topo->num_conns; ci++) {
        const Connection *c = &topo->conns[ci];
        if (c->type == CONN_TYPE_RIGID || c->type == CONN_TYPE_CROSS) {
            if (c->from_group >= 0 && c->to_group >= 0 &&
                c->from_group < ng && c->to_group < ng) {
                ga->counts[c->from_group]++;
            }
        }
    }

    /* Compute offsets */
    ga->offsets = malloc((size_t)(ng + 1) * sizeof(int));
    ga->offsets[0] = 0;
    for (int g = 0; g < ng; g++)
        ga->offsets[g + 1] = ga->offsets[g] + ga->counts[g];

    int total = ga->offsets[ng];
    ga->adj = malloc((size_t)total * sizeof(int));

    /* Fill adjacency */
    int *cursor = calloc((size_t)ng, sizeof(int));
    for (int ci = 0; ci < topo->num_conns; ci++) {
        const Connection *c = &topo->conns[ci];
        if (c->type == CONN_TYPE_RIGID || c->type == CONN_TYPE_CROSS) {
            if (c->from_group >= 0 && c->to_group >= 0 &&
                c->from_group < ng && c->to_group < ng) {
                int g = c->from_group;
                ga->adj[ga->offsets[g] + cursor[g]] = c->to_group;
                cursor[g]++;
            }
        }
    }
    free(cursor);
    return ga;
}

static void free_group_adj(GroupAdj *ga) {
    if (!ga) return;
    free(ga->adj);
    free(ga->offsets);
    free(ga->counts);
    free(ga);
}

static void dfs_cluster(OrigamiTopology *topo) {
    int ng = topo->num_groups;

    GroupAdj *ga = build_group_adjacency(topo);

    /* DFS stack */
    int *stack = malloc((size_t)ng * sizeof(int));
    int *component = malloc((size_t)ng * sizeof(int));  /* temp group list */

    /* Track rigid vs soft body assignments */
    int rigid_cap = 64, soft_cap = 64;
    topo->rigid = malloc((size_t)rigid_cap * sizeof(OrigamiBody));
    topo->soft = malloc((size_t)soft_cap * sizeof(OrigamiBody));
    topo->num_rigid = 0;
    topo->num_soft = 0;

    for (int gi = 0; gi < ng; gi++) {
        NucGroup *g = &topo->groups[gi];
        if (!g->valid || g->visited) continue;

        /* DFS from gi */
        int sp = 0, comp_size = 0;
        stack[sp++] = gi;
        g->visited = 1;

        while (sp > 0) {
            int cur = stack[--sp];
            component[comp_size++] = cur;

            /* Visit neighbors */
            for (int j = ga->offsets[cur]; j < ga->offsets[cur] + ga->counts[cur]; j++) {
                int nb = ga->adj[j];
                if (nb >= 0 && nb < ng && !topo->groups[nb].visited && topo->groups[nb].valid) {
                    topo->groups[nb].visited = 1;
                    stack[sp++] = nb;
                }
            }
        }

        /* Create body */
        if (comp_size > 1) {
            /* Rigid body */
            if (topo->num_rigid >= rigid_cap) {
                rigid_cap *= 2;
                topo->rigid = realloc(topo->rigid, (size_t)rigid_cap * sizeof(OrigamiBody));
            }
            OrigamiBody *rb = &topo->rigid[topo->num_rigid];
            memset(rb, 0, sizeof(OrigamiBody));
            rb->id = topo->num_rigid;
            rb->is_rigid = 1;
            rb->num_groups = comp_size;
            rb->group_ids = malloc((size_t)comp_size * sizeof(int));
            memcpy(rb->group_ids, component, (size_t)comp_size * sizeof(int));
            rb->moment_inertia[0] = 1.0;
            rb->moment_inertia[1] = 1.0;
            rb->moment_inertia[2] = 1.0;

            /* Assign rigid_body_id to groups and nucleotides */
            for (int j = 0; j < comp_size; j++) {
                int g_idx = component[j];
                topo->groups[g_idx].rigid_body_id = topo->num_rigid;
                if (topo->groups[g_idx].nuc_fwd >= 0)
                    topo->nucs[topo->groups[g_idx].nuc_fwd].rigid_body_id = topo->num_rigid;
                if (topo->groups[g_idx].nuc_rev >= 0)
                    topo->nucs[topo->groups[g_idx].nuc_rev].rigid_body_id = topo->num_rigid;
            }

            /* Compute center of mass */
            double cx = 0, cy = 0, cz = 0;
            int nc = 0;
            for (int j = 0; j < comp_size; j++) {
                NucGroup *gg = &topo->groups[component[j]];
                cx += gg->base_coord[0]; cy += gg->base_coord[1]; cz += gg->base_coord[2];
                nc++;
            }
            if (nc > 0) { rb->com[0] = cx/nc; rb->com[1] = cy/nc; rb->com[2] = cz/nc; }

            topo->num_rigid++;
        } else {
            /* Soft body (single group) */
            if (topo->num_soft >= soft_cap) {
                soft_cap *= 2;
                topo->soft = realloc(topo->soft, (size_t)soft_cap * sizeof(OrigamiBody));
            }
            OrigamiBody *sb = &topo->soft[topo->num_soft];
            memset(sb, 0, sizeof(OrigamiBody));
            sb->id = topo->num_soft;
            sb->is_rigid = 0;
            sb->num_groups = 1;
            sb->group_ids = malloc(sizeof(int));
            sb->group_ids[0] = component[0];
            sb->moment_inertia[0] = 1.0;
            sb->moment_inertia[1] = 1.0;
            sb->moment_inertia[2] = 1.0;

            int g_idx = component[0];
            topo->groups[g_idx].rigid_body_id = topo->num_soft;
            if (topo->groups[g_idx].nuc_fwd >= 0)
                topo->nucs[topo->groups[g_idx].nuc_fwd].rigid_body_id = -1; /* soft */
            if (topo->groups[g_idx].nuc_rev >= 0)
                topo->nucs[topo->groups[g_idx].nuc_rev].rigid_body_id = -1;

            /* COM */
            NucGroup *gg = &topo->groups[g_idx];
            sb->com[0] = gg->base_coord[0];
            sb->com[1] = gg->base_coord[1];
            sb->com[2] = gg->base_coord[2];

            topo->num_soft++;
        }
    }

    free(stack);
    free(component);
    free_group_adj(ga);
}

/* ── Phase 3f: Sort bodies ────────────────────────────────────── */

static int body_cmp(const void *a, const void *b) {
    const OrigamiBody *ba = (const OrigamiBody *)a;
    const OrigamiBody *bb = (const OrigamiBody *)b;
    /* Sort by first group's (vh, idx) */
    /* We need the topology pointer, but we can sort by group_ids[0]
     * which is stable as groups were created in order */
    return ba->group_ids[0] - bb->group_ids[0];
}

static void sort_bodies(OrigamiTopology *topo) {
    /* Sort groups within each body */
    for (int i = 0; i < topo->num_rigid; i++) {
        OrigamiBody *b = &topo->rigid[i];
        /* Simple insertion sort on group_ids */
        for (int j = 1; j < b->num_groups; j++) {
            int key = b->group_ids[j];
            int k = j - 1;
            while (k >= 0 && b->group_ids[k] > key) {
                b->group_ids[k + 1] = b->group_ids[k];
                k--;
            }
            b->group_ids[k + 1] = key;
        }
    }

    qsort(topo->rigid, (size_t)topo->num_rigid, sizeof(OrigamiBody), body_cmp);
    qsort(topo->soft, (size_t)topo->num_soft, sizeof(OrigamiBody), body_cmp);

    /* Re-assign body IDs after sort */
    for (int i = 0; i < topo->num_rigid; i++) {
        topo->rigid[i].id = i;
        for (int j = 0; j < topo->rigid[i].num_groups; j++) {
            int gi = topo->rigid[i].group_ids[j];
            topo->groups[gi].rigid_body_id = i;
            if (topo->groups[gi].nuc_fwd >= 0)
                topo->nucs[topo->groups[gi].nuc_fwd].rigid_body_id = i;
            if (topo->groups[gi].nuc_rev >= 0)
                topo->nucs[topo->groups[gi].nuc_rev].rigid_body_id = i;
        }
    }
    for (int i = 0; i < topo->num_soft; i++) {
        topo->soft[i].id = i;
        int gi = topo->soft[i].group_ids[0];
        topo->groups[gi].rigid_body_id = i;
    }
}

/* ── Phase 3g: Soft body assignment (ssDNA loop absorption) ──── */

/* Walk ssDNA chain from a soft body's group, find if both ends connect
 * to the same rigid body. If so, absorb into that rigid body. */

static void absorb_ssdna_loops(OrigamiTopology *topo) {
    /* For each soft body, check if the ssDNA connects same rigid body on both ends */
    /* This is a simplified version of assign_ssDNA_cluster_groups() */

    /* Collect soft body indices that get absorbed */
    int *absorbed = calloc((size_t)topo->num_soft, sizeof(int));
    int *absorb_target = calloc((size_t)topo->num_soft, sizeof(int));

    for (int si = 0; si < topo->num_soft; si++) {
        OrigamiBody *sb = &topo->soft[si];
        int gi = sb->group_ids[0];
        NucGroup *g = &topo->groups[gi];

        /* Get nucleotide from this soft group */
        int nuc_id = (g->nuc_rev >= 0) ? g->nuc_rev : g->nuc_fwd;
        if (nuc_id < 0) continue;

        /* Walk backward to find 5' rigid body */
        int rb_5p = -1;
        {
            int cur = nuc_id;
            Nucleotide *cn = &topo->nucs[cur];
            /* Walk via reverse connection or prev_nuc */
            int walk = (cn->rev_conn >= 0) ? topo->conns[cn->rev_conn].to_nuc : cn->prev_nuc;
            while (walk >= 0) {
                Nucleotide *wn = &topo->nucs[walk];
                if (!wn->valid) break;
                int wg = wn->group_id;
                if (wg < 0) break;
                if (topo->groups[wg].is_dsdna) {
                    /* This is a rigid group */
                    rb_5p = wn->rigid_body_id;
                    break;
                }
                /* Continue walking */
                int next_walk = (wn->rev_conn >= 0) ? topo->conns[wn->rev_conn].to_nuc : wn->prev_nuc;
                if (next_walk == walk) break; /* prevent infinite loop */
                walk = next_walk;
            }
        }

        /* Walk forward to find 3' rigid body */
        int rb_3p = -1;
        {
            int cur = nuc_id;
            Nucleotide *cn = &topo->nucs[cur];
            int walk = (cn->fwd_conn >= 0) ? topo->conns[cn->fwd_conn].to_nuc : cn->next_nuc;
            while (walk >= 0) {
                Nucleotide *wn = &topo->nucs[walk];
                if (!wn->valid) break;
                int wg = wn->group_id;
                if (wg < 0) break;
                if (topo->groups[wg].is_dsdna) {
                    rb_3p = wn->rigid_body_id;
                    break;
                }
                int next_walk = (wn->fwd_conn >= 0) ? topo->conns[wn->fwd_conn].to_nuc : wn->next_nuc;
                if (next_walk == walk) break;
                walk = next_walk;
            }
        }

        /* Check: same rigid body on both ends, or one end is dangling */
        if ((rb_5p >= 0 && rb_3p >= 0 && rb_5p == rb_3p) ||
            (rb_5p >= 0 && rb_3p < 0) ||
            (rb_5p < 0 && rb_3p >= 0)) {
            int target = (rb_5p >= 0) ? rb_5p : rb_3p;
            absorbed[si] = 1;
            absorb_target[si] = target;
        }
    }

    /* Now absorb: add soft body groups to their target rigid bodies */
    for (int si = 0; si < topo->num_soft; si++) {
        if (!absorbed[si]) continue;
        int target = absorb_target[si];
        if (target < 0 || target >= topo->num_rigid) continue;

        OrigamiBody *rb = &topo->rigid[target];
        int gi = topo->soft[si].group_ids[0];

        /* Extend rigid body group list */
        rb->group_ids = realloc(rb->group_ids, (size_t)(rb->num_groups + 1) * sizeof(int));
        rb->group_ids[rb->num_groups] = gi;
        rb->num_groups++;

        /* Update group's rigid body assignment */
        topo->groups[gi].rigid_body_id = target;
        if (topo->groups[gi].nuc_fwd >= 0)
            topo->nucs[topo->groups[gi].nuc_fwd].rigid_body_id = target;
        if (topo->groups[gi].nuc_rev >= 0)
            topo->nucs[topo->groups[gi].nuc_rev].rigid_body_id = target;
    }

    /* Compact soft body array: remove absorbed ones */
    int new_soft = 0;
    for (int si = 0; si < topo->num_soft; si++) {
        if (absorbed[si]) {
            free(topo->soft[si].group_ids);
            continue;
        }
        if (new_soft != si) {
            topo->soft[new_soft] = topo->soft[si];
        }
        topo->soft[new_soft].id = new_soft;
        new_soft++;
    }
    topo->num_soft = new_soft;

    free(absorbed);
    free(absorb_target);
}

/* ── Phase 3h: Box dimensions ─────────────────────────────────── */

static void compute_box(OrigamiTopology *topo) {
    double min[3] = {1e30, 1e30, 1e30};
    double max[3] = {-1e30, -1e30, -1e30};

    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;
        for (int d = 0; d < 3; d++) {
            if (n->pos_base[d] < min[d]) min[d] = n->pos_base[d];
            if (n->pos_base[d] > max[d]) max[d] = n->pos_base[d];
            if (n->pos_phosphate[d] < min[d]) min[d] = n->pos_phosphate[d];
            if (n->pos_phosphate[d] > max[d]) max[d] = n->pos_phosphate[d];
        }
    }

    for (int d = 0; d < 3; d++)
        topo->box[d] = max[d] - min[d];
}

/* ═══════════════════════════════════════════════════════════════ */
/* ═══  Public API  ════════════════════════════════════════════ */
/* ═══════════════════════════════════════════════════════════════ */

OrigamiTopology *origami_build_topology(const CadnanoDesign *design,
                                         const LatticeCoords *coords) {
    if (!design || !coords) return NULL;

    OrigamiTopology *topo = calloc(1, sizeof(OrigamiTopology));
    if (!topo) return NULL;

    /* Initialize */
    topo->lattice_type = design->lattice_type;
    topo->coords = coords;  /* borrowed ref for crossover predicate */
    topo->rise_per_bp = 1.0;
    topo->angle_per_bp = 2.0 * M_PI / 10.5;
    topo->soft_far_distance_cutoff = 5.0;
    topo->max_vh = 0;
    topo->max_idx = 0;

    /* Pre-allocate arrays */
    topo->cap_nucs = 4096;
    topo->nucs = malloc((size_t)topo->cap_nucs * sizeof(Nucleotide));
    topo->num_nucs = 0;

    topo->cap_groups = 2048;
    topo->groups = malloc((size_t)topo->cap_groups * sizeof(NucGroup));
    topo->num_groups = 0;

    topo->cap_conns = 4096;
    topo->conns = malloc((size_t)topo->cap_conns * sizeof(Connection));
    topo->num_conns = 0;

    topo->oligos = NULL;
    topo->num_oligos = 0;

    /* ── Phase 2a: Trace oligos ────────────────────────────── */

    /* We'll trace scaffold strands first, then staple strands.
     * For each strand type, scan all vstrand positions for 5' starts. */

    int nv = design->num_vstrands;
    int nb = design->num_bases;

    /* Allocate oligos with generous initial capacity */
    int oligo_cap = 256;
    topo->oligos = malloc((size_t)oligo_cap * sizeof(Oligo));

    /* Process scaffold first, then staples */
    for (int strand_type = 0; strand_type <= 1; strand_type++) {
        int is_scaffold = (strand_type == 0);

        VisitMap *visited = vmap_create(nv, nb);

        /* Pass 1: Find linear 5' starts */
        for (int vi = 0; vi < nv; vi++) {
            const VStrand *vs = &design->vstrands[vi];
            int (*strand)[4]; if (is_scaffold) strand = vs->scaf; else strand = vs->stap;

            for (int idx = 0; idx < nb; idx++) {
                if (!has_strand(strand, idx)) continue;

                /* 5' start: no 5' connection, has 3' connection */
                if (strand[idx][0] == -1 && strand[idx][1] == -1 &&
                    (strand[idx][2] != -1 || strand[idx][3] != -1)) {
                    /* This is a 5' start */
                    if (topo->num_oligos >= oligo_cap) {
                        oligo_cap *= 2;
                        topo->oligos = realloc(topo->oligos, (size_t)oligo_cap * sizeof(Oligo));
                    }

                    int oligo_id = topo->num_oligos;
                    int first_nuc = topo->num_nucs;

                    int count = trace_oligo(topo, design, coords,
                                           vs->num, idx, is_scaffold,
                                           visited, oligo_id);

                    if (count > 0) {
                        Oligo *ol = &topo->oligos[oligo_id];
                        ol->first_nuc = first_nuc;
                        ol->last_nuc = topo->num_nucs - 1;
                        ol->is_scaffold = (uint8_t)is_scaffold;
                        ol->is_circular = 0;
                        topo->num_oligos++;
                    }
                }
            }
        }

        /* Pass 2: Find circular oligos (unvisited occupied positions) */
        for (int vi = 0; vi < nv; vi++) {
            const VStrand *vs = &design->vstrands[vi];
            int (*strand)[4]; if (is_scaffold) strand = vs->scaf; else strand = vs->stap;

            for (int idx = 0; idx < nb; idx++) {
                if (!has_strand(strand, idx)) continue;
                if (vmap_get(visited, vi, idx)) continue;

                /* Unvisited occupied position — start of circular oligo */
                if (topo->num_oligos >= oligo_cap) {
                    oligo_cap *= 2;
                    topo->oligos = realloc(topo->oligos, (size_t)oligo_cap * sizeof(Oligo));
                }

                int oligo_id = topo->num_oligos;
                int first_nuc = topo->num_nucs;

                int count = trace_oligo(topo, design, coords,
                                       vs->num, idx, is_scaffold,
                                       visited, oligo_id);

                if (count > 0) {
                    Oligo *ol = &topo->oligos[oligo_id];
                    ol->first_nuc = first_nuc;
                    ol->last_nuc = topo->num_nucs - 1;
                    ol->is_scaffold = (uint8_t)is_scaffold;
                    ol->is_circular = 1;

                    /* Link last → first for circular */
                    topo->nucs[ol->last_nuc].next_nuc = ol->first_nuc;
                    topo->nucs[ol->first_nuc].prev_nuc = ol->last_nuc;

                    topo->num_oligos++;
                }
            }
        }

        vmap_free(visited);
    }

    /* ── Phase 2b: Create nucleotide groups ────────────────── */


    int gmap_cap = topo->num_nucs * 4;
    if (gmap_cap < 256) gmap_cap = 256;
    GroupMap *gmap = gmap_create(gmap_cap);

    create_nucleotide_groups(topo, gmap);

    /* ── Phase 2c: Handle skips ────────────────────────────── */


    incorporate_skips(topo);

    /* ── Phase 2d: Handle inserts ──────────────────────────── */


    incorporate_inserts(topo, gmap);

    /* ── Phase 2e: Cumulative z-shift ──────────────────────── */


    apply_cumulative_z_shift(topo);

    gmap_free(gmap);

    /* ── Phase 3a: Create connections ──────────────────────── */
    /* (geometric crossover predicate uses topo->coords directly) */

    create_connections(topo);

    /* ── Phase 3b: Assign pair nucleotides ─────────────────── */


    assign_pair_nucleotides(topo);

    /* ── Phase 3c: Shrink helices ──────────────────────────── */

    shrink_helices(topo);

    /* ── Phase 3d: Center origami ──────────────────────────── */

    center_origami(topo);

    /* ── Phase 3e: DFS clustering ──────────────────────────── */

    dfs_cluster(topo);

    /* ── Phase 3f: Sort bodies ─────────────────────────────── */

    sort_bodies(topo);

    /* ── Phase 3g: Soft body absorption ────────────────────── */

    absorb_ssdna_loops(topo);

    /* ── Phase 3h: Box dimensions ──────────────────────────── */

    compute_box(topo);

    return topo;
}

void origami_free_topology(OrigamiTopology *topo) {
    if (!topo) return;
    free(topo->nucs);
    free(topo->groups);
    free(topo->conns);
    for (int i = 0; i < topo->num_rigid; i++)
        free(topo->rigid[i].group_ids);
    free(topo->rigid);
    for (int i = 0; i < topo->num_soft; i++)
        free(topo->soft[i].group_ids);
    free(topo->soft);
    free(topo->oligos);
    free(topo);
}
