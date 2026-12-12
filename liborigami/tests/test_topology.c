/* test_topology.c — Validate topology construction on ucsf_ex1.json */

#include "origami.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define TEST_JSON "../designs/ex1.json"

int main(void) {
    /* ── Parse and compute coords ──────────────────────────────── */
    printf("Parsing %s...\n", TEST_JSON);
    CadnanoDesign *d = origami_parse_json(TEST_JSON);
    assert(d != NULL && "parse returned NULL");

    printf("Computing lattice coordinates...\n");
    LatticeCoords *coords = origami_compute_coords(d);
    assert(coords != NULL && "compute_coords returned NULL");

    /* ── Build topology ────────────────────────────────────────── */
    printf("Building topology...\n");
    OrigamiTopology *topo = origami_build_topology(d, coords);
    assert(topo != NULL && "build_topology returned NULL");

    /* ── 1. Basic counts ───────────────────────────────────────── */
    printf("\n--- Basic counts ---\n");
    printf("  num_nucs   = %d\n", topo->num_nucs);
    printf("  num_groups = %d\n", topo->num_groups);
    printf("  num_oligos = %d\n", topo->num_oligos);
    printf("  num_conns  = %d\n", topo->num_conns);
    printf("  num_rigid  = %d\n", topo->num_rigid);
    printf("  num_soft   = %d\n", topo->num_soft);

    assert(topo->num_nucs > 0 && "no nucleotides created");
    assert(topo->num_groups > 0 && "no groups created");
    assert(topo->num_oligos > 0 && "no oligos created");
    assert(topo->num_conns > 0 && "no connections created");

    /* Count valid nucleotides */
    int valid_nucs = 0;
    for (int i = 0; i < topo->num_nucs; i++) {
        if (topo->nucs[i].valid) valid_nucs++;
    }
    printf("  valid_nucs = %d\n", valid_nucs);
    assert(valid_nucs > 0);

    /* ── 2. Oligo chain integrity ──────────────────────────────── */
    printf("\n--- Oligo chain integrity ---\n");
    for (int oi = 0; oi < topo->num_oligos; oi++) {
        Oligo *ol = &topo->oligos[oi];
        int chain_len = 0;
        int cur = ol->first_nuc;
        int max_walk = topo->num_nucs + 1; /* prevent infinite loop */

        while (cur >= 0 && chain_len < max_walk) {
            assert(cur >= 0 && cur < topo->num_nucs);
            chain_len++;
            int next = topo->nucs[cur].next_nuc;
            /* For circular: stop when we reach first again */
            if (ol->is_circular && next == ol->first_nuc) break;
            cur = next;
        }
        assert(chain_len > 0);
        if (oi < 5 || oi == topo->num_oligos - 1)
            printf("  oligo %d: len=%d scaffold=%d circular=%d\n",
                   oi, chain_len, ol->is_scaffold, ol->is_circular);
    }
    printf("  All %d oligo chains traversed successfully\n", topo->num_oligos);

    /* ── 3. Group classification ───────────────────────────────── */
    printf("\n--- Group classification ---\n");
    int ds_count = 0, ss_count = 0;
    for (int gi = 0; gi < topo->num_groups; gi++) {
        NucGroup *g = &topo->groups[gi];
        if (!g->valid) continue;
        if (g->is_dsdna) ds_count++;
        else ss_count++;
    }
    printf("  dsDNA groups: %d\n", ds_count);
    printf("  ssDNA groups: %d\n", ss_count);
    assert(ds_count > 0 && "no dsDNA groups found");
    /* Note: ucsf_ex1 may have all dsDNA groups if scaffold/staple fully overlap */
    assert((ds_count + ss_count) > 0 && "no valid groups");

    /* Verify dsDNA groups have both fwd and rev nucleotides */
    for (int gi = 0; gi < topo->num_groups; gi++) {
        NucGroup *g = &topo->groups[gi];
        if (!g->valid || !g->is_dsdna) continue;
        assert(g->nuc_fwd >= 0 && "dsDNA group missing fwd nucleotide");
        assert(g->nuc_rev >= 0 && "dsDNA group missing rev nucleotide");
    }
    printf("  All dsDNA groups have both fwd and rev nucleotides\n");

    /* ── 4. Connection types ───────────────────────────────────── */
    printf("\n--- Connection types ---\n");
    int rigid_conns = 0, cross_conns = 0, soft_conns = 0;
    int backbone_conns = 0, crossover_conns = 0, longrange_conns = 0;

    for (int ci = 0; ci < topo->num_conns; ci++) {
        Connection *c = &topo->conns[ci];
        switch (c->type) {
            case CONN_TYPE_RIGID: rigid_conns++; break;
            case CONN_TYPE_CROSS: cross_conns++; break;
            case CONN_TYPE_SOFT:  soft_conns++;  break;
        }
        switch (c->code) {
            case CONN_CODE_BACKBONE:  backbone_conns++;  break;
            case CONN_CODE_CROSSOVER: crossover_conns++; break;
            case CONN_CODE_LONGRANGE: longrange_conns++; break;
        }
    }
    printf("  rigid connections:    %d\n", rigid_conns);
    printf("  cross connections:    %d\n", cross_conns);
    printf("  soft connections:     %d\n", soft_conns);
    printf("  backbone connections: %d\n", backbone_conns);
    printf("  crossover connections: %d\n", crossover_conns);
    printf("  longrange connections: %d\n", longrange_conns);

    assert(rigid_conns > 0 && "no rigid connections");
    assert(cross_conns > 0 && "no cross connections");
    /* soft_conns may be 0 for fully dsDNA designs */
    assert((rigid_conns + cross_conns + soft_conns) > 0);

    /* ── 5. Body validation ────────────────────────────────────── */
    printf("\n--- Body validation ---\n");
    assert(topo->num_rigid > 0 && "no rigid bodies");

    for (int i = 0; i < topo->num_rigid; i++) {
        OrigamiBody *rb = &topo->rigid[i];
        assert(rb->num_groups > 1 && "rigid body should have >1 group");
        assert(rb->is_rigid == 1);
        assert(rb->group_ids != NULL);
    }
    printf("  %d rigid bodies, all with >1 group\n", topo->num_rigid);

    /* Soft bodies (if any) should have exactly 1 group each */
    for (int i = 0; i < topo->num_soft; i++) {
        OrigamiBody *sb = &topo->soft[i];
        assert(sb->num_groups == 1 && "soft body should have exactly 1 group");
        assert(sb->is_rigid == 0);
    }
    printf("  %d soft bodies\n", topo->num_soft);

    /* ── 6. Box dimensions ─────────────────────────────────────── */
    printf("\n--- Box dimensions ---\n");
    printf("  box: %.2f x %.2f x %.2f\n", topo->box[0], topo->box[1], topo->box[2]);
    assert(topo->box[0] > 0 && "box Lx should be > 0");
    assert(topo->box[1] > 0 && "box Ly should be > 0");
    assert(topo->box[2] > 0 && "box Lz should be > 0");

    /* ── 7. Pair nucleotides ───────────────────────────────────── */
    printf("\n--- Pair nucleotides ---\n");
    int pair_count = 0;
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        if (topo->nucs[ni].valid && topo->nucs[ni].pair_nuc >= 0)
            pair_count++;
    }
    printf("  nucleotides with pair: %d\n", pair_count);
    assert(pair_count > 0 && "no pair nucleotides assigned");
    /* Pairs should be even (bidirectional) */
    assert(pair_count % 2 == 0 && "pair count should be even");

    /* ── 8. Crossover connections ──────────────────────────────── */
    printf("\n--- Crossover connections ---\n");
    int xover_conn_count = 0;
    for (int ci = 0; ci < topo->num_conns; ci++) {
        if (topo->conns[ci].code == CONN_CODE_CROSSOVER)
            xover_conn_count++;
    }
    printf("  crossover connections: %d\n", xover_conn_count);
    assert(xover_conn_count > 0 && "no crossover connections found");

    /* ── 9. Coordinate sanity ──────────────────────────────────── */
    printf("\n--- Coordinate sanity ---\n");
    /* After centering, COM should be near origin */
    double com[3] = {0, 0, 0};
    int cc = 0;
    for (int ni = 0; ni < topo->num_nucs; ni++) {
        Nucleotide *n = &topo->nucs[ni];
        if (!n->valid) continue;
        for (int dd = 0; dd < 3; dd++) {
            com[dd] += n->pos_base[dd] + n->pos_phosphate[dd];
        }
        cc += 2;
    }
    if (cc > 0) {
        for (int dd = 0; dd < 3; dd++) com[dd] /= cc;
    }
    printf("  COM after centering: (%.4f, %.4f, %.4f)\n", com[0], com[1], com[2]);
    assert(fabs(com[0]) < 0.01 && "COM X not centered");
    assert(fabs(com[1]) < 0.01 && "COM Y not centered");
    assert(fabs(com[2]) < 0.01 && "COM Z not centered");

    /* ── Cleanup ───────────────────────────────────────────────── */
    origami_free_topology(topo);
    origami_free_coords(coords);
    origami_free_design(d);

    printf("\nAll topology tests passed.\n");
    return 0;
}
