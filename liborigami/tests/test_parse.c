/* test_parse.c — Validate cadnano JSON parsing of ucsf_ex1.json */

#include "origami.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Path to test design (relative to liborigami/) */
#define TEST_JSON "../designs/ex1.json"

int main(void) {
    printf("Parsing %s...\n", TEST_JSON);
    CadnanoDesign *d = origami_parse_json(TEST_JSON);
    assert(d != NULL && "parse returned NULL");

    /* Correct vstrand count */
    printf("  num_vstrands = %d (expected 12)\n", d->num_vstrands);
    assert(d->num_vstrands == 12);

    /* Correct num_bases */
    printf("  num_bases = %d (expected 63)\n", d->num_bases);
    assert(d->num_bases == 63);

    /* Lattice type: 63 % 21 == 0 → honeycomb */
    printf("  lattice_type = %d (expected %d = HONEYCOMB)\n",
           d->lattice_type, ORIGAMI_LATTICE_HONEYCOMB);
    assert(d->lattice_type == ORIGAMI_LATTICE_HONEYCOMB);

    /* First vstrand metadata */
    VStrand *vs0 = &d->vstrands[0];
    printf("  vs[0]: num=%d row=%d col=%d\n", vs0->num, vs0->row, vs0->col);
    assert(vs0->num == 0);
    assert(vs0->row == 14);
    assert(vs0->col == 18);
    assert(vs0->num_bases == 63);

    /* scaf connectivity: first entry is [-1,-1,-1,-1] (no connection) */
    assert(vs0->scaf[0][0] == -1);
    assert(vs0->scaf[0][1] == -1);
    assert(vs0->scaf[0][2] == -1);
    assert(vs0->scaf[0][3] == -1);

    /* There should be some active scaffold entries (not all -1) */
    int active_scaf = 0;
    for (int i = 0; i < vs0->num_bases; i++) {
        if (vs0->scaf[i][0] != -1 || vs0->scaf[i][2] != -1) {
            active_scaf++;
        }
    }
    printf("  vs[0] active scaf entries: %d\n", active_scaf);
    assert(active_scaf > 0 && "no active scaffold entries found");

    /* Verify a known active entry: scaf[5] = [1, 5, 0, 6] */
    printf("  vs[0].scaf[5] = [%d, %d, %d, %d] (expected [1, 5, 0, 6])\n",
           vs0->scaf[5][0], vs0->scaf[5][1], vs0->scaf[5][2], vs0->scaf[5][3]);
    assert(vs0->scaf[5][0] == 1);
    assert(vs0->scaf[5][1] == 5);
    assert(vs0->scaf[5][2] == 0);
    assert(vs0->scaf[5][3] == 6);

    /* skip and loop arrays are populated (all zeros for this design) */
    assert(vs0->skip != NULL);
    assert(vs0->loop != NULL);
    for (int i = 0; i < vs0->num_bases; i++) {
        assert(vs0->skip[i] == 0);
        assert(vs0->loop[i] == 0);
    }
    printf("  vs[0] skip/loop arrays: all zeros (correct for this design)\n");

    /* stap array should also be parsed */
    assert(vs0->stap != NULL);
    /* First stap entry should also be [-1,-1,-1,-1] for this design */
    assert(vs0->stap[0][0] == -1);
    assert(vs0->stap[0][1] == -1);
    assert(vs0->stap[0][2] == -1);
    assert(vs0->stap[0][3] == -1);

    /* Verify all vstrands have valid arrays */
    for (int i = 0; i < d->num_vstrands; i++) {
        assert(d->vstrands[i].scaf != NULL);
        assert(d->vstrands[i].stap != NULL);
        assert(d->vstrands[i].skip != NULL);
        assert(d->vstrands[i].loop != NULL);
        assert(d->vstrands[i].num_bases == 63);
    }
    printf("  All %d vstrands have valid arrays\n", d->num_vstrands);

    /* ── Lattice coordinate tests ──────────────────────────────── */
    printf("\n--- Lattice coordinate tests ---\n");

    LatticeCoords *coords = origami_compute_coords(d);
    assert(coords != NULL && "compute_coords returned NULL");

    /* Dimensions match design */
    assert(coords->num_vstrands == 12);
    assert(coords->num_bases == 63);
    printf("  coords: %d vstrands x %d bases\n", coords->num_vstrands, coords->num_bases);

    /* vh_to_index mapping */
    assert(coords->max_vh >= 0);
    assert(coords->vh_to_index != NULL);
    int vi0 = coords->vh_to_index[0];
    assert(vi0 >= 0 && vi0 < 12);
    printf("  vh_to_index[0] = %d\n", vi0);

    /* Helper: tolerance for floating-point comparison */
    #define TOL 1e-4
    #define APPROX(a, b) (fabs((a) - (b)) < TOL)

    /* Expected values for vh0 (row=14, col=18, honeycomb, even parity):
     *   Normalized row=0, col=2 (delta_row=14, delta_col=16)
     *   origin_x = 2 * 1.0 * 1.732051 = 3.464102
     *   origin_y = -0*3.0 + 1.0 + 1.0 = 2.0
     *   After Y-flip: axis_y = -2.0
     *   eulerZ = 40 deg = 0.698132 rad, rev_angle = 160 deg = 2.792527 rad
     *   Minor-groove reflection + swap at idx=0:
     *     fwd_x = 3.464102 - cos(160 deg) = 3.464102 + 0.939693 = 4.403795
     *     fwd_y = -2.0 + sin(160 deg) = -2.0 + 0.342020 = -1.657980
     *     rev_x = 3.464102 - cos(40 deg)  = 3.464102 - 0.766044 = 2.698058
     *     rev_y = -2.0 + sin(40 deg)  = -2.0 + 0.642788 = -1.357212
     */

    LatticePoint *pt0 = &coords->points[vi0 * 63 + 0];
    printf("  vh0 idx=0 axis: (%.6f, %.6f, %.6f)\n", pt0->axis[0], pt0->axis[1], pt0->axis[2]);
    printf("  vh0 idx=0 fwd:  (%.6f, %.6f, %.6f)\n", pt0->fwd[0], pt0->fwd[1], pt0->fwd[2]);
    printf("  vh0 idx=0 rev:  (%.6f, %.6f, %.6f)\n", pt0->rev[0], pt0->rev[1], pt0->rev[2]);

    assert(APPROX(pt0->axis[0], 3.464102));
    assert(APPROX(pt0->axis[1], -2.0));
    assert(APPROX(pt0->axis[2], 0.0));

    assert(APPROX(pt0->fwd[0], 4.403795));
    assert(APPROX(pt0->fwd[1], -1.657980));
    assert(APPROX(pt0->fwd[2], 0.0));
    assert(APPROX(pt0->rev[0], 2.698058));
    assert(APPROX(pt0->rev[1], -1.357212));
    assert(APPROX(pt0->rev[2], 0.0));

    /* Check idx=5: z increases */
    LatticePoint *pt5 = &coords->points[vi0 * 63 + 5];
    printf("  vh0 idx=5 axis: (%.6f, %.6f, %.6f)\n", pt5->axis[0], pt5->axis[1], pt5->axis[2]);
    assert(APPROX(pt5->axis[2], 5 * 0.34));  /* z = 1.7 */
    assert(pt5->axis[2] > pt0->axis[2]);      /* z increases with index */

    /* Forward and reverse phosphates are at different angles */
    double fwd_dx = pt0->fwd[0] - pt0->axis[0];
    double fwd_dy = pt0->fwd[1] - pt0->axis[1];
    double rev_dx = pt0->rev[0] - pt0->axis[0];
    double rev_dy = pt0->rev[1] - pt0->axis[1];
    double fwd_r = sqrt(fwd_dx*fwd_dx + fwd_dy*fwd_dy);
    double rev_r = sqrt(rev_dx*rev_dx + rev_dy*rev_dy);

    /* Backbone radius should be ~1.0 (DEFAULT_RADIUS) */
    printf("  fwd radius: %.6f, rev radius: %.6f\n", fwd_r, rev_r);
    assert(fwd_r > 0.3 && fwd_r < 2.0);
    assert(rev_r > 0.3 && rev_r < 2.0);
    assert(APPROX(fwd_r, 1.0));
    assert(APPROX(rev_r, 1.0));

    /* Fwd and rev are at different positions */
    assert(!APPROX(pt0->fwd[0], pt0->rev[0]) || !APPROX(pt0->fwd[1], pt0->rev[1]));

    /* All vstrands have non-zero coordinates (at least for idx > 0) */
    for (int i = 0; i < coords->num_vstrands; i++) {
        LatticePoint *p = &coords->points[i * 63 + 10];
        assert(p->axis[2] > 0.0);  /* z > 0 for idx=10 */
        double fr = sqrt(pow(p->fwd[0]-p->axis[0],2) + pow(p->fwd[1]-p->axis[1],2));
        assert(fr > 0.3 && fr < 2.0);
    }
    printf("  All vstrand coordinates validated\n");

    origami_free_coords(coords);

    /* Free and check no crash */
    origami_free_design(d);

    printf("All assertions passed.\n");
    return 0;
}
