/* test_sim_prep.c — Validate RB and UC3B snapshot generation on ucsf_ex1.json */

#include "origami.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_JSON "../designs/ex1.json"

static int has_bond_type(const InteractionArrays *ia, const char *name) {
    for (int i = 0; i < ia->num_types; i++) {
        if (strcmp(ia->type_names[i], name) == 0) return 1;
    }
    return 0;
}

static int has_type_name(const ParticleArrays *p, const char *name) {
    for (int i = 0; i < p->num_types; i++) {
        if (strcmp(p->type_names[i], name) == 0) return 1;
    }
    return 0;
}

int main(void) {
    /* ── Parse + build topology ───────────────────────────────── */
    printf("Parsing %s...\n", TEST_JSON);
    CadnanoDesign *d = origami_parse_json(TEST_JSON);
    assert(d != NULL && "parse returned NULL");

    LatticeCoords *coords = origami_compute_coords(d);
    assert(coords != NULL && "compute_coords returned NULL");

    OrigamiTopology *topo = origami_build_topology(d, coords);
    assert(topo != NULL && "build_topology returned NULL");

    printf("Topology: %d nucs, %d groups, %d rigid bodies, %d soft bodies\n",
           topo->num_nucs, topo->num_groups, topo->num_rigid, topo->num_soft);

    /* ── Test RB snapshot ─────────────────────────────────────── */
    printf("\n=== RB Snapshot ===\n");
    HoomdSnapshot *rb = origami_build_rb_snapshot(topo);
    assert(rb != NULL && "RB snapshot returned NULL");

    printf("  particles: %d\n", rb->particles.num_particles);
    printf("  types:     %d\n", rb->particles.num_types);
    printf("  bonds:     %d\n", rb->bonds.count);
    printf("  bond types: %d\n", rb->bonds.num_types);

    assert(rb->particles.num_particles > 0 && "no RB particles");
    assert(rb->particles.num_types > 0 && "no RB types");

    /* Check that expected types exist */
    assert(has_type_name(&rb->particles, "phosphate") && "missing phosphate type");
    assert(has_type_name(&rb->particles, "base") && "missing base type");
    assert(has_type_name(&rb->particles, "dummy") && "missing dummy type");

    /* Check rigid body center types */
    assert(has_type_name(&rb->particles, "rigidbody.0") && "missing rigidbody.0 type");

    /* Print type names */
    printf("  Type names: ");
    for (int i = 0; i < rb->particles.num_types && i < 10; i++)
        printf("%s ", rb->particles.type_names[i]);
    if (rb->particles.num_types > 10) printf("...");
    printf("\n");

    /* Check bonds */
    if (rb->bonds.count > 0) {
        printf("  Bond type names: ");
        for (int i = 0; i < rb->bonds.num_types; i++)
            printf("%s ", rb->bonds.type_names[i]);
        printf("\n");
    }

    /* Verify particle positions are valid */
    for (int i = 0; i < rb->particles.num_particles * 3; i++) {
        assert(rb->particles.positions[i] == rb->particles.positions[i] && "NaN in positions");
    }

    printf("  RB snapshot OK\n");

    /* ── Test UC3B snapshot ───────────────────────────────────── */
    printf("\n=== UC3B Snapshot ===\n");
    HoomdSnapshot *cg = origami_build_uc3b_snapshot(topo);
    assert(cg != NULL && "UC3B snapshot returned NULL");

    printf("  particles:  %d\n", cg->particles.num_particles);
    printf("  types:      %d\n", cg->particles.num_types);
    printf("  bonds:      %d\n", cg->bonds.count);
    printf("  bond types: %d\n", cg->bonds.num_types);
    printf("  angles:     %d\n", cg->angles.count);
    printf("  angle types: %d\n", cg->angles.num_types);
    printf("  dihedrals:  %d\n", cg->dihedrals.count);
    printf("  dih types:  %d\n", cg->dihedrals.num_types);
    printf("  lj_pairs:   %d\n", cg->num_lj_pairs);
    printf("  crossover particles: %d\n", cg->num_crossover_particles);
    printf("  soft particles: %d\n", cg->num_soft_particles);

    assert(cg->particles.num_particles > 0 && "no UC3B particles");
    assert(cg->bonds.count > 0 && "no UC3B bonds");
    assert(cg->angles.count > 0 && "no UC3B angles");
    assert(cg->dihedrals.count > 0 && "no UC3B dihedrals");
    assert(cg->num_lj_pairs > 0 && "no UC3B LJ pairs");

    /* Check expected bond types */
    printf("  Bond types: ");
    for (int i = 0; i < cg->bonds.num_types; i++)
        printf("%s ", cg->bonds.type_names[i]);
    printf("\n");

    assert(has_bond_type(&cg->bonds, "p-p-rigid-near") && "missing p-p-rigid-near bond type");
    assert(has_bond_type(&cg->bonds, "p-b") && "missing p-b bond type");
    assert(has_bond_type(&cg->bonds, "b-b-near") && "missing b-b-near bond type");
    assert(has_bond_type(&cg->bonds, "p-p-cross") && "missing p-p-cross bond type");
    assert(has_bond_type(&cg->bonds, "b-b-cross") && "missing b-b-cross bond type");

    /* Check expected angle types */
    printf("  Angle types: ");
    for (int i = 0; i < cg->angles.num_types; i++)
        printf("%s ", cg->angles.type_names[i]);
    printf("\n");

    assert(has_bond_type(&cg->angles, "b-b-p-angle-near") && "missing b-b-p-angle-near angle type");
    assert(has_bond_type(&cg->angles, "axis-angle-near") && "missing axis-angle-near angle type");
    assert(has_bond_type(&cg->angles, "p-b-p-angle") && "missing p-b-p-angle angle type");

    /* Check expected dihedral types */
    printf("  Dihedral types: ");
    for (int i = 0; i < cg->dihedrals.num_types; i++)
        printf("%s ", cg->dihedrals.type_names[i]);
    printf("\n");

    assert(has_bond_type(&cg->dihedrals, "backbone-dihedral-near") && "missing backbone-dihedral-near");

    /* Check LJ categories */
    int lj_cat_counts[5] = {0};
    for (int i = 0; i < cg->num_lj_pairs; i++) {
        assert(cg->lj_category[i] >= 0 && cg->lj_category[i] <= 4);
        lj_cat_counts[cg->lj_category[i]]++;
    }
    printf("  LJ categories: h-h=%d p-p-intrin=%d p-p-inter=%d p-b=%d b-b=%d\n",
           lj_cat_counts[0], lj_cat_counts[1], lj_cat_counts[2],
           lj_cat_counts[3], lj_cat_counts[4]);

    /* Check that LJ pair names are valid */
    for (int i = 0; i < cg->num_lj_pairs; i++) {
        assert(cg->lj_pairs[i].type_a != NULL);
        assert(cg->lj_pairs[i].type_b != NULL);
        assert(strlen(cg->lj_pairs[i].type_a) > 0);
        assert(strlen(cg->lj_pairs[i].type_b) > 0);
    }

    /* Verify particle positions are valid */
    for (int i = 0; i < cg->particles.num_particles * 3; i++) {
        assert(cg->particles.positions[i] == cg->particles.positions[i] && "NaN in UC3B positions");
    }

    /* Check bond group indices are in range */
    for (int i = 0; i < cg->bonds.count * 2; i++) {
        assert(cg->bonds.groups[i] >= 0 && cg->bonds.groups[i] < cg->particles.num_particles &&
               "bond particle ID out of range");
    }

    /* Check angle group indices are in range */
    for (int i = 0; i < cg->angles.count * 3; i++) {
        assert(cg->angles.groups[i] >= 0 && cg->angles.groups[i] < cg->particles.num_particles &&
               "angle particle ID out of range");
    }

    /* Check dihedral group indices are in range */
    for (int i = 0; i < cg->dihedrals.count * 4; i++) {
        assert(cg->dihedrals.groups[i] >= 0 && cg->dihedrals.groups[i] < cg->particles.num_particles &&
               "dihedral particle ID out of range");
    }

    printf("  UC3B snapshot OK\n");

    /* ── Test convenience functions ───────────────────────────── */
    printf("\n=== Convenience Functions ===\n");

    HoomdSnapshot *rb2 = origami_from_json_rb(TEST_JSON);
    assert(rb2 != NULL && "origami_from_json_rb returned NULL");
    assert(rb2->particles.num_particles > 0);
    printf("  origami_from_json_rb: %d particles\n", rb2->particles.num_particles);
    origami_free_snapshot(rb2);

    HoomdSnapshot *cg2 = origami_from_json_uc3b(TEST_JSON);
    assert(cg2 != NULL && "origami_from_json_uc3b returned NULL");
    assert(cg2->particles.num_particles > 0);
    printf("  origami_from_json_uc3b: %d particles\n", cg2->particles.num_particles);
    origami_free_snapshot(cg2);

    printf("  Convenience functions OK\n");

    /* ── Cleanup ──────────────────────────────────────────────── */
    origami_free_snapshot(rb);
    origami_free_snapshot(cg);
    origami_free_topology(topo);
    origami_free_coords(coords);
    origami_free_design(d);

    printf("\nAll sim_prep tests passed.\n");
    return 0;
}
