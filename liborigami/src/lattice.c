/* lattice.c — Compute lattice coordinates from CadnanoDesign */

#include "origami.h"
#include <stdlib.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DEFAULT_RADIUS  1.0
#define BASE_WIDTH      0.34
#define ROOT3           1.732051

/* Honeycomb constants */
#define HC_BASES_PER_REPEAT  21
#define HC_TURNS_PER_REPEAT  2.0
#define HC_MINOR_GROOVE_DEG  120.0
#define HC_EULER_Z_DEG       40.0

/* Square constants */
#define SQ_BASES_PER_REPEAT  32
#define SQ_TURNS_PER_REPEAT  3.0
#define SQ_MINOR_GROOVE_DEG  120.0
#define SQ_EULER_Z_DEG       193.0

static int is_even_parity(int row, int col) {
    /* Python-style modulo: always non-negative, so parity is stable
       even after subtracting delta_row/delta_col (which may go negative). */
    int rp = ((row % 2) + 2) % 2;
    int cp = ((col % 2) + 2) % 2;
    return rp == cp;
}

static void honeycomb_xy(int row, int col, double *x, double *y) {
    *x = col * DEFAULT_RADIUS * ROOT3;
    if (is_even_parity(row, col))
        *y = -row * DEFAULT_RADIUS * 3.0 + DEFAULT_RADIUS + DEFAULT_RADIUS;
    else
        *y = -row * DEFAULT_RADIUS * 3.0 + DEFAULT_RADIUS;
}

static void square_xy(int row, int col, double *x, double *y) {
    *x = col * 2.0 * DEFAULT_RADIUS;
    *y = -row * 2.0 * DEFAULT_RADIUS;
}

LatticeCoords *origami_compute_coords(const CadnanoDesign *design) {
    if (!design || design->num_vstrands == 0)
        return NULL;

    LatticeCoords *coords = calloc(1, sizeof(LatticeCoords));
    if (!coords) return NULL;

    int nv = design->num_vstrands;
    int nb = design->num_bases;
    coords->num_vstrands = nv;
    coords->num_bases = nb;

    /* Allocate points array */
    coords->points = calloc((size_t)nv * nb, sizeof(LatticePoint));
    if (!coords->points) { free(coords); return NULL; }

    /* Find max vh num for vh_to_index mapping */
    int max_vh = 0;
    for (int i = 0; i < nv; i++) {
        if (design->vstrands[i].num > max_vh)
            max_vh = design->vstrands[i].num;
    }
    coords->max_vh = max_vh;

    coords->vh_to_index = malloc((size_t)(max_vh + 1) * sizeof(int));
    if (!coords->vh_to_index) {
        free(coords->points);
        free(coords);
        return NULL;
    }
    for (int i = 0; i <= max_vh; i++)
        coords->vh_to_index[i] = -1;
    for (int i = 0; i < nv; i++)
        coords->vh_to_index[design->vstrands[i].num] = i;

    /* Compute row/col normalization deltas (matching v2decode.py:68-73) */
    int min_row = 100000, max_row_v = -100000;
    int min_col = 100000, max_col_v = -100000;
    for (int i = 0; i < nv; i++) {
        int r = design->vstrands[i].row;
        int c = design->vstrands[i].col;
        if (r < min_row) min_row = r;
        if (r > max_row_v) max_row_v = r;
        if (c < min_col) min_col = c;
        if (c > max_col_v) max_col_v = c;
    }

    int delta_row = (max_row_v + min_row) / 2;
    if (delta_row & 1) delta_row += 1;
    int delta_col = (max_col_v + min_col) / 2;
    if (delta_col & 1) delta_col += 1;

    /* Select lattice-specific parameters */
    int is_honeycomb = (design->lattice_type == ORIGAMI_LATTICE_HONEYCOMB);

    double twist_per_base, euler_z_rad, minor_groove_rad;

    if (is_honeycomb) {
        twist_per_base = HC_TURNS_PER_REPEAT * 2.0 * M_PI / HC_BASES_PER_REPEAT;
        euler_z_rad = HC_EULER_Z_DEG * M_PI / 180.0;
        minor_groove_rad = HC_MINOR_GROOVE_DEG * M_PI / 180.0;
    } else {
        twist_per_base = SQ_TURNS_PER_REPEAT * 2.0 * M_PI / SQ_BASES_PER_REPEAT;
        euler_z_rad = SQ_EULER_Z_DEG * M_PI / 180.0;
        minor_groove_rad = SQ_MINOR_GROOVE_DEG * M_PI / 180.0;
    }

    /* Compute coordinates for each vstrand */
    for (int vi = 0; vi < nv; vi++) {
        VStrand *vs = &design->vstrands[vi];
        int row = vs->row - delta_row;
        int col = vs->col - delta_col;

        /* Compute helix axis origin XY */
        double origin_x, origin_y;
        if (is_honeycomb)
            honeycomb_xy(row, col, &origin_x, &origin_y);
        else
            square_xy(row, col, &origin_x, &origin_y);

        /* Compute per-base coordinates */
        for (int idx = 0; idx < nb; idx++) {
            LatticePoint *pt = &coords->points[vi * nb + idx];
            double z = idx * BASE_WIDTH;

            double fwd_angle = -(double)idx * twist_per_base + euler_z_rad;
            double rev_angle = fwd_angle + minor_groove_rad;

            double raw_fwd_x = origin_x + DEFAULT_RADIUS * cos(fwd_angle);
            double raw_fwd_y = origin_y + DEFAULT_RADIUS * sin(fwd_angle);
            double raw_rev_x = origin_x + DEFAULT_RADIUS * cos(rev_angle);
            double raw_rev_y = origin_y + DEFAULT_RADIUS * sin(rev_angle);

            /* Axis point (helix center) */
            pt->axis[0] = origin_x;
            pt->axis[1] = -origin_y;
            pt->axis[2] = z;

            /* Reflect across axis and swap (raw_rev, raw_fwd) after Y-flip
               so the 120-deg P-B-P cleft straddles the physical minor groove,
               matching Origami.get_coordinates in origamimodels/origami.py. */
            pt->fwd[0] = 2.0 * pt->axis[0] - raw_rev_x;
            pt->fwd[1] = 2.0 * pt->axis[1] - (-raw_rev_y);
            pt->fwd[2] = z;

            pt->rev[0] = 2.0 * pt->axis[0] - raw_fwd_x;
            pt->rev[1] = 2.0 * pt->axis[1] - (-raw_fwd_y);
            pt->rev[2] = z;
        }
    }

    return coords;
}

void origami_free_coords(LatticeCoords *coords) {
    if (!coords) return;
    free(coords->points);
    free(coords->vh_to_index);
    free(coords);
}
