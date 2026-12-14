/*
 * uc3b_fire.c — Pure C99 multithreaded UC3B fast-FIRE minimizer.
 *
 * Reads a HOOMD GSD v2 file directly (zero Python, zero HOOMD startup),
 * evaluates the exact frozen UC3B force field (harmonic bonds, harmonic angles,
 * harmonic-rad dihedrals with crossover phase-strain bins, and shifted WCA LJ
 * with bond exclusions via a 3D cell-list + Verlet neighbor list), runs HOOMD-
 * matched FIRE energy minimization in parallel with pthreads, and writes out
 * the minimized GSD file.
 *
 * Build (macOS / Linux):
 *   clang -O3 -ffast-math -mcpu=native -pthread uc3b_fire.c -o uc3b_fire -lm
 */

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------------- Minimal GSD v2 Reader / In-place Writer ---------------- */

typedef struct {
    uint64_t frame;
    uint64_t N;
    int64_t location;
    uint32_t M;
    uint16_t id;
    uint8_t type;
    uint8_t flags;
} __attribute__((packed)) GsdIndexEntry;

typedef struct {
    uint8_t *raw_file;
    size_t raw_size;
    int64_t pos_location;
    uint32_t N;
    uint32_t n_ptypes;
    char ptypes[64][32];
    uint32_t *ptypeid;
    double *pos;  /* 3*N */
    double *vel;  /* 3*N */

    uint32_t n_btypes, n_bonds;
    char btypes[64][32];
    uint32_t *btypeid;
    int32_t *bgroup; /* 2*n_bonds */

    uint32_t n_atypes, n_angles;
    char atypes[64][32];
    uint32_t *atypeid;
    int32_t *agroup; /* 3*n_angles */

    uint32_t n_dtypes, n_dihedrals;
    char dtypes[128][48];
    uint32_t *dtypeid;
    int32_t *dgroup; /* 4*n_dihedrals */
} System;

static size_t gsd_dtype_size(uint8_t t) {
    switch (t) {
        case 1: case 5: return 1;
        case 2: case 6: return 2;
        case 3: case 7: case 9: return 4;
        case 4: case 8: case 10: return 8;
        default: return 0;
    }
}

static int load_gsd(const char *path, System *sys) {
    memset(sys, 0, sizeof(*sys));
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror("fopen"); return -1; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    sys->raw_size = (size_t)fsz;
    sys->raw_file = (uint8_t *)malloc(sys->raw_size);
    if (fread(sys->raw_file, 1, sys->raw_size, fp) != sys->raw_size) {
        fclose(fp); return -1;
    }
    fclose(fp);

    uint64_t idx_loc, idx_alloc, nl_loc, nl_alloc;
    memcpy(&idx_loc,   sys->raw_file + 8,  8);
    memcpy(&idx_alloc, sys->raw_file + 16, 8);
    memcpy(&nl_loc,    sys->raw_file + 24, 8);
    memcpy(&nl_alloc,  sys->raw_file + 32, 8);

    /* Parse null-separated namelist */
    char **names = (char **)calloc(nl_alloc * 8 + 16, sizeof(char *));
    size_t nl_bytes = (size_t)(nl_alloc * 64);
    const char *nl_ptr = (const char *)(sys->raw_file + nl_loc);
    size_t n_names = 0, off = 0;
    while (off < nl_bytes) {
        if (nl_ptr[off] == '\0') { off++; continue; }
        names[n_names++] = (char *)(nl_ptr + off);
        off += strlen(nl_ptr + off) + 1;
    }

    const GsdIndexEntry *entries = (const GsdIndexEntry *)(sys->raw_file + idx_loc);
    for (uint64_t k = 0; k < idx_alloc; k++) {
        GsdIndexEntry e = entries[k];
        if (e.location == 0) break;
        if (e.frame != 0) continue;
        if (e.id >= n_names) continue;
        const char *nm = names[e.id];
        const uint8_t *dat = sys->raw_file + e.location;
        size_t esz = gsd_dtype_size(e.type);

        if (strcmp(nm, "particles/N") == 0) {
            memcpy(&sys->N, dat, 4);
        } else if (strcmp(nm, "particles/types") == 0) {
            sys->n_ptypes = (uint32_t)e.N;
            for (uint32_t i = 0; i < sys->n_ptypes && i < 64; i++) {
                size_t len = e.M < 31 ? e.M : 31;
                memcpy(sys->ptypes[i], dat + i * e.M, len);
                sys->ptypes[i][len] = '\0';
            }
        } else if (strcmp(nm, "particles/typeid") == 0) {
            sys->ptypeid = (uint32_t *)malloc(e.N * sizeof(uint32_t));
            memcpy(sys->ptypeid, dat, e.N * 4);
        } else if (strcmp(nm, "particles/position") == 0) {
            sys->N = (uint32_t)e.N;
            sys->pos_location = e.location;
            sys->pos = (double *)malloc(3 * e.N * sizeof(double));
            sys->vel = (double *)calloc(3 * e.N, sizeof(double));
            if (esz == 4) {
                const float *f = (const float *)dat;
                for (size_t i = 0; i < 3 * e.N; i++) sys->pos[i] = (double)f[i];
            } else {
                memcpy(sys->pos, dat, 3 * e.N * sizeof(double));
            }
        } else if (strcmp(nm, "bonds/types") == 0) {
            sys->n_btypes = (uint32_t)e.N;
            for (uint32_t i = 0; i < sys->n_btypes && i < 64; i++) {
                size_t len = e.M < 31 ? e.M : 31;
                memcpy(sys->btypes[i], dat + i * e.M, len);
                sys->btypes[i][len] = '\0';
            }
        } else if (strcmp(nm, "bonds/typeid") == 0) {
            sys->n_bonds = (uint32_t)e.N;
            sys->btypeid = (uint32_t *)malloc(e.N * sizeof(uint32_t));
            memcpy(sys->btypeid, dat, e.N * 4);
        } else if (strcmp(nm, "bonds/group") == 0) {
            sys->n_bonds = (uint32_t)e.N;
            sys->bgroup = (int32_t *)malloc(2 * e.N * sizeof(int32_t));
            memcpy(sys->bgroup, dat, 2 * e.N * 4);
        } else if (strcmp(nm, "angles/types") == 0) {
            sys->n_atypes = (uint32_t)e.N;
            for (uint32_t i = 0; i < sys->n_atypes && i < 64; i++) {
                size_t len = e.M < 31 ? e.M : 31;
                memcpy(sys->atypes[i], dat + i * e.M, len);
                sys->atypes[i][len] = '\0';
            }
        } else if (strcmp(nm, "angles/typeid") == 0) {
            sys->n_angles = (uint32_t)e.N;
            sys->atypeid = (uint32_t *)malloc(e.N * sizeof(uint32_t));
            memcpy(sys->atypeid, dat, e.N * 4);
        } else if (strcmp(nm, "angles/group") == 0) {
            sys->n_angles = (uint32_t)e.N;
            sys->agroup = (int32_t *)malloc(3 * e.N * sizeof(int32_t));
            memcpy(sys->agroup, dat, 3 * e.N * 4);
        } else if (strcmp(nm, "dihedrals/types") == 0) {
            sys->n_dtypes = (uint32_t)e.N;
            for (uint32_t i = 0; i < sys->n_dtypes && i < 128; i++) {
                size_t len = e.M < 47 ? e.M : 47;
                memcpy(sys->dtypes[i], dat + i * e.M, len);
                sys->dtypes[i][len] = '\0';
            }
        } else if (strcmp(nm, "dihedrals/typeid") == 0) {
            sys->n_dihedrals = (uint32_t)e.N;
            sys->dtypeid = (uint32_t *)malloc(e.N * sizeof(uint32_t));
            memcpy(sys->dtypeid, dat, e.N * 4);
        } else if (strcmp(nm, "dihedrals/group") == 0) {
            sys->n_dihedrals = (uint32_t)e.N;
            sys->dgroup = (int32_t *)malloc(4 * e.N * sizeof(int32_t));
            memcpy(sys->dgroup, dat, 4 * e.N * 4);
        }
    }
    free(names);
    return 0;
}

static int write_gsd(const char *path, const System *sys) {
    uint8_t *buf = (uint8_t *)malloc(sys->raw_size);
    memcpy(buf, sys->raw_file, sys->raw_size);
    float *fpos = (float *)(buf + sys->pos_location);
    for (size_t i = 0; i < 3 * (size_t)sys->N; i++) fpos[i] = (float)sys->pos[i];
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); perror("fopen out"); return -1; }
    fwrite(buf, 1, sys->raw_size, fp);
    fclose(fp);
    free(buf);
    return 0;
}

/* ---------------- Frozen UC3B 6.40 A Force-Field Parameters ---------------- */

typedef struct {
    double bond_k[64], bond_r0[64];
    double angle_k[64], angle_t0[64];
    double dih_k[128], dih_p0[128], dih_delta[128];
    double lj_eps[64][64], lj_sig2[64][64], lj_rcut2[64][64];
    double max_rcut;
    int is_honeycomb;
} FFParams;

static int parse_ptype(const char *s, char *atom, int *rb) {
    const char *d1 = strchr(s, '.');
    if (!d1) return -1;
    size_t alen = (size_t)(d1 - s);
    if (alen > 15) alen = 15;
    memcpy(atom, s, alen);
    atom[alen] = '\0';
    *rb = atoi(d1 + 1);
    return 0;
}

static void init_ff_params(const System *sys, FFParams *ff, int is_honeycomb) {
    memset(ff, 0, sizeof(*ff));
    ff->is_honeycomb = is_honeycomb;

    /* Bonds */
    for (uint32_t i = 0; i < sys->n_btypes; i++) {
        const char *t = sys->btypes[i];
        if (strncmp(t, "p-p-rigid", 9) == 0) {
            ff->bond_k[i] = 1200.0; ff->bond_r0[i] = 0.6805310069115221;
        } else if (strncmp(t, "p-p-soft", 8) == 0) {
            ff->bond_k[i] = 1000.0; ff->bond_r0[i] = 0.6805310069115221;
        } else if (strcmp(t, "p-p-cross") == 0) {
            ff->bond_k[i] = 1000.0; ff->bond_r0[i] = 0.68;
        } else if (strcmp(t, "p-b") == 0) {
            ff->bond_k[i] = 1000.0; ff->bond_r0[i] = 0.9776873275;
        } else if (strncmp(t, "b-b-near", 8) == 0 || strncmp(t, "b-b-far", 7) == 0) {
            ff->bond_k[i] = 1000.0; ff->bond_r0[i] = 0.2962962204;
        } else if (strncmp(t, "b-b-cross", 9) == 0) {
            ff->bond_k[i] = 1000.0; ff->bond_r0[i] = 2.159805511;
        }
    }

    /* Angles (frozen 6.40 A minor-groove parameters: dep=0.5 rad, arr=1.1 rad on both lattices) */
    const double dep_r0 = 0.5;
    const double arr_r0 = 1.1;
    for (uint32_t i = 0; i < sys->n_atypes; i++) {
        const char *t = sys->atypes[i];
        if (strcmp(t, "p-b-p-angle") == 0) {
            ff->angle_k[i] = 200.0; ff->angle_t0[i] = 2.0943951023931953;
        } else if (strcmp(t, "axis-angle-near") == 0 || strcmp(t, "axis-angle-far") == 0) {
            ff->angle_k[i] = 800.0; ff->angle_t0[i] = M_PI;
        } else if (strcmp(t, "axis-angle-near-nick") == 0 || strcmp(t, "axis-angle-far-nick") == 0) {
            ff->angle_k[i] = 80.0; ff->angle_t0[i] = M_PI;
        } else if (strcmp(t, "b-b-p-angle-near") == 0 || strcmp(t, "b-b-p-angle-far") == 0) {
            ff->angle_k[i] = 1000.0; ff->angle_t0[i] = 0.5 * M_PI;
        } else if (strcmp(t, "b-b-p-angle-near-nick") == 0 || strcmp(t, "b-b-p-angle-far-nick") == 0) {
            ff->angle_k[i] = 0.0; ff->angle_t0[i] = 0.5 * M_PI;
        } else if (strcmp(t, "b-b-cross-angle") == 0) {
            ff->angle_k[i] = 1000.0;
            ff->angle_t0[i] = is_honeycomb ? 1.535889742 : 1.658062789;
        } else if (strcmp(t, "p-p-cross-angle-departure") == 0) {
            ff->angle_k[i] = 100.0; ff->angle_t0[i] = dep_r0;
        } else if (strcmp(t, "p-p-cross-angle-arrival") == 0) {
            ff->angle_k[i] = 100.0; ff->angle_t0[i] = arr_r0;
        }
    }

    /* Dihedrals (harmonic-rad, crossover phi_scale = +1.600520213) */
    const double xo_k = 24.82;
    const double xo_p0 = -0.0872664626;
    const double xo_scale = 1.600520213;
    for (uint32_t i = 0; i < sys->n_dtypes; i++) {
        const char *t = sys->dtypes[i];
        if (strcmp(t, "backbone-dihedral-near") == 0 || strcmp(t, "backbone-dihedral-far") == 0) {
            ff->dih_k[i] = 0.0761544; ff->dih_p0[i] = 0.5983986006837702;
        } else if (strcmp(t, "backbone-dihedral-near-nick") == 0 || strcmp(t, "backbone-dihedral-far-nick") == 0) {
            ff->dih_k[i] = 0.0021323232; ff->dih_p0[i] = 0.5983986006837702;
        } else if (strcmp(t, "b-b-cross-dihedral") == 0) {
            ff->dih_k[i] = xo_k; ff->dih_p0[i] = xo_p0; ff->dih_delta[i] = 1.2;
        } else if (strncmp(t, "b-b-cross-dihedral-strain-", 26) == 0) {
            const char *code = t + 26;
            double sign = (code[0] == 'm') ? -1.0 : 1.0;
            double deg = sign * (double)atoi(code + 1) / 10.0;
            double strain_rad = deg * M_PI / 180.0;
            ff->dih_k[i] = xo_k;
            ff->dih_p0[i] = xo_p0 - 12.0 * strain_rad;
            ff->dih_delta[i] = 1.2;
        }
    }

    /* Shifted WCA LJ pairs matching sim_prep.py + enable_electrostatics_full() */
    const double two16 = pow(2.0, 1.0 / 6.0);
    ff->max_rcut = 0.0;
    for (uint32_t a = 0; a < sys->n_ptypes; a++) {
        char atom_a[16]; int rb_a = -1;
        parse_ptype(sys->ptypes[a], atom_a, &rb_a);
        for (uint32_t b = a; b < sys->n_ptypes; b++) {
            char atom_b[16]; int rb_b = -1;
            parse_ptype(sys->ptypes[b], atom_b, &rb_b);
            double eps = 0.0, sig = 0.0;
            if (strcmp(atom_a, "phosphate") == 0 && strcmp(atom_b, "phosphate") == 0) {
                /* el-p-p replaces both p-p-intrin and p-p-inter */
                eps = 0.11723; sig = 0.951;
            } else if (strcmp(atom_a, "base") == 0 && strcmp(atom_b, "base") == 0) {
                if (a != b && rb_a >= 0 && rb_b >= 0 && rb_a == rb_b) {
                    eps = 1.0; sig = 0.85; /* h-h */
                }
            } else if ((strcmp(atom_a, "phosphate") == 0 && strcmp(atom_b, "base") == 0) ||
                       (strcmp(atom_a, "base") == 0 && strcmp(atom_b, "phosphate") == 0)) {
                eps = 1.0; sig = 0.6805310069115221; /* p-b */
            }
            if (eps > 0.0 && sig > 0.0) {
                double rc = sig * two16;
                ff->lj_eps[a][b] = ff->lj_eps[b][a] = eps;
                ff->lj_sig2[a][b] = ff->lj_sig2[b][a] = sig * sig;
                ff->lj_rcut2[a][b] = ff->lj_rcut2[b][a] = rc * rc;
                if (rc > ff->max_rcut) ff->max_rcut = rc;
            }
        }
    }
}


static void load_dihedral_tsv(const System *sys, FFParams *ff, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) { perror("fopen dih-tsv"); exit(2); }
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char nm[64];
        double k, p0, delta;
        if (sscanf(line, "%63s %lf %lf %lf", nm, &k, &p0, &delta) == 4) {
            for (uint32_t i = 0; i < sys->n_dtypes; i++) {
                if (strcmp(sys->dtypes[i], nm) == 0) {
                    ff->dih_k[i] = k;
                    ff->dih_p0[i] = p0;
                    ff->dih_delta[i] = delta;
                    break;
                }
            }
        }
    }
    fclose(fp);
}

/* ---------------- Bond Exclusions (CSR) + 3D Cell/Verlet List ---------------- */

typedef struct {
    uint32_t *off;
    uint32_t *nbr;
} ExclList;

static void build_exclusions(const System *sys, ExclList *ex) {
    uint32_t N = sys->N;
    uint32_t *deg = (uint32_t *)calloc(N, sizeof(uint32_t));
    for (uint32_t k = 0; k < sys->n_bonds; k++) {
        int32_t i = sys->bgroup[2 * k], j = sys->bgroup[2 * k + 1];
        deg[i]++; deg[j]++;
    }
    ex->off = (uint32_t *)malloc((N + 1) * sizeof(uint32_t));
    ex->off[0] = 0;
    for (uint32_t i = 0; i < N; i++) ex->off[i + 1] = ex->off[i] + deg[i];
    ex->nbr = (uint32_t *)malloc(ex->off[N] * sizeof(uint32_t));
    memset(deg, 0, N * sizeof(uint32_t));
    for (uint32_t k = 0; k < sys->n_bonds; k++) {
        uint32_t i = (uint32_t)sys->bgroup[2 * k];
        uint32_t j = (uint32_t)sys->bgroup[2 * k + 1];
        ex->nbr[ex->off[i] + deg[i]++] = j;
        ex->nbr[ex->off[j] + deg[j]++] = i;
    }
    free(deg);
}

static inline int is_excluded(const ExclList *ex, uint32_t i, uint32_t j) {
    uint32_t s = ex->off[i], e = ex->off[i + 1];
    for (uint32_t k = s; k < e; k++) {
        if (ex->nbr[k] == j) return 1;
    }
    return 0;
}

typedef struct {
    uint32_t *pair_i;
    uint32_t *pair_j;
    size_t n_pairs;
    size_t cap;
    double *ref_pos;
    double skin;
    int builds;
} VerletList;

static void rebuild_verlet(const System *sys, const FFParams *ff, const ExclList *ex, VerletList *vl) {
    uint32_t N = sys->N;
    double rlist = ff->max_rcut + vl->skin;
    double rlist2 = rlist * rlist;
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (uint32_t i = 0; i < N; i++) {
        double x = sys->pos[3 * i], y = sys->pos[3 * i + 1], z = sys->pos[3 * i + 2];
        if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
        if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
        if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
    }
    double cell_w = rlist;
    int nx = (int)floor((hi[0] - lo[0]) / cell_w) + 1;
    int ny = (int)floor((hi[1] - lo[1]) / cell_w) + 1;
    int nz = (int)floor((hi[2] - lo[2]) / cell_w) + 1;
    if (nx < 1) nx = 1; if (ny < 1) ny = 1; if (nz < 1) nz = 1;
    size_t ncells = (size_t)nx * (size_t)ny * (size_t)nz;

    int32_t *head = (int32_t *)malloc(ncells * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc(N * sizeof(int32_t));
    memset(head, -1, ncells * sizeof(int32_t));

    double inv_w = 1.0 / cell_w;
    for (uint32_t i = 0; i < N; i++) {
        int ix = (int)((sys->pos[3 * i]     - lo[0]) * inv_w);
        int iy = (int)((sys->pos[3 * i + 1] - lo[1]) * inv_w);
        int iz = (int)((sys->pos[3 * i + 2] - lo[2]) * inv_w);
        if (ix >= nx) ix = nx - 1;
        if (iy >= ny) iy = ny - 1;
        if (iz >= nz) iz = nz - 1;
        size_t cid = ((size_t)ix * ny + iy) * nz + iz;
        next[i] = head[cid];
        head[cid] = (int32_t)i;
    }

    vl->n_pairs = 0;
    for (int ix = 0; ix < nx; ix++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int iz = 0; iz < nz; iz++) {
                size_t c1 = ((size_t)ix * ny + iy) * nz + iz;
                for (int32_t ii = head[c1]; ii >= 0; ii = next[ii]) {
                    uint32_t i = (uint32_t)ii;
                    uint32_t ti = sys->ptypeid[i];
                    double xi = sys->pos[3 * i], yi = sys->pos[3 * i + 1], zi = sys->pos[3 * i + 2];
                    for (int dx = -1; dx <= 1; dx++) {
                        int jx = ix + dx; if (jx < 0 || jx >= nx) continue;
                        for (int dy = -1; dy <= 1; dy++) {
                            int jy = iy + dy; if (jy < 0 || jy >= ny) continue;
                            for (int dz = -1; dz <= 1; dz++) {
                                int jz = iz + dz; if (jz < 0 || jz >= nz) continue;
                                size_t c2 = ((size_t)jx * ny + jy) * nz + jz;
                                if (c2 < c1) continue;
                                int32_t jj = (c2 == c1) ? next[ii] : head[c2];
                                for (; jj >= 0; jj = next[jj]) {
                                    uint32_t j = (uint32_t)jj;
                                    uint32_t tj = sys->ptypeid[j];
                                    if (ff->lj_eps[ti][tj] <= 0.0) continue;
                                    double rx = xi - sys->pos[3 * j];
                                    double ry = yi - sys->pos[3 * j + 1];
                                    double rz = zi - sys->pos[3 * j + 2];
                                    double r2 = rx * rx + ry * ry + rz * rz;
                                    if (r2 >= rlist2) continue;
                                    if (is_excluded(ex, i, j)) continue;
                                    if (vl->n_pairs >= vl->cap) {
                                        vl->cap = vl->cap ? vl->cap * 2 : 262144;
                                        vl->pair_i = (uint32_t *)realloc(vl->pair_i, vl->cap * sizeof(uint32_t));
                                        vl->pair_j = (uint32_t *)realloc(vl->pair_j, vl->cap * sizeof(uint32_t));
                                    }
                                    vl->pair_i[vl->n_pairs] = i;
                                    vl->pair_j[vl->n_pairs] = j;
                                    vl->n_pairs++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    memcpy(vl->ref_pos, sys->pos, 3 * (size_t)N * sizeof(double));
    vl->builds++;
    free(head);
    free(next);
}

static int needs_verlet_rebuild(const System *sys, const VerletList *vl) {
    double thresh2 = (0.5 * vl->skin) * (0.5 * vl->skin);
    const double *p = sys->pos, *r = vl->ref_pos;
    uint32_t N = sys->N;
    for (uint32_t i = 0; i < N; i++) {
        double dx = p[3 * i] - r[3 * i];
        double dy = p[3 * i + 1] - r[3 * i + 1];
        double dz = p[3 * i + 2] - r[3 * i + 2];
        if (dx * dx + dy * dy + dz * dz > thresh2) return 1;
    }
    return 0;
}

/* ---------------- Multithreaded Force Evaluation ---------------- */

typedef struct {
    int tid;
    int nthreads;
    const System *sys;
    const FFParams *ff;
    const VerletList *vl;
    double *f_local; /* 3*N */
    double e_bond, e_angle, e_dih, e_lj;
} WorkerCtx;

static void eval_worker_forces(WorkerCtx *w) {
    const System *sys = w->sys;
    const FFParams *ff = w->ff;
    const VerletList *vl = w->vl;
    const double *pos = sys->pos;
    double *F = w->f_local;
    memset(F, 0, 3 * (size_t)sys->N * sizeof(double));

    int tid = w->tid, nt = w->nthreads;
    double eb = 0.0, ea = 0.0, ed = 0.0, elj = 0.0;

    /* 1. Harmonic bonds */
    uint32_t b0 = (uint32_t)(((uint64_t)sys->n_bonds * tid) / nt);
    uint32_t b1 = (uint32_t)(((uint64_t)sys->n_bonds * (tid + 1)) / nt);
    for (uint32_t idx = b0; idx < b1; idx++) {
        uint32_t t = sys->btypeid[idx];
        double k = ff->bond_k[t];
        if (k == 0.0) continue;
        double r0 = ff->bond_r0[t];
        uint32_t i = (uint32_t)sys->bgroup[2 * idx];
        uint32_t j = (uint32_t)sys->bgroup[2 * idx + 1];
        double dx = pos[3 * i] - pos[3 * j];
        double dy = pos[3 * i + 1] - pos[3 * j + 1];
        double dz = pos[3 * i + 2] - pos[3 * j + 2];
        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r < 1e-12) continue;
        double dr = r - r0;
        eb += 0.5 * k * dr * dr;
        double fmag = -k * dr / r;
        double fx = fmag * dx, fy = fmag * dy, fz = fmag * dz;
        F[3 * i] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz;
        F[3 * j] -= fx; F[3 * j + 1] -= fy; F[3 * j + 2] -= fz;
    }

    /* 2. Harmonic angles (HOOMD convention: i - j - k, vertex j) */
    uint32_t a0 = (uint32_t)(((uint64_t)sys->n_angles * tid) / nt);
    uint32_t a1 = (uint32_t)(((uint64_t)sys->n_angles * (tid + 1)) / nt);
    for (uint32_t idx = a0; idx < a1; idx++) {
        uint32_t t = sys->atypeid[idx];
        double k = ff->angle_k[t];
        if (k == 0.0) continue;
        double t0 = ff->angle_t0[t];
        uint32_t ia = (uint32_t)sys->agroup[3 * idx];
        uint32_t ib = (uint32_t)sys->agroup[3 * idx + 1];
        uint32_t ic = (uint32_t)sys->agroup[3 * idx + 2];

        double dabx = pos[3 * ia]     - pos[3 * ib];
        double daby = pos[3 * ia + 1] - pos[3 * ib + 1];
        double dabz = pos[3 * ia + 2] - pos[3 * ib + 2];
        double dcbx = pos[3 * ic]     - pos[3 * ib];
        double dcby = pos[3 * ic + 1] - pos[3 * ib + 1];
        double dcbz = pos[3 * ic + 2] - pos[3 * ib + 2];

        double rsqab = dabx * dabx + daby * daby + dabz * dabz;
        double rsqcb = dcbx * dcbx + dcby * dcby + dcbz * dcbz;
        double rab = sqrt(rsqab), rcb = sqrt(rsqcb);
        if (rab < 1e-12 || rcb < 1e-12) continue;

        double c = (dabx * dcbx + daby * dcby + dabz * dcbz) / (rab * rcb);
        if (c > 1.0) c = 1.0;
        if (c < -1.0) c = -1.0;
        double s = sqrt(1.0 - c * c);
        if (s < 1e-3) s = 1e-3;
        s = 1.0 / s;

        double dth = acos(c) - t0;
        ea += 0.5 * k * dth * dth;
        double a_coef = -k * dth * s;
        double a11 = a_coef * c / rsqab;
        double a12 = -a_coef / (rab * rcb);
        double a22 = a_coef * c / rsqcb;

        double f1x = a11 * dabx + a12 * dcbx;
        double f1y = a11 * daby + a12 * dcby;
        double f1z = a11 * dabz + a12 * dcbz;
        double f3x = a22 * dcbx + a12 * dabx;
        double f3y = a22 * dcby + a12 * daby;
        double f3z = a22 * dcbz + a12 * dabz;

        F[3 * ia] += f1x; F[3 * ia + 1] += f1y; F[3 * ia + 2] += f1z;
        F[3 * ib] -= (f1x + f3x); F[3 * ib + 1] -= (f1y + f3y); F[3 * ib + 2] -= (f1z + f3z);
        F[3 * ic] += f3x; F[3 * ic + 1] += f3y; F[3 * ic + 2] += f3z;
    }

    /* 3. Harmonic-rad dihedrals (exact HOOMD-blue Table dihedral convention) */
    uint32_t d0 = (uint32_t)(((uint64_t)sys->n_dihedrals * tid) / nt);
    uint32_t d1 = (uint32_t)(((uint64_t)sys->n_dihedrals * (tid + 1)) / nt);
    for (uint32_t idx = d0; idx < d1; idx++) {
        uint32_t t = sys->dtypeid[idx];
        double k = ff->dih_k[t];
        if (k == 0.0) continue;
        double p0 = ff->dih_p0[t];
        uint32_t i1 = (uint32_t)sys->dgroup[4 * idx];
        uint32_t i2 = (uint32_t)sys->dgroup[4 * idx + 1];
        uint32_t i3 = (uint32_t)sys->dgroup[4 * idx + 2];
        uint32_t i4 = (uint32_t)sys->dgroup[4 * idx + 3];

        /* Exact Blondel-Karplus (1996) + HOOMD-blue Table dihedral convention (verified <1e-8 vs FD):
           F = r1 - r2, G = r2 - r3, H = r4 - r3; A = F x G, B = H x G */
        double Fx = pos[3 * i1]     - pos[3 * i2];
        double Fy = pos[3 * i1 + 1] - pos[3 * i2 + 1];
        double Fz = pos[3 * i1 + 2] - pos[3 * i2 + 2];
        double Gx = pos[3 * i2]     - pos[3 * i3];
        double Gy = pos[3 * i2 + 1] - pos[3 * i3 + 1];
        double Gz = pos[3 * i2 + 2] - pos[3 * i3 + 2];
        double Hx = pos[3 * i4]     - pos[3 * i3];
        double Hy = pos[3 * i4 + 1] - pos[3 * i3 + 1];
        double Hz = pos[3 * i4 + 2] - pos[3 * i3 + 2];

        double Ax = Fy * Gz - Fz * Gy;
        double Ay = Fz * Gx - Fx * Gz;
        double Az = Fx * Gy - Fy * Gx;
        double Bx = Hy * Gz - Hz * Gy;
        double By = Hz * Gx - Hx * Gz;
        double Bz = Hx * Gy - Hy * Gx;

        double rsq_a = Ax * Ax + Ay * Ay + Az * Az;
        double rsq_b = Bx * Bx + By * By + Bz * Bz;
        double rsq_g = Gx * Gx + Gy * Gy + Gz * Gz;
        if (rsq_a < 1e-18 || rsq_b < 1e-18 || rsq_g < 1e-18) continue;

        double rg = sqrt(rsq_g);
        double inv_rab = 1.0 / sqrt(rsq_a * rsq_b);
        double c_phi = (Ax * Bx + Ay * By + Az * Bz) * inv_rab;
        double s_phi = -(Fx * Bx + Fy * By + Fz * Bz) * rg * inv_rab;
        double phi = atan2(s_phi, c_phi);

        double delta = ff->dih_delta[t];
        double tau;
        if (delta > 0.0) {
            double x = fmod(phi - p0 + M_PI, 2.0 * M_PI);
            if (x < 0.0) x += 2.0 * M_PI;
            x -= M_PI;
            double inv_d = 1.0 / delta;
            ed += k * delta * delta * (1.0 - cos(x * inv_d));
            tau = -k * delta * sin(x * inv_d);
        } else {
            double dphi = phi - p0;
            ed += 0.5 * k * dphi * dphi;
            tau = -k * dphi;
        }

        double f1_sc = -tau * rg / rsq_a;
        double f4_sc =  tau * rg / rsq_b;
        double f1x = f1_sc * Ax, f1y = f1_sc * Ay, f1z = f1_sc * Az;
        double f4x = f4_sc * Bx, f4y = f4_sc * By, f4z = f4_sc * Bz;

        double fg = (Fx * Gx + Fy * Gy + Fz * Gz) / rsq_g;
        double hg = (Hx * Gx + Hy * Gy + Hz * Gz) / rsq_g;
        double c1 = -1.0 - fg;

        double f2x = c1 * f1x - hg * f4x;
        double f2y = c1 * f1y - hg * f4y;
        double f2z = c1 * f1z - hg * f4z;
        double f3x = -(f1x + f2x + f4x);
        double f3y = -(f1y + f2y + f4y);
        double f3z = -(f1z + f2z + f4z);

        F[3 * i1] += f1x; F[3 * i1 + 1] += f1y; F[3 * i1 + 2] += f1z;
        F[3 * i2] += f2x; F[3 * i2 + 1] += f2y; F[3 * i2 + 2] += f2z;
        F[3 * i3] += f3x; F[3 * i3 + 1] += f3y; F[3 * i3 + 2] += f3z;
        F[3 * i4] += f4x; F[3 * i4 + 1] += f4y; F[3 * i4 + 2] += f4z;
    }

    /* 4. Shifted WCA Lennard-Jones pairs */
    size_t p0 = (vl->n_pairs * (size_t)tid) / (size_t)nt;
    size_t p1 = (vl->n_pairs * (size_t)(tid + 1)) / (size_t)nt;
    for (size_t idx = p0; idx < p1; idx++) {
        uint32_t i = vl->pair_i[idx], j = vl->pair_j[idx];
        uint32_t ti = sys->ptypeid[i], tj = sys->ptypeid[j];
        double rcut2 = ff->lj_rcut2[ti][tj];
        double dx = pos[3 * i]     - pos[3 * j];
        double dy = pos[3 * i + 1] - pos[3 * j + 1];
        double dz = pos[3 * i + 2] - pos[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= rcut2 || r2 < 1e-12) continue;
        double eps = ff->lj_eps[ti][tj];
        double sr2 = ff->lj_sig2[ti][tj] / r2;
        double sr6 = sr2 * sr2 * sr2;
        elj += 4.0 * eps * sr6 * (sr6 - 1.0) + eps;
        double fmag = 24.0 * eps * sr6 * (2.0 * sr6 - 1.0) / r2;
        double fx = fmag * dx, fy = fmag * dy, fz = fmag * dz;
        F[3 * i] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz;
        F[3 * j] -= fx; F[3 * j + 1] -= fy; F[3 * j + 2] -= fz;
    }

    w->e_bond = eb;
    w->e_angle = ea;
    w->e_dih = ed;
    w->e_lj = elj;
}

/* Persistent worker pool using condition-variable barrier for minimal sync latency */
typedef struct {
    int nthreads;
    pthread_t *threads;
    WorkerCtx *ctxs;
    pthread_mutex_t mtx;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int epoch;
    int done_count;
    int stop;
} ThreadPool;

static void *pool_worker(void *arg) {
    WorkerCtx *w = (WorkerCtx *)arg;
    /* Recover pool via pointer stored right after? Keep a wrapper instead */
    (void)w;
    return NULL;
}

typedef struct {
    ThreadPool *pool;
    int tid;
} PoolArg;

static void *pool_worker_fn(void *arg) {
    PoolArg *pa = (PoolArg *)arg;
    ThreadPool *pool = pa->pool;
    int tid = pa->tid;
    int my_epoch = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mtx);
        while (pool->epoch == my_epoch && !pool->stop) {
            pthread_cond_wait(&pool->cv_start, &pool->mtx);
        }
        if (pool->stop) {
            pthread_mutex_unlock(&pool->mtx);
            break;
        }
        my_epoch = pool->epoch;
        pthread_mutex_unlock(&pool->mtx);

        eval_worker_forces(&pool->ctxs[tid]);

        pthread_mutex_lock(&pool->mtx);
        pool->done_count++;
        if (pool->done_count == pool->nthreads - 1) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mtx);
    }
    return NULL;
}

static void pool_init(ThreadPool *pool, int nthreads, const System *sys, const FFParams *ff, const VerletList *vl, PoolArg *args) {
    pool->nthreads = nthreads;
    pool->ctxs = (WorkerCtx *)calloc((size_t)nthreads, sizeof(WorkerCtx));
    pool->threads = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    pthread_mutex_init(&pool->mtx, NULL);
    pthread_cond_init(&pool->cv_start, NULL);
    pthread_cond_init(&pool->cv_done, NULL);
    pool->epoch = 0;
    pool->done_count = 0;
    pool->stop = 0;

    for (int t = 0; t < nthreads; t++) {
        pool->ctxs[t].tid = t;
        pool->ctxs[t].nthreads = nthreads;
        pool->ctxs[t].sys = sys;
        pool->ctxs[t].ff = ff;
        pool->ctxs[t].vl = vl;
        pool->ctxs[t].f_local = (double *)malloc(3 * (size_t)sys->N * sizeof(double));
        args[t].pool = pool;
        args[t].tid = t;
        if (t > 0) {
            pthread_create(&pool->threads[t], NULL, pool_worker_fn, &args[t]);
        }
    }
}

static void pool_eval_forces(ThreadPool *pool, double *F_tot, double *eb, double *ea, double *ed, double *elj) {
    int nt = pool->nthreads;
    if (nt > 1) {
        pthread_mutex_lock(&pool->mtx);
        pool->done_count = 0;
        pool->epoch++;
        pthread_cond_broadcast(&pool->cv_start);
        pthread_mutex_unlock(&pool->mtx);
    }

    eval_worker_forces(&pool->ctxs[0]);

    if (nt > 1) {
        pthread_mutex_lock(&pool->mtx);
        while (pool->done_count < nt - 1) {
            pthread_cond_wait(&pool->cv_done, &pool->mtx);
        }
        pthread_mutex_unlock(&pool->mtx);
    }

    size_t n3 = 3 * (size_t)pool->ctxs[0].sys->N;
    memcpy(F_tot, pool->ctxs[0].f_local, n3 * sizeof(double));
    *eb = pool->ctxs[0].e_bond;
    *ea = pool->ctxs[0].e_angle;
    *ed = pool->ctxs[0].e_dih;
    *elj = pool->ctxs[0].e_lj;
    for (int t = 1; t < nt; t++) {
        const double *fl = pool->ctxs[t].f_local;
        for (size_t i = 0; i < n3; i++) F_tot[i] += fl[i];
        *eb += pool->ctxs[t].e_bond;
        *ea += pool->ctxs[t].e_angle;
        *ed += pool->ctxs[t].e_dih;
        *elj += pool->ctxs[t].e_lj;
    }
}

static void pool_destroy(ThreadPool *pool) {
    pthread_mutex_lock(&pool->mtx);
    pool->stop = 1;
    pthread_cond_broadcast(&pool->cv_start);
    pthread_mutex_unlock(&pool->mtx);
    for (int t = 1; t < pool->nthreads; t++) pthread_join(pool->threads[t], NULL);
    for (int t = 0; t < pool->nthreads; t++) free(pool->ctxs[t].f_local);
    free(pool->ctxs);
    free(pool->threads);
}

/* ---------------- Main: Eval or HOOMD-Matched FIRE Minimization ---------------- */

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.gsd> <square|honeycomb> [steps=10000] [nthreads=8] [out.gsd] [--eval-only]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    int is_hc = (strcmp(argv[2], "honeycomb") == 0);
    int max_steps = (argc >= 4) ? atoi(argv[3]) : 10000;
    int nthreads  = (argc >= 5) ? atoi(argv[4]) : 8;
    const char *out_path = (argc >= 6 && argv[5][0] != '-') ? argv[5] : NULL;
    int eval_only = 0;
    const char *dih_tsv = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--eval-only") == 0) eval_only = 1;
        else if (strcmp(argv[i], "--dih-tsv") == 0 && i + 1 < argc) dih_tsv = argv[++i];
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

    double t_start = now_sec();
    System sys;
    if (load_gsd(in_path, &sys) != 0) return 1;
    FFParams ff;
    init_ff_params(&sys, &ff, is_hc);
    if (dih_tsv) load_dihedral_tsv(&sys, &ff, dih_tsv);
    ExclList ex;
    build_exclusions(&sys, &ex);

    VerletList vl;
    memset(&vl, 0, sizeof(vl));
    vl.skin = 0.35;
    vl.ref_pos = (double *)malloc(3 * (size_t)sys.N * sizeof(double));
    rebuild_verlet(&sys, &ff, &ex, &vl);
    double t_setup = now_sec() - t_start;

    ThreadPool pool;
    PoolArg pargs[32];
    pool_init(&pool, nthreads, &sys, &ff, &vl, pargs);
    double *F = (double *)malloc(3 * (size_t)sys.N * sizeof(double));

    double eb, ea, ed, elj;
    pool_eval_forces(&pool, F, &eb, &ea, &ed, &elj);
    double etot = eb + ea + ed + elj;

    if (eval_only) {
        printf("EVAL N=%u bonds=%u angles=%u dihedrals=%u nlist_pairs=%zu (setup=%.4fs)\n",
               sys.N, sys.n_bonds, sys.n_angles, sys.n_dihedrals, vl.n_pairs, t_setup);
        printf("  BOND=%.6e  ANGLE=%.6e  DIHEDRAL=%.6e  LJ=%.6e  TOTAL=%.6e\n",
               eb, ea, ed, elj, etot);
        pool_destroy(&pool);
        return 0;
    }

    /* HOOMD-blue FIRE parameters matching console_output.txt:
       ftol=0.01 etol=1e-7 dt_max=0.001 alpha_start=0.1 nmin=5 finc=1.1 fdec=0.5 falpha=0.99 min_steps=10
       Start at dt = 0.0001 (10x gentler initial step for any close LJ pair) with 0.05 nm displacement guard. */
    const double dt_max = 0.001;
    double dt = 0.0001;
    const double alpha_start = 0.1;
    double alpha = alpha_start;
    const int nmin = 5;
    const double finc = 1.1, fdec = 0.5, falpha = 0.99;
    const double ftol = 0.01, etol = 1e-7;
    const double max_disp = 0.05;
    int n_since_neg = 0;
    double prev_energy = etot;
    size_t n3 = 3 * (size_t)sys.N;
    memset(sys.vel, 0, n3 * sizeof(double));

    double t_fire0 = now_sec();
    int step = 0;
    int converged = 0;
    for (step = 1; step <= max_steps; step++) {
        /* 1. Velocity Verlet first half + position update (mass = 1.0, displacement-guarded) */
        double half_dt = 0.5 * dt;
        double *pos = sys.pos, *vel = sys.vel;
        uint32_t Np = sys.N;
        for (uint32_t i = 0; i < Np; i++) {
            double vx = vel[3 * i]     + half_dt * F[3 * i];
            double vy = vel[3 * i + 1] + half_dt * F[3 * i + 1];
            double vz = vel[3 * i + 2] + half_dt * F[3 * i + 2];
            double dx = dt * vx, dy = dt * vy, dz = dt * vz;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > max_disp * max_disp) {
                double sc = max_disp / sqrt(d2);
                dx *= sc; dy *= sc; dz *= sc;
                vx = dx / dt; vy = dy / dt; vz = dz / dt;
            }
            vel[3 * i] = vx; vel[3 * i + 1] = vy; vel[3 * i + 2] = vz;
            pos[3 * i] += dx; pos[3 * i + 1] += dy; pos[3 * i + 2] += dz;
        }

        /* 2. Neighborlist check (every 20 steps, matching HOOMD check_period=20) + force eval */
        if ((step % 20) == 0 && needs_verlet_rebuild(&sys, &vl)) {
            rebuild_verlet(&sys, &ff, &ex, &vl);
        }
        pool_eval_forces(&pool, F, &eb, &ea, &ed, &elj);
        etot = eb + ea + ed + elj;

        /* 3. Velocity Verlet second half + FIRE mixing */
        double P = 0.0, vnorm2 = 0.0, fnorm2 = 0.0;
        for (size_t i = 0; i < n3; i++) {
            double vi = vel[i] + half_dt * F[i];
            vel[i] = vi;
            double fi = F[i];
            P += fi * vi;
            vnorm2 += vi * vi;
            fnorm2 += fi * fi;
        }
        double fnorm = sqrt(fnorm2);
        double vnorm = sqrt(vnorm2);
        if (fnorm > 1e-30) {
            double c_v = 1.0 - alpha;
            double c_f = alpha * (vnorm / fnorm);
            for (size_t i = 0; i < n3; i++) {
                vel[i] = c_v * vel[i] + c_f * F[i];
            }
        }

        if (P > 0.0) {
            n_since_neg++;
            if (n_since_neg > nmin) {
                dt = (dt * finc < dt_max) ? (dt * finc) : dt_max;
                alpha *= falpha;
            }
        } else {
            dt *= fdec;
            alpha = alpha_start;
            n_since_neg = 0;
            memset(vel, 0, n3 * sizeof(double));
        }

        /* Exact HOOMD FIRE convergence check: |F|_rms = sqrt(sum F^2 / N), |dE|/N < etol */
        double f_rms = fnorm / sqrt((double)sys.N);
        double de = fabs(etot - prev_energy) / (double)sys.N;
        prev_energy = etot;
        if (step >= 10 && f_rms < ftol && de < etol) {
            converged = 1;
            break;
        }
    }
    double t_fire = now_sec() - t_fire0;
    if (out_path) write_gsd(out_path, &sys);
    double t_total = now_sec() - t_start;

    printf("DONE steps=%d converged=%d nthreads=%d nlist_builds=%d setup=%.3fs fire=%.3fs total=%.3fs (%.0f steps/s)\n",
           step > max_steps ? max_steps : step, converged, nthreads, vl.builds,
           t_setup, t_fire, t_total, (double)(step > max_steps ? max_steps : step) / t_fire);
    printf("  FINAL BOND=%.6e  ANGLE=%.6e  DIHEDRAL=%.6e  LJ=%.6e  TOTAL=%.6e\n",
           eb, ea, ed, elj, etot);

    pool_destroy(&pool);
    free(F);
    free(vl.pair_i); free(vl.pair_j); free(vl.ref_pos);
    free(ex.off); free(ex.nbr);
    return 0;
}
