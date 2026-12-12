/* cadnano_parse.c — Parse cadnano JSON into CadnanoDesign */

#include "origami.h"
#include "cJSON.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* ── Helpers ─────────────────────────────────────────────────── */

/* Read entire file into a malloc'd NUL-terminated buffer. */
static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cadnano_parse: cannot open '%s'\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)len + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)len, f);
    buf[rd] = '\0';
    fclose(f);
    return buf;
}

/* Parse a cJSON array of ints into a pre-allocated int array.
   Returns 0 on success, -1 on error. */
static int parse_int_array(const cJSON *arr, int *out, int expected) {
    if (!cJSON_IsArray(arr)) return -1;
    int n = cJSON_GetArraySize(arr);
    if (n != expected) return -1;
    int i = 0;
    const cJSON *item = NULL;
    cJSON_ArrayForEach(item, arr) {
        out[i++] = item->valueint;
    }
    return 0;
}

/* Parse a cJSON array of 4-tuples into int[N][4].
   Returns 0 on success, -1 on error. */
static int parse_strand_array(const cJSON *arr, int (*out)[4], int expected) {
    if (!cJSON_IsArray(arr)) return -1;
    int n = cJSON_GetArraySize(arr);
    if (n != expected) return -1;
    int i = 0;
    const cJSON *tuple = NULL;
    cJSON_ArrayForEach(tuple, arr) {
        if (!cJSON_IsArray(tuple) || cJSON_GetArraySize(tuple) != 4) return -1;
        const cJSON *elem = NULL;
        int j = 0;
        cJSON_ArrayForEach(elem, tuple) {
            out[i][j++] = elem->valueint;
        }
        i++;
    }
    return 0;
}

/* ── Public API ──────────────────────────────────────────────── */

CadnanoDesign *origami_parse_json(const char *filename) {
    char *text = read_file(filename);
    if (!text) return NULL;

    cJSON *root = cJSON_Parse(text);
    free(text);
    if (!root) {
        fprintf(stderr, "cadnano_parse: JSON parse error\n");
        return NULL;
    }

    /* Get vstrands array */
    cJSON *vstrands_arr = cJSON_GetObjectItemCaseSensitive(root, "vstrands");
    if (!cJSON_IsArray(vstrands_arr)) {
        fprintf(stderr, "cadnano_parse: missing 'vstrands' array\n");
        cJSON_Delete(root);
        return NULL;
    }

    int num_vstrands = cJSON_GetArraySize(vstrands_arr);
    if (num_vstrands <= 0) {
        fprintf(stderr, "cadnano_parse: empty vstrands\n");
        cJSON_Delete(root);
        return NULL;
    }

    /* Determine num_bases from first vstrand's scaf array */
    cJSON *first_vs = cJSON_GetArrayItem(vstrands_arr, 0);
    cJSON *first_scaf = cJSON_GetObjectItemCaseSensitive(first_vs, "scaf");
    if (!cJSON_IsArray(first_scaf)) {
        fprintf(stderr, "cadnano_parse: first vstrand missing 'scaf'\n");
        cJSON_Delete(root);
        return NULL;
    }
    int num_bases = cJSON_GetArraySize(first_scaf);

    /* Detect lattice type */
    int lattice_type;
    if (num_bases % 32 == 0) {
        lattice_type = ORIGAMI_LATTICE_SQUARE;
    } else if (num_bases % 21 == 0) {
        lattice_type = ORIGAMI_LATTICE_HONEYCOMB;
    } else {
        fprintf(stderr, "cadnano_parse: cannot detect lattice (num_bases=%d)\n",
                num_bases);
        lattice_type = ORIGAMI_LATTICE_SQUARE; /* fallback */
    }

    /* Allocate design */
    CadnanoDesign *design = (CadnanoDesign *)calloc(1, sizeof(CadnanoDesign));
    if (!design) { cJSON_Delete(root); return NULL; }

    design->num_vstrands = num_vstrands;
    design->num_bases = num_bases;
    design->lattice_type = lattice_type;
    design->vstrands = (VStrand *)calloc((size_t)num_vstrands, sizeof(VStrand));
    if (!design->vstrands) {
        free(design);
        cJSON_Delete(root);
        return NULL;
    }

    /* Parse each vstrand */
    int vi = 0;
    const cJSON *vs_json = NULL;
    cJSON_ArrayForEach(vs_json, vstrands_arr) {
        VStrand *vs = &design->vstrands[vi];
        vs->num_bases = num_bases;

        /* num, row, col */
        cJSON *j_num = cJSON_GetObjectItemCaseSensitive(vs_json, "num");
        cJSON *j_row = cJSON_GetObjectItemCaseSensitive(vs_json, "row");
        cJSON *j_col = cJSON_GetObjectItemCaseSensitive(vs_json, "col");
        vs->num = j_num ? j_num->valueint : 0;
        vs->row = j_row ? j_row->valueint : 0;
        vs->col = j_col ? j_col->valueint : 0;

        /* Allocate arrays */
        vs->scaf = (int (*)[4])malloc(sizeof(int[4]) * (size_t)num_bases);
        vs->stap = (int (*)[4])malloc(sizeof(int[4]) * (size_t)num_bases);
        vs->skip = (int *)calloc((size_t)num_bases, sizeof(int));
        vs->loop = (int *)calloc((size_t)num_bases, sizeof(int));

        if (!vs->scaf || !vs->stap || !vs->skip || !vs->loop) {
            fprintf(stderr, "cadnano_parse: allocation failed for vstrand %d\n", vi);
            origami_free_design(design);
            cJSON_Delete(root);
            return NULL;
        }

        /* Parse scaf */
        cJSON *j_scaf = cJSON_GetObjectItemCaseSensitive(vs_json, "scaf");
        if (parse_strand_array(j_scaf, vs->scaf, num_bases) != 0) {
            fprintf(stderr, "cadnano_parse: error parsing scaf for vstrand %d\n", vi);
            origami_free_design(design);
            cJSON_Delete(root);
            return NULL;
        }

        /* Parse stap */
        cJSON *j_stap = cJSON_GetObjectItemCaseSensitive(vs_json, "stap");
        if (parse_strand_array(j_stap, vs->stap, num_bases) != 0) {
            fprintf(stderr, "cadnano_parse: error parsing stap for vstrand %d\n", vi);
            origami_free_design(design);
            cJSON_Delete(root);
            return NULL;
        }

        /* Parse skip */
        cJSON *j_skip = cJSON_GetObjectItemCaseSensitive(vs_json, "skip");
        if (j_skip && cJSON_IsArray(j_skip)) {
            parse_int_array(j_skip, vs->skip, num_bases);
        }

        /* Parse loop */
        cJSON *j_loop = cJSON_GetObjectItemCaseSensitive(vs_json, "loop");
        if (j_loop && cJSON_IsArray(j_loop)) {
            parse_int_array(j_loop, vs->loop, num_bases);
        }

        vi++;
    }

    cJSON_Delete(root);
    return design;
}

void origami_free_design(CadnanoDesign *design) {
    if (!design) return;
    if (design->vstrands) {
        for (int i = 0; i < design->num_vstrands; i++) {
            free(design->vstrands[i].scaf);
            free(design->vstrands[i].stap);
            free(design->vstrands[i].skip);
            free(design->vstrands[i].loop);
        }
        free(design->vstrands);
    }
    free(design);
}
