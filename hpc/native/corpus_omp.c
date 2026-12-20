/* OpenMP analysis of a crawled corpus (shared-memory model, Labs 1-5 and 10).
 *
 *   gcc -O2 -fopenmp corpus_omp.c -o corpus_omp
 *   ./corpus_omp <command> corpus.bin <threads> [reps] [candidates]
 *
 * Every command runs a serial reference first, then the parallel variants, and
 * prints one JSON object per measurement with "ok" = parallel equals serial.
 * Times are omp_get_wtime() means; loading the file is never timed.
 *
 *   team      parallel region, thread ids, manual block partition of pages
 *   stats     page statistics: critical vs reduction vs sections
 *   schedule  static / dynamic / guided x chunk 1,4,8,16 on uneven pages
 *   sync      one shared counter: race (INTENTIONALLY INCORRECT), critical,
 *             atomic, lock, reduction
 *   index     sort-based inverted index: barrier phases + task merge sort
 *   pipeline  tokenize -> sort -> fold per batch using task depend
 *   diff      edit distance of near-duplicate pages: anti-diagonals, nested
 *   budget    which pages to re-crawl: backtracking with pruning
 *   selftest  small known answers
 */
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t n, npairs;
    int64_t *off;   /* n+1 byte offsets into text */
    double *rank;   /* PageRank score */
    int64_t *cost;  /* page size in bytes */
    int64_t *host;  /* host id */
    int64_t *pairs; /* near-duplicate page pairs */
    char *text;
} Corpus;

static void die(const char *m) { fprintf(stderr, "error: %s\n", m); exit(2); }
static void *xmalloc(size_t k) { void *p = malloc(k ? k : 1); if (!p) die("out of memory"); return p; }
static void rd(void *p, size_t size, size_t k, FILE *f) { if (fread(p, size, k, f) != k) die("truncated corpus file"); }

static Corpus load(const char *path) {
    Corpus c; int64_t head[3];
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open corpus file");
    rd(head, 8, 3, f);
    if (head[0] != 0x4350524F5553LL) die("not a corpus file");
    c.n = head[1]; c.npairs = head[2];
    c.off = xmalloc(8 * (c.n + 1)); c.rank = xmalloc(8 * c.n); c.cost = xmalloc(8 * c.n);
    c.host = xmalloc(8 * c.n); c.pairs = xmalloc(16 * c.npairs);
    rd(c.off, 8, c.n + 1, f); rd(c.rank, 8, c.n, f); rd(c.cost, 8, c.n, f);
    rd(c.host, 8, c.n, f); rd(c.pairs, 8, 2 * c.npairs, f);
    c.text = xmalloc(c.off[c.n]); rd(c.text, 1, c.off[c.n], f);
    fclose(f);
    return c;
}

/* ---- tokenizer: [a-z0-9]+ over lower-cased text, FNV-1a word hash -------- */
static int is_word(unsigned char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'); }

static int next_word(const char *t, int64_t *pos, int64_t end, uint64_t *hash) {
    int64_t i = *pos;
    while (i < end && !is_word((unsigned char)t[i])) i++;
    if (i >= end) { *pos = i; return 0; }
    uint64_t h = 1469598103934665603ULL;
    while (i < end && is_word((unsigned char)t[i])) { h = (h ^ (unsigned char)t[i]) * 1099511628211ULL; i++; }
    *pos = i; *hash = h;
    return 1;
}
static int64_t page_words(const Corpus *c, int64_t d, uint64_t *out) {
    int64_t pos = c->off[d], k = 0; uint64_t h;
    while (next_word(c->text, &pos, c->off[d + 1], &h)) { if (out) out[k] = h; k++; }
    return k;
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y);
}
/* Distinct words of one page; cost grows with page length (uneven work). */
static int64_t page_vocab(const Corpus *c, int64_t d) {
    uint64_t *w = xmalloc(8 * (size_t)(c->off[d + 1] - c->off[d] + 1));
    int64_t k = page_words(c, d, w), u = 0;
    qsort(w, k, 8, cmp_u64);
    for (int64_t i = 0; i < k; i++) u += (i == 0 || w[i] != w[i - 1]);
    free(w);
    return u;
}
static void emit(const char *cmd, const char *variant, int threads, double serial, double t, int ok, const char *extra) {
    printf("{\"cmd\":\"%s\",\"variant\":\"%s\",\"threads\":%d,\"serial_s\":%.6f,\"time_s\":%.6f,\"ok\":%s%s%s}\n",
           cmd, variant, threads, serial, t, ok ? "true" : "false", extra[0] ? "," : "", extra);
    fflush(stdout);
}

/* ---- team: parallel region, thread id, shared/private, manual partition --- */
static void cmd_team(const Corpus *c, int p) {
    int *seen = calloc(c->n, sizeof(int)); /* shared; writes are disjoint */
    int id = -1;                           /* private: one copy per thread */
    if (!seen) die("out of memory");
    #pragma omp parallel num_threads(p) private(id) shared(seen, c)
    {
        id = omp_get_thread_num();
        int total = omp_get_num_threads();
        int64_t lo = id * c->n / total, hi = (id + 1) * c->n / total;
        for (int64_t d = lo; d < hi; d++) seen[d]++;
        #pragma omp critical
        printf("{\"cmd\":\"team\",\"thread\":%d,\"of\":%d,\"lo\":%lld,\"hi\":%lld}\n", id, total, (long long)lo, (long long)hi);
    }
    int ok = 1;
    for (int64_t d = 0; d < c->n; d++) ok &= seen[d] == 1;
    emit("team", "block-partition", p, 0, 0, ok, "");
    free(seen);
}

/* ---- stats ---------------------------------------------------------------- */
typedef struct { int64_t sum, sumsq, min, max, hits, first, last; } Stats;
static const Stats ZERO = {0, 0, INT64_MAX, INT64_MIN, 0, INT64_MAX, -1};

static void add_page(const Corpus *c, int64_t d, uint64_t term, Stats *s) {
    int64_t pos = c->off[d], k = 0, hit = 0; uint64_t h;
    while (next_word(c->text, &pos, c->off[d + 1], &h)) { k++; hit += h == term; }
    s->sum += k; s->sumsq += k * k;
    if (k < s->min) s->min = k;
    if (k > s->max) s->max = k;
    if (hit) { s->hits += hit; if (d < s->first) s->first = d; if (d > s->last) s->last = d; }
}
static int same(Stats a, Stats b) { return memcmp(&a, &b, sizeof a) == 0; }

/* Four independent reports with different costs, one per OpenMP section. */
static void reports(const Corpus *c, uint64_t term, int p, int par, int64_t out[4], int who[4]) {
    #pragma omp parallel num_threads(p) if (par)
    {
        #pragma omp sections nowait /* the parallel region's own barrier follows */
        {
            #pragma omp section
            { int64_t v = 0; for (int64_t d = 0; d < c->n; d++) v += page_words(c, d, NULL); out[0] = v; who[0] = omp_get_thread_num(); }
            #pragma omp section
            { int64_t v = 0; for (int64_t d = 0; d < c->n; d++) { int64_t k = page_words(c, d, NULL); if (k > v) v = k; } out[1] = v; who[1] = omp_get_thread_num(); }
            #pragma omp section
            { Stats v = ZERO; for (int64_t d = 0; d < c->n; d++) add_page(c, d, term, &v); out[2] = v.hits; who[2] = omp_get_thread_num(); }
            #pragma omp section
            { int64_t v = 0; for (int64_t d = 0; d < c->n; d++) v += page_vocab(c, d); out[3] = v; who[3] = omp_get_thread_num(); }
        }
    }
}

static void cmd_stats(const Corpus *c, int p, int reps) {
    uint64_t term = 0; int64_t pos = 0;
    next_word(c->text, &pos, c->off[c->n], &term); /* search for the corpus' first word */
    Stats ref = ZERO;
    char extra[300];
    double ts = 0, tc = 0, tr = 0, tss = 0, tsp = 0;
    int okc = 1, okr = 1, oks = 1, who[4] = {0};
    int64_t a[4] = {0}, b[4] = {0};
    for (int r = 0; r < reps; r++) {
        double t = omp_get_wtime();
        ref = ZERO;
        for (int64_t d = 0; d < c->n; d++) add_page(c, d, term, &ref);
        ts += omp_get_wtime() - t;

        /* (a) manual partition + thread-private partials + one critical merge */
        Stats g = ZERO;
        t = omp_get_wtime();
        #pragma omp parallel num_threads(p)
        {
            int id = omp_get_thread_num(), total = omp_get_num_threads();
            Stats local = ZERO;
            for (int64_t d = id * c->n / total; d < (id + 1) * c->n / total; d++) add_page(c, d, term, &local);
            #pragma omp critical
            {
                g.sum += local.sum; g.sumsq += local.sumsq; g.hits += local.hits;
                if (local.min < g.min) g.min = local.min;
                if (local.max > g.max) g.max = local.max;
                if (local.first < g.first) g.first = local.first;
                if (local.last > g.last) g.last = local.last;
            }
        }
        tc += omp_get_wtime() - t; okc &= same(g, ref);

        /* (b) parallel for with reduction clauses */
        int64_t sum = 0, sumsq = 0, mn = INT64_MAX, mx = INT64_MIN, hit = 0, first = INT64_MAX, last = -1;
        t = omp_get_wtime();
        #pragma omp parallel for num_threads(p) schedule(dynamic, 16) \
            reduction(+ : sum, sumsq, hit) reduction(min : mn, first) reduction(max : mx, last)
        for (int64_t d = 0; d < c->n; d++) {
            Stats one = ZERO; add_page(c, d, term, &one);
            sum += one.sum; sumsq += one.sumsq; hit += one.hits;
            if (one.min < mn) mn = one.min;
            if (one.max > mx) mx = one.max;
            if (one.first < first) first = one.first;
            if (one.last > last) last = one.last;
        }
        tr += omp_get_wtime() - t;
        Stats q = {sum, sumsq, mn, mx, hit, first, last};
        okr &= same(q, ref);

        /* (c) sections */
        t = omp_get_wtime(); reports(c, term, 1, 0, a, who); tss += omp_get_wtime() - t;
        t = omp_get_wtime(); reports(c, term, p, 1, b, who); tsp += omp_get_wtime() - t;
        oks &= memcmp(a, b, sizeof a) == 0 && a[0] == ref.sum && a[1] == ref.max && a[2] == ref.hits;
    }
    snprintf(extra, sizeof extra, "\"words\":%lld,\"sumsq\":%lld,\"min\":%lld,\"max\":%lld,\"hits\":%lld,\"first\":%lld,\"last\":%lld",
             (long long)ref.sum, (long long)ref.sumsq, (long long)ref.min, (long long)ref.max, (long long)ref.hits, (long long)ref.first, (long long)ref.last);
    emit("stats", "critical-merge", p, ts / reps, tc / reps, okc, extra);
    emit("stats", "reduction", p, ts / reps, tr / reps, okr, extra);
    snprintf(extra, sizeof extra, "\"vocab_sum\":%lld,\"section_threads\":[%d,%d,%d,%d]", (long long)b[3], who[0], who[1], who[2], who[3]);
    emit("stats", "sections", p, tss / reps, tsp / reps, oks, extra);
}

/* ---- schedule --------------------------------------------------------------- */
static void cmd_schedule(const Corpus *c, int p, int reps) {
    int64_t ref = 0; double ts = 0;
    for (int r = 0; r < reps; r++) {
        double t = omp_get_wtime(); ref = 0;
        for (int64_t d = 0; d < c->n; d++) ref += page_vocab(c, d);
        ts += omp_get_wtime() - t;
    }
    struct { const char *name; omp_sched_t kind; int chunk; } cfg[] = {
        {"static", omp_sched_static, 0}, {"static,1", omp_sched_static, 1}, {"static,4", omp_sched_static, 4},
        {"static,8", omp_sched_static, 8}, {"static,16", omp_sched_static, 16}, {"dynamic,1", omp_sched_dynamic, 1},
        {"dynamic,4", omp_sched_dynamic, 4}, {"dynamic,8", omp_sched_dynamic, 8}, {"dynamic,16", omp_sched_dynamic, 16},
        {"guided,4", omp_sched_guided, 4}};
    double *busy = xmalloc(sizeof(double) * p);
    for (size_t k = 0; k < sizeof cfg / sizeof cfg[0]; k++) {
        double tp = 0, imb = 0; int ok = 1;
        omp_set_schedule(cfg[k].kind, cfg[k].chunk);
        for (int r = 0; r < reps; r++) {
            int64_t total = 0;
            for (int i = 0; i < p; i++) busy[i] = 0;
            double t = omp_get_wtime();
            #pragma omp parallel num_threads(p) reduction(+ : total)
            {
                double b = omp_get_wtime();
                #pragma omp for schedule(runtime) nowait /* nowait: busy time excludes waiting */
                for (int64_t d = 0; d < c->n; d++) total += page_vocab(c, d);
                busy[omp_get_thread_num()] = omp_get_wtime() - b;
            }
            tp += omp_get_wtime() - t;
            double mx = 0, sum = 0;
            for (int i = 0; i < p; i++) { sum += busy[i]; if (busy[i] > mx) mx = busy[i]; }
            imb += mx / (sum / p) - 1; ok &= total == ref;
        }
        char extra[64]; snprintf(extra, sizeof extra, "\"imbalance\":%.4f", imb / reps);
        emit("schedule", cfg[k].name, p, ts / reps, tp / reps, ok, extra);
    }
    free(busy);
}

/* ---- sync: every fourth word bumps one shared counter ------------------------ */
static void cmd_sync(const Corpus *c, int p, int reps) {
    const char *names[] = {"race-INCORRECT", "critical", "atomic", "lock", "reduction"};
    int64_t expected = 0; double ts = 0;
    for (int r = 0; r < reps; r++) {
        double t = omp_get_wtime(); uint64_t h; expected = 0;
        for (int64_t d = 0; d < c->n; d++)
            for (int64_t pos = c->off[d]; next_word(c->text, &pos, c->off[d + 1], &h);) expected += h % 4 == 0;
        ts += omp_get_wtime() - t;
    }
    for (int mode = 0; mode < 5; mode++) {
        double tp = 0; int ok = 1; int64_t worst = expected;
        for (int r = 0; r < reps; r++) {
            volatile int64_t counter = 0; int64_t red = 0;
            omp_lock_t lock; omp_init_lock(&lock);
            double t = omp_get_wtime();
            #pragma omp parallel for num_threads(p) schedule(dynamic, 16) reduction(+ : red)
            for (int64_t d = 0; d < c->n; d++) {
                uint64_t h;
                for (int64_t pos = c->off[d]; next_word(c->text, &pos, c->off[d + 1], &h);) {
                    if (h % 4) continue;
                    switch (mode) {
                    case 0: counter = counter + 1; break; /* INTENTIONALLY INCORRECT: data race */
                    case 1:
                        #pragma omp critical(counter_update)
                        counter = counter + 1;
                        break;
                    case 2:
                        #pragma omp atomic
                        counter += 1;
                        break;
                    case 3: omp_set_lock(&lock); counter = counter + 1; omp_unset_lock(&lock); break;
                    default: red++;
                    }
                }
            }
            tp += omp_get_wtime() - t;
            omp_destroy_lock(&lock);
            int64_t got = mode == 4 ? red : counter;
            if (got < worst) worst = got;
            ok &= got == expected;
        }
        char extra[96]; snprintf(extra, sizeof extra, "\"expected\":%lld,\"lowest\":%lld", (long long)expected, (long long)worst);
        emit("sync", names[mode], p, ts / reps, tp / reps, ok, extra);
    }
}

/* ---- index: (term, doc, pos) postings, merge sort with tasks ----------------- */
typedef struct { uint64_t term; int32_t doc, pos; } Posting;
static int less_eq(const Posting *a, const Posting *b) {
    if (a->term != b->term) return a->term < b->term;
    if (a->doc != b->doc) return a->doc < b->doc;
    return a->pos <= b->pos;
}
static void merge(Posting *a, Posting *tmp, int64_t n, int64_t m) {
    int64_t i = 0, j = m, k = 0;
    while (i < m && j < n) { if (less_eq(&a[i], &a[j])) tmp[k++] = a[i++]; else tmp[k++] = a[j++]; }
    while (i < m) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, n * sizeof *a);
}
static void msort(Posting *a, Posting *tmp, int64_t n, int64_t cutoff) {
    if (n < 2) return;
    int64_t m = n / 2;
    if (n <= cutoff) { msort(a, tmp, m, cutoff); msort(a + m, tmp + m, n - m, cutoff); }
    else { /* divide into two independent tasks; combine only after taskwait */
        #pragma omp task
        msort(a, tmp, m, cutoff);
        #pragma omp task
        msort(a + m, tmp + m, n - m, cutoff);
        #pragma omp taskwait
    }
    merge(a, tmp, n, m);
}
static void fill_page(const Corpus *c, int64_t d, Posting *out) {
    int64_t pos = c->off[d]; int32_t k = 0; uint64_t h;
    while (next_word(c->text, &pos, c->off[d + 1], &h)) { out[k] = (Posting){h, (int32_t)d, k}; k++; }
}
static void cmd_index(const Corpus *c, int p, int reps) {
    int64_t *count = xmalloc(8 * c->n), *start = xmalloc(8 * (c->n + 1));
    int64_t total = 0, terms = 0;
    for (int64_t d = 0; d < c->n; d++) total += page_words(c, d, NULL);
    Posting *ref = xmalloc(total * sizeof *ref), *a = xmalloc(total * sizeof *a), *tmp = xmalloc(total * sizeof *tmp);
    double ts = 0; char extra[200];
    for (int r = 0; r < reps; r++) {
        double t = omp_get_wtime();
        int64_t at = 0;
        for (int64_t d = 0; d < c->n; d++) { start[d] = at; at += page_words(c, d, NULL); }
        for (int64_t d = 0; d < c->n; d++) fill_page(c, d, ref + start[d]);
        msort(ref, tmp, total, INT64_MAX);
        ts += omp_get_wtime() - t;
    }
    for (int64_t i = 0; i < total; i++) terms += i == 0 || ref[i].term != ref[i - 1].term;
    int64_t cutoffs[] = {256, 4096, 65536};
    for (int q = 0; q < 3; q++) {
        double tp = 0, t1 = 0, t2 = 0, t3 = 0; int ok = 1;
        for (int r = 0; r < reps; r++) {
            double t = omp_get_wtime(), a1 = 0, a2 = 0;
            #pragma omp parallel num_threads(p)
            {
                #pragma omp for schedule(dynamic, 16) nowait
                for (int64_t d = 0; d < c->n; d++) count[d] = page_words(c, d, NULL);
                #pragma omp barrier /* phase 1 -> 2: every count must be written */
                #pragma omp single  /* serial prefix sum; implicit barrier ends phase 2 */
                {
                    a1 = omp_get_wtime();
                    start[0] = 0;
                    for (int64_t d = 0; d < c->n; d++) start[d + 1] = start[d] + count[d];
                }
                #pragma omp for schedule(dynamic, 16) /* implicit barrier ends phase 3 */
                for (int64_t d = 0; d < c->n; d++) fill_page(c, d, a + start[d]);
                #pragma omp single
                { a2 = omp_get_wtime(); msort(a, tmp, total, cutoffs[q]); }
            }
            double e = omp_get_wtime();
            tp += e - t; t1 += a1 - t; t2 += a2 - a1; t3 += e - a2;
            ok &= memcmp(a, ref, total * sizeof *a) == 0;
        }
        char name[40]; snprintf(name, sizeof name, "tasks,cutoff=%lld", (long long)cutoffs[q]);
        snprintf(extra, sizeof extra, "\"postings\":%lld,\"terms\":%lld,\"count_s\":%.6f,\"fill_s\":%.6f,\"sort_s\":%.6f",
                 (long long)total, (long long)terms, t1 / reps, t2 / reps, t3 / reps);
        emit("index", name, p, ts / reps, tp / reps, ok, extra);
    }
    free(count); free(start); free(ref); free(a); free(tmp);
}

/* ---- pipeline: per batch, tokenize -> sort -> fold with task dependencies ---- */
static void cmd_pipeline(const Corpus *c, int p, int reps) {
    int nb = c->n < 64 ? (int)c->n : 64;
    uint64_t **buf = xmalloc(nb * sizeof *buf); int64_t *len = xmalloc(8 * nb);
    int64_t ref = 0; double ts = 0, tp = 0; int ok = 1;
    for (int par = 0; par < 2; par++)
        for (int r = 0; r < reps; r++) {
            int64_t distinct = 0;
            double t = omp_get_wtime();
            #pragma omp parallel num_threads(p) if (par)
            #pragma omp single
            {
                for (int b = 0; b < nb; b++) {
                    #pragma omp task depend(out : buf[b]) firstprivate(b)
                    {
                        int64_t lo = b * c->n / nb, hi = (b + 1) * c->n / nb, k = 0;
                        buf[b] = xmalloc(8 * (size_t)(c->off[hi] - c->off[lo] + 1));
                        for (int64_t d = lo; d < hi; d++) k += page_words(c, d, buf[b] + k);
                        len[b] = k;
                    }
                    #pragma omp task depend(inout : buf[b]) firstprivate(b)
                    qsort(buf[b], len[b], 8, cmp_u64);
                    #pragma omp task depend(in : buf[b]) firstprivate(b) shared(distinct)
                    {
                        int64_t u = 0;
                        for (int64_t i = 0; i < len[b]; i++) u += i == 0 || buf[b][i] != buf[b][i - 1];
                        #pragma omp atomic
                        distinct += u;
                        free(buf[b]);
                    }
                }
                #pragma omp taskwait
            }
            t = omp_get_wtime() - t;
            if (par) { tp += t; ok &= distinct == ref; } else { ts += t; ref = distinct; }
        }
    emit("pipeline", "task-depend", p, ts / reps, tp / reps, ok, "");
    free(buf); free(len);
}

/* ---- diff: Levenshtein distance over words ------------------------------------ */
static int min3(int a, int b, int c) { int m = a < b ? a : b; return m < c ? m : c; }

static int edit_serial(const uint64_t *a, int m, const uint64_t *b, int n) {
    int *prev = xmalloc(sizeof(int) * (n + 1)), *cur = xmalloc(sizeof(int) * (n + 1));
    for (int j = 0; j <= n; j++) prev[j] = j;
    for (int i = 1; i <= m; i++) {
        cur[0] = i;
        for (int j = 1; j <= n; j++) cur[j] = min3(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]));
        int *x = prev; prev = cur; cur = x;
    }
    int ans = prev[n]; free(prev); free(cur);
    return ans;
}
/* Cells with equal i+j are independent. Three rolling anti-diagonals indexed by
 * i; the implicit barrier of "omp for" closes each one before the next starts. */
static int edit_diagonal(const uint64_t *a, int m, const uint64_t *b, int n, int p) {
    int *buf[3];
    for (int k = 0; k < 3; k++) buf[k] = xmalloc(sizeof(int) * (m + 1));
    buf[0][0] = 0;
    #pragma omp parallel num_threads(p)
    for (int s = 1; s <= m + n; s++) {
        int *d = buf[s % 3], *d1 = buf[(s + 2) % 3], *d2 = buf[(s + 1) % 3];
        int lo = s > n ? s - n : 0, hi = s < m ? s : m;
        #pragma omp for schedule(static)
        for (int i = lo; i <= hi; i++) {
            int j = s - i;
            d[i] = i == 0 ? j : j == 0 ? i : min3(d1[i - 1] + 1, d1[i] + 1, d2[i - 1] + (a[i - 1] != b[j - 1]));
        }
    }
    int ans = buf[(m + n) % 3][m];
    for (int k = 0; k < 3; k++) free(buf[k]);
    return ans;
}
static void cmd_diff(const Corpus *c, int p, int reps) {
    int64_t np = c->npairs;
    if (!np) { printf("{\"cmd\":\"diff\",\"variant\":\"skipped\",\"reason\":\"no near-duplicate pairs\"}\n"); return; }
    uint64_t **w = xmalloc(2 * np * sizeof *w);
    int *len = xmalloc(sizeof(int) * 2 * np), *ref = xmalloc(sizeof(int) * np), *got = xmalloc(sizeof(int) * np);
    for (int64_t k = 0; k < 2 * np; k++) {
        int64_t d = c->pairs[k];
        w[k] = xmalloc(8 * (size_t)(c->off[d + 1] - c->off[d] + 1)); len[k] = (int)page_words(c, d, w[k]);
    }
    double ts = 0;
    for (int r = 0; r < reps; r++) {
        double t = omp_get_wtime();
        for (int64_t k = 0; k < np; k++) ref[k] = edit_serial(w[2 * k], len[2 * k], w[2 * k + 1], len[2 * k + 1]);
        ts += omp_get_wtime() - t;
    }
    omp_set_max_active_levels(2); /* allow nested (outer, inner) teams */
    int cfg[][2] = {{1, p}, {p, 1}, {2, 2}, {2, 4}, {4, 2}, {4, 4}};
    for (int q = 0; q < 6; q++) {
        int outer = cfg[q][0], inner = cfg[q][1], ok = 1; double tp = 0;
        for (int r = 0; r < reps; r++) {
            double t = omp_get_wtime();
            #pragma omp parallel for num_threads(outer) schedule(dynamic, 1)
            for (int64_t k = 0; k < np; k++)
                got[k] = inner > 1 ? edit_diagonal(w[2 * k], len[2 * k], w[2 * k + 1], len[2 * k + 1], inner)
                                   : edit_serial(w[2 * k], len[2 * k], w[2 * k + 1], len[2 * k + 1]);
            tp += omp_get_wtime() - t;
            ok &= memcmp(got, ref, sizeof(int) * np) == 0;
        }
        char name[40], extra[96];
        snprintf(name, sizeof name, "%souter=%d,inner=%d", q < 2 ? "p-sweep:" : "nested:", outer, inner);
        snprintf(extra, sizeof extra, "\"pairs\":%lld,\"first_distance\":%d", (long long)np, ref[0]);
        emit("diff", name, outer * inner, ts / reps, tp / reps, ok, extra);
    }
    for (int64_t k = 0; k < 2 * np; k++) free(w[k]);
    free(w); free(len); free(ref); free(got);
}

/* ---- budget: best set of pages to re-crawl -------------------------------------
 * Maximize total rank subject to a byte budget and at most `cap` pages per host
 * (politeness). Backtracking over include/skip decisions; a branch is pruned
 * when it breaks the budget, breaks the host cap, or its optimistic bound
 * cannot beat the best value found so far. */
#define MAXK 64
#define MAXH 64
typedef struct { int k, cap; int64_t budget, v[MAXK], w[MAXK]; int h[MAXK]; } Plan;
static int64_t g_best; /* shared incumbent: atomic read, critical check-and-write */

static int64_t best_now(void) {
    int64_t b;
    #pragma omp atomic read
    b = g_best;
    return b;
}
static void offer(int64_t v) {
    if (v <= best_now()) return;
    #pragma omp critical(incumbent)
    if (v > g_best) {
        #pragma omp atomic write
        g_best = v;
    }
}
/* used[] is the branch's private state; each decision is undone afterwards. */
static void search(const Plan *q, int i, int64_t left, int64_t value, int *used, int64_t *nodes) {
    (*nodes)++;
    if (i == q->k) { offer(value); return; }
    double room = (double)left, bound = (double)value; /* fractional relaxation, ignores the cap */
    for (int j = i; j < q->k && room > 0; j++) {
        double take = q->w[j] <= room ? 1.0 : room / (double)q->w[j];
        bound += take * (double)q->v[j]; room -= take * (double)q->w[j];
    }
    if (bound * (1 + 1e-9) < (double)best_now() + 1) return; /* prune: cannot improve */
    if (q->w[i] <= left && used[q->h[i]] < q->cap) {         /* prune: budget, host cap */
        used[q->h[i]]++;
        search(q, i + 1, left - q->w[i], value + q->v[i], used, nodes);
        used[q->h[i]]--;
    }
    search(q, i + 1, left, value, used, nodes);
}
static int64_t run_branches(const Plan *q, int p, omp_sched_t kind, int64_t *nodes_out) {
    int depth = q->k < 10 ? q->k : 10; int64_t nodes = 0;
    g_best = 0;
    omp_set_schedule(kind, kind == omp_sched_dynamic ? 1 : 0);
    #pragma omp parallel for num_threads(p) schedule(runtime) reduction(+ : nodes)
    for (int code = 0; code < (1 << depth); code++) { /* each prefix of decisions = one branch */
        int used[MAXH] = {0}, feasible = 1; int64_t left = q->budget, value = 0;
        for (int i = 0; i < depth && feasible; i++)
            if (!((code >> (depth - 1 - i)) & 1)) { /* 0 = include: good branches come first */
                if (q->w[i] > left || used[q->h[i]] >= q->cap) feasible = 0;
                else { left -= q->w[i]; value += q->v[i]; used[q->h[i]]++; }
            }
        if (feasible) search(q, depth, left, value, used, &nodes);
    }
    *nodes_out = nodes;
    return g_best;
}
typedef struct { double density; int64_t v, w; int h; } Item;
static int by_density(const void *a, const void *b) {
    double x = ((const Item *)a)->density, y = ((const Item *)b)->density; return (x < y) - (x > y);
}
static Plan make_plan(const Corpus *c, int k) {
    Plan q; Item it[MAXK]; int64_t total = 0;
    memset(&q, 0, sizeof q);
    q.k = c->n < k ? (int)c->n : k;
    q.cap = q.k / 20 > 1 ? q.k / 20 : 1; /* few pages per host: politeness */
    for (int i = 0; i < q.k; i++) {
        int64_t d = i * c->n / q.k;
        it[i] = (Item){c->rank[d] / (double)(c->cost[d] + 1), (int64_t)(c->rank[d] * 1e12), c->cost[d] + 1, (int)(c->host[d] % MAXH)};
        total += it[i].w;
    }
    qsort(it, q.k, sizeof *it, by_density);
    for (int i = 0; i < q.k; i++) { q.v[i] = it[i].v; q.w[i] = it[i].w; q.h[i] = it[i].h; }
    q.budget = total * 2 / 5;
    return q;
}
static void cmd_budget(const Corpus *c, int p, int reps, int k) {
    Plan q = make_plan(c, k);
    double ts = 0; int64_t ref = 0, ns = 0; char extra[160];
    for (int r = 0; r < reps; r++) {
        int used[MAXH] = {0}; double t = omp_get_wtime();
        g_best = 0; ns = 0; search(&q, 0, q.budget, 0, used, &ns); ref = g_best;
        ts += omp_get_wtime() - t;
    }
    for (int m = 0; m < 2; m++) {
        double tp = 0; int ok = 1; int64_t np = 0;
        for (int r = 0; r < reps; r++) {
            double t = omp_get_wtime();
            ok &= run_branches(&q, p, m ? omp_sched_dynamic : omp_sched_static, &np) == ref;
            tp += omp_get_wtime() - t;
        }
        snprintf(extra, sizeof extra, "\"candidates\":%d,\"best\":%lld,\"nodes_serial\":%lld,\"nodes\":%lld", q.k, (long long)ref, (long long)ns, (long long)np);
        emit("budget", m ? "dynamic,1" : "static", p, ts / reps, tp / reps, ok, extra);
    }
}

/* ---- selftest ------------------------------------------------------------------- */
static int letters(const char *s, uint64_t *out) { int k = 0; for (; s[k]; k++) out[k] = (unsigned char)s[k]; return k; }
static void cmd_selftest(const Corpus *c, int p) {
    const char *t[][2] = {{"cat", "cut"}, {"kitten", "sitting"}, {"", "abc"}, {"same", "same"}};
    int want[] = {1, 3, 3, 0}, ok = 1;
    for (int i = 0; i < 4; i++) {
        uint64_t a[16], b[16]; int m = letters(t[i][0], a), n = letters(t[i][1], b);
        ok &= edit_serial(a, m, b, n) == want[i] && edit_diagonal(a, m, b, n, p) == want[i];
    }
    emit("selftest", "edit-distance", p, 0, 0, ok, "");
    Plan q = make_plan(c, 16); int64_t brute = 0, nodes;
    for (int code = 0; code < (1 << q.k); code++) {
        int used[MAXH] = {0}, good = 1; int64_t w = 0, v = 0;
        for (int i = 0; i < q.k; i++) if (code >> i & 1) { w += q.w[i]; v += q.v[i]; good &= ++used[q.h[i]] <= q.cap; }
        if (good && w <= q.budget && v > brute) brute = v;
    }
    emit("selftest", "budget-vs-bruteforce", p, 0, 0, run_branches(&q, p, omp_sched_dynamic, &nodes) == brute, "");
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: corpus_omp <command> corpus.bin <threads> [reps] [candidates]");
    const char *cmd = argv[1]; int p = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 3, k = argc > 5 ? atoi(argv[5]) : 40;
    if (p < 1 || p > 64 || reps < 1 || k < 1 || k > MAXK) die("threads 1..64, reps >= 1, candidates 1..64");
    omp_set_dynamic(0);
    Corpus c = load(argv[2]);
    if (c.n < 1) die("empty corpus");
    if (!strcmp(cmd, "team")) cmd_team(&c, p);
    else if (!strcmp(cmd, "stats")) cmd_stats(&c, p, reps);
    else if (!strcmp(cmd, "schedule")) cmd_schedule(&c, p, reps);
    else if (!strcmp(cmd, "sync")) cmd_sync(&c, p, reps);
    else if (!strcmp(cmd, "index")) cmd_index(&c, p, reps);
    else if (!strcmp(cmd, "pipeline")) cmd_pipeline(&c, p, reps);
    else if (!strcmp(cmd, "diff")) cmd_diff(&c, p, reps);
    else if (!strcmp(cmd, "budget")) cmd_budget(&c, p, reps, k);
    else if (!strcmp(cmd, "selftest")) cmd_selftest(&c, p);
    else die("unknown command");
    return 0;
}
