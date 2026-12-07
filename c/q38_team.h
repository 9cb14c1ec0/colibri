/* q38_team.h: Q38_TEAM (on): one OpenMP team for a whole decode step instead of a fork per
 * parallel region. q38_team_run opens a single parallel region; thread 0 runs the step's code
 * as before, the other threads wait. Every `#pragma omp parallel` the step reaches calls
 * GOMP_parallel(fn, data, ...): this file defines that symbol for the engine, and on thread 0
 * of a running team it hands (fn, data) to the waiting threads, runs fn itself and joins at a
 * barrier, instead of starting a team. Worksharing inside fn (omp for, barrier, master) binds
 * to the persistent team, so each region keeps its thread count, thread numbers and static
 * splits (and the NUMA placement made from them); only the fork (~9 us across this host's two
 * sockets in libgomp) becomes a release of spinning threads and a barrier (~2 us). Regions asked
 * for another team size (num_threads, a false if clause) and nested ones go to libgomp as before.
 * The bits do not change: the same functions run on the same threads with the same splits. */
#ifndef Q38_TEAM_H
#define Q38_TEAM_H
#if defined(__linux__) && defined(_OPENMP) && defined(__GNUC__) && !defined(__clang__)
#include <dlfcn.h>
#include <omp.h>
#include <immintrin.h>
#define Q38_TEAM_ON 1
typedef void (*q38_gomp_fn)(void *);
static int g_q38_team_serial;                  /* thread 0 is in a team's serial code */
static int g_q38_team_n;
static q38_gomp_fn volatile g_q38_job_fn;
static void *volatile g_q38_job_data;
static unsigned g_q38_job_seq;
static unsigned long g_q38_team_jobs;
extern void GOMP_barrier(void);
static void (*g_q38_real_parallel)(q38_gomp_fn, void *, unsigned, unsigned);
/* Q38_TRACE=1: where the team's threads wait. The engine's GOMP_barrier and GOMP_loop_end (the
 * end of a dynamic `omp for`) wrap libgomp's and stamp each thread's arrival and departure
 * (rdtsc); a thread's table, keyed by (region function, call site), sums its wait at the barrier
 * and its work since its previous one. Team regions add the master's serial time before each
 * region (call site 2) and each worker's idle time waiting for it (call site 1). Printed at the
 * end of each request as offsets in the executable (addr2line -f -e qwen38 0x...). Off: one load
 * and a branch a barrier. The bits do not change. */
typedef struct { uintptr_t fn, ra; uint64_t wait, work, n; } q38_tr_ent;
#define Q38_TR_N 4096
static int g_q38_tr;
static double g_q38_tr_tps;                     /* rdtsc ticks a second */
static q38_tr_ent *g_q38_tr_tab[256];
static int g_q38_tr_nt;
static __thread q38_tr_ent *t_q38_tr;
static __thread uint64_t t_q38_tr_last;
static __thread uintptr_t t_q38_tr_fn;
static void (*g_q38_real_barrier)(void), (*g_q38_real_loop_end)(void);
__attribute__((constructor)) static void q38_tr_init(void) {
    g_q38_real_barrier = (void (*)(void))dlsym(RTLD_NEXT, "GOMP_barrier");
    g_q38_real_loop_end = (void (*)(void))dlsym(RTLD_NEXT, "GOMP_loop_end");
    if (!g_q38_real_barrier || !g_q38_real_loop_end) { fprintf(stderr, "Q38_TEAM: libgomp's barriers not found\n"); abort(); }
    const char *e = getenv("Q38_TRACE"); g_q38_tr = e && *e == '1';
    if (g_q38_tr) {
        struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); uint64_t t0 = __rdtsc();
        do clock_gettime(CLOCK_MONOTONIC, &b); while ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec) < 2e7);
        g_q38_tr_tps = (double)(__rdtsc() - t0) / ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9);
    }
}
static q38_tr_ent *q38_tr_slot(uintptr_t fn, uintptr_t ra) {
    if (!t_q38_tr) {
        t_q38_tr = (q38_tr_ent *)calloc(Q38_TR_N, sizeof *t_q38_tr);
        const int i = __atomic_fetch_add(&g_q38_tr_nt, 1, __ATOMIC_RELAXED);
        if (i < 256) g_q38_tr_tab[i] = t_q38_tr;
    }
    unsigned i = (unsigned)((fn * 0x9E3779B97F4A7C15ull ^ ra * 0xC2B2AE3D27D4EB4Full) >> 40) & (Q38_TR_N - 1);
    for (int k = 0; k < Q38_TR_N; k++, i = (i + 1) & (Q38_TR_N - 1)) {
        q38_tr_ent *e = &t_q38_tr[i];
        if (!e->fn && !e->ra) { e->fn = fn; e->ra = ra; return e; }
        if (e->fn == fn && e->ra == ra) return e;
    }
    return &t_q38_tr[0];
}
static inline void q38_tr_rec(uintptr_t ra, uint64_t a, uint64_t b) {
    q38_tr_ent *e = q38_tr_slot(t_q38_tr_fn, ra);
    if (t_q38_tr_last) e->work += a - t_q38_tr_last;
    e->wait += b - a; e->n++; t_q38_tr_last = b;
}
void q38_gomp_barrier(void) __asm__("GOMP_barrier");
void q38_gomp_barrier(void) {
    if (!g_q38_tr) { g_q38_real_barrier(); return; }
    const uint64_t a = __rdtsc(); g_q38_real_barrier(); const uint64_t b = __rdtsc();
    q38_tr_rec((uintptr_t)__builtin_return_address(0), a, b);
}
void q38_gomp_loop_end(void) __asm__("GOMP_loop_end");
void q38_gomp_loop_end(void) {
    if (!g_q38_tr) { g_q38_real_loop_end(); return; }
    const uint64_t a = __rdtsc(); g_q38_real_loop_end(); const uint64_t b = __rdtsc();
    q38_tr_rec((uintptr_t)__builtin_return_address(0), a, b);
}
extern char __executable_start;
typedef struct { uintptr_t fn, ra; double wait, work, n; } q38_tr_sum;
static int q38_tr_cmp(const void *a, const void *b) {
    const double x = ((const q38_tr_sum *)a)->wait + ((const q38_tr_sum *)a)->work * (((const q38_tr_sum *)a)->ra == 2),
                 y = ((const q38_tr_sum *)b)->wait + ((const q38_tr_sum *)b)->work * (((const q38_tr_sum *)b)->ra == 2);
    return x < y ? 1 : x > y ? -1 : 0;
}
/* the team's waits since the last report, per thread on average, the largest first */
static void q38_trace_report(void) {
    if (!g_q38_tr) return;
    const int nt = g_q38_tr_nt < 256 ? g_q38_tr_nt : 256;
    q38_tr_sum *all = (q38_tr_sum *)calloc((size_t)Q38_TR_N * 4, sizeof *all); int na = 0;
    double tw = 0, tk = 0, ts = 0;
    for (int t = 0; t < nt; t++) for (int i = 0; i < Q38_TR_N; i++) {
        const q38_tr_ent *e = &g_q38_tr_tab[t][i];
        if (!e->n) continue;
        int k = 0; while (k < na && (all[k].fn != e->fn || all[k].ra != e->ra)) k++;
        if (k == na) { if (na == Q38_TR_N * 4) continue; all[na].fn = e->fn; all[na].ra = e->ra; na++; }
        all[k].wait += e->wait / g_q38_tr_tps * 1e3 / nt; all[k].work += e->work / g_q38_tr_tps * 1e3 / nt; all[k].n += (double)e->n / nt;
        if (e->ra == 2) ts += e->work / g_q38_tr_tps * 1e3; else tw += e->wait / g_q38_tr_tps * 1e3 / nt;
        tk += e->work / g_q38_tr_tps * 1e3 / nt;
    }
    qsort(all, (size_t)na, sizeof *all, q38_tr_cmp);
    const uintptr_t base = (uintptr_t)&__executable_start;
    fprintf(stderr, "[trace] %d threads; per thread: wait %.1f ms, work %.1f ms; master serial before regions %.1f ms\n", nt, tw, tk, ts);
    fprintf(stderr, "[trace]   fn          site        kind     calls/thr  wait ms/thr  work ms/thr\n");
    for (int k = 0; k < na && k < 40; k++) {
        const char *kind = all[k].ra == 1 ? "idle" : all[k].ra == 2 ? "serial" : "barrier";
        fprintf(stderr, "[trace]   0x%-9lx 0x%-9lx %-8s %9.0f  %11.2f  %11.2f\n", (unsigned long)(all[k].fn ? all[k].fn - base : 0),
                (unsigned long)(all[k].ra > 2 ? all[k].ra - base : all[k].ra), kind, all[k].n, all[k].wait, all[k].work);
    }
    for (int t = 0; t < nt; t++) memset(g_q38_tr_tab[t], 0, (size_t)Q38_TR_N * sizeof(q38_tr_ent));
    free(all);
}
/* the engine's GOMP_parallel (the asm label keeps the C name apart from GCC's builtin) */
void q38_gomp_parallel(q38_gomp_fn fn, void *data, unsigned num_threads, unsigned flags) __asm__("GOMP_parallel");
void q38_gomp_parallel(q38_gomp_fn fn, void *data, unsigned num_threads, unsigned flags) {
    if (g_q38_team_serial && omp_get_thread_num() == 0 && (num_threads == 0 || num_threads == (unsigned)g_q38_team_n)) {
        g_q38_team_serial = 0;
        if (g_q38_tr) {   /* the master's serial time since its last barrier */
            const uint64_t now = __rdtsc(); q38_tr_ent *e = q38_tr_slot((uintptr_t)fn, 2);
            if (t_q38_tr_last) e->work += now - t_q38_tr_last;
            e->n++; t_q38_tr_last = now; t_q38_tr_fn = (uintptr_t)fn;
        }
        g_q38_job_fn = fn; g_q38_job_data = data;
        __atomic_add_fetch(&g_q38_job_seq, 1, __ATOMIC_RELEASE);
        fn(data);
        GOMP_barrier();
        t_q38_tr_fn = 0;
        g_q38_team_jobs++;
        g_q38_team_serial = 1;
        return;
    }
    if (!g_q38_real_parallel) {
        g_q38_real_parallel = (void (*)(q38_gomp_fn, void *, unsigned, unsigned))dlsym(RTLD_NEXT, "GOMP_parallel");
        if (!g_q38_real_parallel) { fprintf(stderr, "Q38_TEAM: libgomp's GOMP_parallel not found\n"); abort(); }
    }
    g_q38_real_parallel(fn, data, num_threads, flags);
}
/* omp_in_parallel() for the engine's own "already in a region?" tests: thread 0's serial code
 * inside a team is not in a region */
static inline int q38_in_par(void) { return omp_in_parallel() && !(g_q38_team_serial && omp_get_thread_num() == 0); }
static void q38_team_worker(unsigned seen) {   /* seen: the job count before the team began */
    for (;;) {
        unsigned s;
        while ((s = __atomic_load_n(&g_q38_job_seq, __ATOMIC_ACQUIRE)) == seen) _mm_pause();
        seen = s;
        q38_gomp_fn fn = g_q38_job_fn;
        if (!fn) return;
        if (g_q38_tr) {   /* a worker's idle time waiting for this region */
            const uint64_t now = __rdtsc(); q38_tr_ent *e = q38_tr_slot((uintptr_t)fn, 1);
            if (t_q38_tr_last) e->wait += now - t_q38_tr_last;
            e->n++; t_q38_tr_last = now; t_q38_tr_fn = (uintptr_t)fn;
        }
        fn(g_q38_job_data);
        GOMP_barrier();
    }
}
static int q38_team_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("Q38_TEAM"); on = !(e && *e == '0'); } return on; }
/* body(ctx) on thread 0 with the team waiting for its regions */
static void q38_team_run(void (*body)(void *), void *ctx) {
    if (!q38_team_on() || omp_in_parallel()) { body(ctx); return; }
    const unsigned base = __atomic_load_n(&g_q38_job_seq, __ATOMIC_ACQUIRE);   /* before any worker can miss a job */
    #pragma omp parallel
    {
        if (omp_get_thread_num() == 0) {
            g_q38_team_n = omp_get_num_threads();
            g_q38_team_serial = 1;
            body(ctx);
            g_q38_team_serial = 0;
            g_q38_job_fn = NULL;
            __atomic_add_fetch(&g_q38_job_seq, 1, __ATOMIC_RELEASE);
        } else q38_team_worker(base);
    }
}
#else
static inline int q38_in_par(void) {
#ifdef _OPENMP
    return omp_in_parallel();
#else
    return 0;
#endif
}
static void q38_team_run(void (*body)(void *), void *ctx) { body(ctx); }
static void q38_trace_report(void) {}
#endif
#endif
