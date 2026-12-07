/* q38_numa.h: Q38_NUMA=1 on a two-socket Linux host. Every read of the decode's weights
 * from the socket the reading thread runs on:
 *  - the trunk's matrices (decode: a static split of 16-row groups, gq_matmul_act /
 *    matmul_q_idot_r16) have each thread's groups moved to that thread's node the first
 *    time the matrix is used (q38_numa_place_static);
 *  - a routed expert's rows in two halves, the first on node 0 and the second on node 1
 *    (q38_numa_place_halves), and the grouped MoE hands each node's threads the row blocks
 *    of their half first (q38_moe_decode_grouped), stealing the other half's when theirs run out.
 * Each output row is still one thread's, through the same kernel: the bits do not change.
 * Pages move with mbind(MPOL_PREFERRED, MPOL_MF_MOVE); a page that will not move stays. */
#ifndef Q38_NUMA_H
#define Q38_NUMA_H
#if defined(__linux__) && defined(_OPENMP)
#include <unistd.h>
#include <sys/syscall.h>
#include <omp.h>
#define Q38_NUMA_MAXT 1024
static int g_q38_numa = 0;                     /* 1 once q38_numa_init found two nodes */
static int g_q38_numa_T = 0;
static unsigned char g_q38_thr_node[Q38_NUMA_MAXT];
static void q38_numa_init(void) {
    const char *e = getenv("Q38_NUMA");
    if (!(e && *e && *e != '0')) return;
    int T = omp_get_max_threads(); if (T > Q38_NUMA_MAXT) { fprintf(stderr, "[qwen38] Q38_NUMA: %d threads, more than %d; off\n", T, Q38_NUMA_MAXT); return; }
    int seen[2] = {0, 0}, bad = 0;
    #pragma omp parallel
    {
        unsigned cpu = 0, node = 0;
        if (syscall(SYS_getcpu, &cpu, &node, NULL) != 0) node = 255;
        int t = omp_get_thread_num();
        g_q38_thr_node[t] = (unsigned char)node;
        #pragma omp critical
        { if (node < 2) seen[node]++; else bad = 1; }
    }
    if (bad || !seen[0] || !seen[1]) { fprintf(stderr, "[qwen38] Q38_NUMA: needs a team on exactly two nodes (node0 %d, node1 %d threads); off\n", seen[0], seen[1]); return; }
    g_q38_numa_T = T; g_q38_numa = 1;
    fprintf(stderr, "[qwen38] Q38_NUMA: %d threads, %d on node 0 and %d on node 1; weights placed by the thread that reads them\n", T, seen[0], seen[1]);
}
static inline int q38_numa_node(void) { return g_q38_thr_node[omp_get_thread_num()]; }
/* [p, p + n) to node, whole pages (a page shared with a neighbour goes with the later call) */
static void q38_numa_bind(const void *p, size_t n, int node) {
    if (!n) return;
    const uintptr_t pg = 4096, a = (uintptr_t)p & ~(pg - 1), b = ((uintptr_t)p + n + pg - 1) & ~(pg - 1);
    unsigned long mask = 1UL << node;
    syscall(SYS_mbind, (void *)a, (unsigned long)(b - a), 1 /* MPOL_PREFERRED */, &mask, sizeof mask * 8, 2 /* MPOL_MF_MOVE */);
}
/* G groups of gb bytes read by `#pragma omp for schedule(static)` over the team: libgomp gives
 * thread t the iterations [q t + min(t, r) ...) with q = G / T, r = G % T. */
static void q38_numa_place_static(const void *base, int64_t G, int64_t gb) {
    const int T = g_q38_numa_T; const int64_t q = G / T, r = G % T;
    for (int t = 0; t < T; t++) {
        const int64_t s0 = q * t + (t < r ? t : r), n = q + (t < r ? 1 : 0);
        if (n > 0) q38_numa_bind((const uint8_t *)base + s0 * gb, (size_t)(n * gb), g_q38_thr_node[t]);
    }
}
/* rows [0, rows/2) to node 0, the rest to node 1 (rb bytes a row; rows a multiple of 32) */
static void q38_numa_place_halves(const void *base, int64_t rows, int64_t rb) {
    q38_numa_bind(base, (size_t)(rows / 2 * rb), 0);
    q38_numa_bind((const uint8_t *)base + rows / 2 * rb, (size_t)((rows - rows / 2) * rb), 1);
}
#else
static int g_q38_numa = 0;
static void q38_numa_init(void) {}
static inline int q38_numa_node(void) { return 0; }
static void q38_numa_place_static(const void *b, int64_t G, int64_t gb) { (void)b; (void)G; (void)gb; }
static void q38_numa_place_halves(const void *b, int64_t r, int64_t rb) { (void)b; (void)r; (void)rb; }
#endif
#endif
