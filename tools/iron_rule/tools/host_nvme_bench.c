/* Offline NVMe O_DIRECT + io_uring probe for the Iron Rule NVMe tier.
 * Creates a temporary file in the given directory, then measures:
 *   - sequential 128 KiB O_DIRECT reads  (QD=32)
 *   - random 4 KiB O_DIRECT reads        (QD=64)
 *   - single-queue 4 KiB latency         (QD=1)
 * Build: gcc -O3 -o host_nvme_bench host_nvme_bench.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                              unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

struct ring {
    int fd;
    unsigned *sq_head, *sq_tail, *sq_mask, *sq_entries, *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz;
};

static int ring_init(struct ring *r, unsigned entries) {
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    r->fd = sys_io_uring_setup(entries, &p);
    if (r->fd < 0) return -1;
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    unsigned char *sq = mmap(0, r->sq_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    unsigned char *cq = mmap(0, r->cq_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_CQ_RING);
    struct io_uring_sqe *sqes = mmap(0, p.sq_entries * sizeof(struct io_uring_sqe),
                                     PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                     r->fd, IORING_OFF_SQES);
    if (sq == MAP_FAILED || cq == MAP_FAILED || sqes == MAP_FAILED) return -1;
    r->sq_ptr = sq; r->cq_ptr = cq; r->sqes = sqes;
    r->sq_head = (unsigned *)(sq + p.sq_off.head);
    r->sq_tail = (unsigned *)(sq + p.sq_off.tail);
    r->sq_mask = (unsigned *)(sq + p.sq_off.ring_mask);
    r->sq_entries = (unsigned *)(sq + p.sq_off.ring_entries);
    r->sq_array = (unsigned *)(sq + p.sq_off.array);
    r->cq_head = (unsigned *)(cq + p.cq_off.head);
    r->cq_tail = (unsigned *)(cq + p.cq_off.tail);
    r->cq_mask = (unsigned *)(cq + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
    *r->sq_head = 0; *r->sq_tail = 0; *r->cq_head = 0; *r->cq_tail = 0;
    return 0;
}

static void prep_read(struct ring *r, int fd, void *buf, unsigned len, uint64_t off,
                      unsigned long long tag) {
    unsigned tail = *r->sq_tail;
    unsigned idx = tail & *r->sq_mask;
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = fd;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = len;
    sqe->off = off;
    sqe->user_data = tag;
    r->sq_array[idx] = idx;
    __sync_synchronize();
    *r->sq_tail = tail + 1;
}

static int flush_submit(struct ring *r, unsigned n) {
    return sys_io_uring_enter(r->fd, n, 0, 0) == (int)n ? 0 : -1;
}

static int reap(struct ring *r, unsigned want, int *errs) {
    unsigned done = 0;
    while (done < want) {
        unsigned head = *r->cq_head;
        __sync_synchronize();
        unsigned tail = *r->cq_tail;
        while (head != tail && done < want) {
            struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
            if (cqe->res < 0) (*errs)++;
            head++;
            done++;
        }
        *r->cq_head = head;
        if (done < want && sys_io_uring_enter(r->fd, 0, want - done, IORING_ENTER_GETEVENTS) < 0)
            return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    const size_t file_bytes = (size_t)512 * 1024 * 1024;
    char path[512];
    snprintf(path, sizeof(path), "%s/.host_nvme_bench.tmp", dir);
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, 4 * 1024 * 1024) != 0) return 2;
    memset(buf, 0x5a, 4 * 1024 * 1024);
    int wfd = open(path, O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
    if (wfd < 0) { perror("create"); return 2; }
    for (size_t off = 0; off < file_bytes; off += 1024 * 1024) {
        ssize_t n = pwrite(wfd, buf, 1024 * 1024, off);
        if (n != 1024 * 1024) { perror("pwrite"); return 2; }
    }
    fsync(wfd);
    close(wfd);

    struct ring r;
    if (ring_init(&r, 128) != 0) { perror("io_uring_setup"); unlink(path); return 2; }
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); unlink(path); return 2; }

    int errs = 0;
    double seq_gbs = 0;
    {
        const unsigned qd = 32, blk = 128 * 1024;
        const size_t span = file_bytes;
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            size_t off = 0;
            unsigned inflight = 0;
            double t0 = now_s();
            while (off < span) {
                unsigned room = qd - inflight;
                if (room > (span - off) / blk) room = (unsigned)((span - off) / blk);
                for (unsigned i = 0; i < room; i++) {
                    prep_read(&r, fd, (char *)buf + i * blk, blk, off + (uint64_t)i * blk, 1);
                }
                flush_submit(&r, room);
                off += (size_t)room * blk;
                inflight += room;
                if (inflight == qd) {
                    reap(&r, qd, &errs);
                    inflight = 0;
                }
            }
            if (inflight) reap(&r, inflight, &errs);
            double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        seq_gbs = (double)file_bytes / best / 1e9;
    }

    double rand_iops = 4100.0, rand_gbs = 0.0;
    {
        const unsigned qd = 64, blk = 4096;
        const size_t blocks = file_bytes / blk;
        unsigned long long state = 0x9e3779b97f4a7c15ULL;
        double t_end = now_s() + 1.5;
        unsigned long long ops = 0;
        double t_start = now_s();
        /* Prime queue. */
        for (unsigned i = 0; i < qd; i++) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            size_t off = (state % blocks) * blk;
            prep_read(&r, fd, (char *)buf + (i % 32) * blk, blk, off, i);
        }
        flush_submit(&r, qd);
        unsigned nq = qd;
        while (now_s() < t_end) {
            reap(&r, nq, &errs);
            ops += nq;
            for (unsigned i = 0; i < nq; i++) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                size_t off = (state % blocks) * blk;
                prep_read(&r, fd, (char *)buf + (i % 32) * blk, blk, off, i);
            }
            flush_submit(&r, nq);
        }
        reap(&r, nq, &errs);
        double dt = now_s() - t_start;
        rand_iops = (double)ops / dt;
        rand_gbs = rand_iops * blk / 1e9;
    }

    double lat_us = 0.0;
    {
        const unsigned blk = 4096;
        double t0 = now_s();
        const int iters = 200;
        for (int i = 0; i < iters; i++) {
            prep_read(&r, fd, buf, blk, (uint64_t)((i * 4096) % (int)(file_bytes / blk)) * blk, 1);
            flush_submit(&r, 1);
            reap(&r, 1, &errs);
        }
        lat_us = (now_s() - t0) / iters * 1e6;
    }

    close(fd);
    unlink(path);
    printf("{\n");
    printf("  \"device_path\": \"%s\",\n", path);
    printf("  \"seq_128k_qd32_gbs\": %.3f,\n", seq_gbs);
    printf("  \"rand_4k_qd64_iops\": %.1f,\n", rand_iops);
    printf("  \"rand_4k_qd64_gbs\": %.3f,\n", rand_gbs);
    printf("  \"sync_4k_latency_us\": %.2f,\n", lat_us);
    printf("  \"io_errors\": %d\n", errs);
    printf("}\n");
    return errs ? 1 : 0;
}
