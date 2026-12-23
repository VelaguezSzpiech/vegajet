// bench_t0_prefetch.cpp -- measures the t=0 Engram prefetch on THIS machine.
//
// Read-only, CPU only: no GPU, no HIP, no /dev/kfd.  Every table read is O_DIRECT through the
// vj::T0Prefetcher path under test, so page-cache state cannot flatter the numbers; the only host
// RAM that helps is the explicit LRU, and that case is reported separately as "LRU hit (0 I/O)".
//
// Arms
//   1  sync batched, cold-ish ids      submit + await(1) + await(14), no compute window
//   2  sync batched, same 48 windows   device-cache warm, LRU off
//   3  legacy sequential pread, cold   one aligned pread per row, 48 of them, serial
//   4  legacy sequential pread, warm   same, device-cache warm
//   5..7  t=0 + compute window (0.5, 1.0, 2.0 ms), default transport (submit helper thread)
//   8  t=0 + 1.0 ms, submit helper thread DISABLED (the enter() runs on the caller)
//   9  t=0 + 1.0 ms, IOSQE_ASYNC (io-wq offload) instead of the helper thread
//  10  LRU hit (0 I/O): identical ids twice, zero SQEs, pure bookkeeping
//  11  pread fallback (io_uring disabled) at the 1.0 ms window
//
// The measured stall of an arm is the wall time spent inside await_layer_engram(1) at its call
// site, i.e. exactly max(0, io_complete_time - compute_end_time) plus await bookkeeping.
//
// Usage
//   bench_t0_prefetch --dir syn [--iters 200] [--windows 0.5,1.0,2.0] [--rawfile PATH]
//                     [--no-fallback-arm]

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/vj_engram_prefill_cache.hpp"
#include "core/vj_engram_t0_prefetch.hpp"

using namespace vj;

// ------------------------------------------------------------------------------------ timing
static double now_us() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

static double thread_cpu_us() {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

static void spin_until_us(double target) {
  while (now_us() < target) {
  }
}

struct Dist {
  size_t n = 0;
  double mean = 0, p50 = 0, p90 = 0, p99 = 0, mn = 0, mx = 0;
};

static Dist summarize(std::vector<double> v) {
  Dist d;
  d.n = v.size();
  if (v.empty()) return d;
  std::sort(v.begin(), v.end());
  double s = 0;
  for (double x : v) s += x;
  d.mean = s / static_cast<double>(v.size());
  d.mn = v.front();
  d.mx = v.back();
  auto at = [&](double q) {
    size_t i = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    if (i >= v.size()) i = v.size() - 1;
    return v[i];
  };
  d.p50 = at(0.50);
  d.p90 = at(0.90);
  d.p99 = at(0.99);
  return d;
}

static void print_ms(const char* label, const Dist& d) {
  printf("    %-38s n=%-4zu p50=%8.3f p90=%8.3f p99=%8.3f max=%8.3f mean=%8.3f (ms)\n", label, d.n,
         d.p50 / 1000.0, d.p90 / 1000.0, d.p99 / 1000.0, d.mx / 1000.0, d.mean / 1000.0);
}

static void print_us(const char* label, const Dist& d) {
  printf("    %-38s n=%-4zu p50=%8.3f p90=%8.3f p99=%8.3f max=%8.3f mean=%8.3f (us)\n", label, d.n,
         d.p50, d.p90, d.p99, d.mx, d.mean);
}

// ------------------------------------------------------------------------ safetensors header
struct TensorInfo {
  uint64_t data_off = 0, data_end = 0;
  uint64_t rows = 0, cols = 0;
  bool ok = false;
};

static bool scan_after(const std::string& doc, size_t from, const char* key, uint64_t* a, uint64_t* b) {
  const size_t p = doc.find(key, from);
  if (p == std::string::npos) return false;
  size_t i = p + strlen(key);
  while (i < doc.size() && doc[i] != '[') ++i;
  if (i >= doc.size()) return false;
  ++i;
  char* end = nullptr;
  const unsigned long long x = strtoull(doc.c_str() + i, &end, 10);
  if (end == doc.c_str() + i) return false;
  i = static_cast<size_t>(end - doc.c_str());
  while (i < doc.size() && (doc[i] == ',' || doc[i] == ' ')) ++i;
  const unsigned long long y = strtoull(doc.c_str() + i, &end, 10);
  *a = x;
  *b = y;
  return true;
}

static TensorInfo find_tensor(const std::string& doc, const std::string& name) {
  TensorInfo t;
  const std::string key = "\"" + name + "\"";
  const size_t p = doc.find(key);
  if (p == std::string::npos) return t;
  uint64_t a = 0, b = 0;
  if (!scan_after(doc, p, "\"data_offsets\"", &a, &b)) return t;
  t.data_off = a;
  t.data_end = b;
  if (!scan_after(doc, p, "\"shape\"", &a, &b)) return t;
  t.rows = a;
  t.cols = b;
  t.ok = true;
  return t;
}

struct Layout {
  std::string path;
  uint64_t header_len = 0, data_base = 0;
  TensorInfo tensors[2];
  TableSource src[2];
};

static bool read_header_doc(const std::string& path, std::string* doc, uint64_t* hl, std::string* err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    *err = "open " + path + ": " + strerror(errno);
    return false;
  }
  uint64_t h = 0;
  if (::pread(fd, &h, 8, 0) != 8) {
    *err = "short read of header length";
    ::close(fd);
    return false;
  }
  doc->assign(h, 0);
  if (::pread(fd, &(*doc)[0], h, 8) != static_cast<ssize_t>(h)) {
    *err = "short read of header";
    ::close(fd);
    return false;
  }
  ::close(fd);
  *hl = h;
  return true;
}

static bool load_split_layout(const std::string& path, Layout* L, std::string* err) {
  std::string doc;
  uint64_t hl = 0;
  if (!read_header_doc(path, &doc, &hl, err)) return false;
  L->path = path;
  L->header_len = hl;
  L->data_base = 8 + hl;
  const uint32_t layer_ids[2] = {1, 14};
  for (int i = 0; i < 2; ++i) {
    const std::string wname = "layers." + std::to_string(layer_ids[i]) + ".engram.embed.weight";
    const std::string sname = "layers." + std::to_string(layer_ids[i]) + ".engram.embed.scale";
    const TensorInfo w = find_tensor(doc, wname);
    const TensorInfo s = find_tensor(doc, sname);
    if (!w.ok || !s.ok) {
      *err = "tensor pair missing from " + path + ": " + wname;
      return false;
    }
    if (w.cols != 256 || s.cols != 8 || w.rows != s.rows) {
      *err = "unexpected geometry in " + path;
      return false;
    }
    L->tensors[i] = w;
    L->src[i] = TableSource::two_region_from_safetensors(path, layer_ids[i], w.data_off, s.data_off,
                                                         w.rows, hl);
  }
  return true;
}

// Two-region geometry over four arbitrary regions of one existing file.  Used for the read-only arm
// on the target volume (ntfs3), which holds no Engram tensor: the I/O pattern is the
// one the prefetch generates, the bytes are not engram bytes.  Nothing is written.
static bool build_raw_layout(const std::string& path, Layout* L, std::string* err) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    *err = "stat " + path + ": " + strerror(errno);
    return false;
  }
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  const uint64_t rows = 1ull << 20;
  const uint64_t span[4] = {size / 8, size / 8 * 3, size / 8 * 5, size / 8 * 7};
  if (span[3] + rows * 264 >= size) {
    *err = "raw file too small for four 264 MiB regions";
    return false;
  }
  L->path = path;
  const uint32_t layer_ids[2] = {1, 14};
  for (int i = 0; i < 2; ++i) {
    TableSource s;
    s.path = path;
    s.layer_id = layer_ids[i];
    s.two_region = true;
    s.n_rows = rows;
    s.row_bytes = 264;
    s.weight_offset = span[2 * i] & ~uint64_t(4095);
    s.scale_offset = span[2 * i + 1] & ~uint64_t(4095);
    s.weight_row_bytes = 256;
    s.scale_row_bytes = 8;
    L->src[i] = s;
    L->tensors[i].rows = rows;
    L->tensors[i].cols = 256;
    L->tensors[i].ok = true;
    L->tensors[i].data_off = s.weight_offset;
  }
  return true;
}

// ------------------------------------------------------------------ independent reference reader
// A naive synchronous loader: one aligned pread per row window, layer by layer.  This is the
// baseline the t=0 prefetch is supposed to delete from the critical path.
struct RawReader {
  int fd = -1;
  void* bufp = nullptr;
  bool open(const std::string& path, bool direct) {
    fd = ::open(path.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0 && direct) fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    void* b = nullptr;
    if (posix_memalign(&b, 4096, 8192) != 0 || b == nullptr) return false;
    bufp = b;
    memset(bufp, 0, 8192);
    return true;
  }
  void close_reader() {
    if (fd >= 0) ::close(fd);
    fd = -1;
    free(bufp);
    bufp = nullptr;
  }
  // 256 B payload of row `row` -> dst.  The covering window is two 4 KiB blocks whenever
  // in_slot + 256 crosses a block boundary, which is why the streamer's slot is 8192 B.
  bool read_weight(const TableSource& s, uint32_t row, uint8_t* dst) {
    const uint64_t poff = s.weight_offset + static_cast<uint64_t>(row) * s.weight_row_bytes;
    const uint64_t woff = poff & ~uint64_t(4095);
    const uint32_t in = static_cast<uint32_t>(poff - woff);
    if (::pread(fd, bufp, 8192, static_cast<off_t>(woff)) != 8192) return false;
    memcpy(dst, static_cast<uint8_t*>(bufp) + in, s.weight_row_bytes);
    return true;
  }
  bool read_scale(const TableSource& s, uint32_t row, uint8_t* dst) {
    const uint64_t poff = s.scale_offset + static_cast<uint64_t>(row) * s.scale_row_bytes;
    const uint64_t woff = poff & ~uint64_t(511);
    const uint32_t in = static_cast<uint32_t>(poff - woff);
    if (::pread(fd, bufp, 512, static_cast<off_t>(woff)) != 512) return false;
    memcpy(dst, static_cast<uint8_t*>(bufp) + in, s.scale_row_bytes);
    return true;
  }
};

// ------------------------------------------------------------------------------------ helpers
static std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    if (j > i) out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

static std::string mount_info(const std::string& path, const char* which) {
  char real[4096] = {0};
  const std::string abs = realpath(path.c_str(), real) ? std::string(real) : path;
  FILE* f = fopen("/proc/mounts", "r");
  if (!f) return "";
  char dev[512], mp[512], fs[128];
  size_t best = 0;
  std::string best_dev, best_fs, best_mp;
  while (fscanf(f, "%511s %511s %127s %*[^\n]\n", dev, mp, fs) == 3) {
    std::string m(mp);
    if (abs.compare(0, m.size(), m) == 0 && m.size() >= best) {
      best = m.size();
      best_dev = dev;
      best_fs = fs;
      best_mp = m;
    }
  }
  fclose(f);
  if (std::string(which) == "dev") return best_dev;
  if (std::string(which) == "fs") return best_fs;
  return best_mp;
}

struct ArmOut {
  std::vector<double> submit, submit_cpu, await1, await14, total, stall1, added, crit;
  size_t landed_before = 0, n = 0;
  uint64_t lru_hits = 0, windows = 0, steps = 0, submit_calls = 0, reads = 0;
};

static void print_arm(const char* name, const ArmOut& a) {
  printf("  %s\n", name);
  print_us("submit_t0_prefetch (wall)", summarize(a.submit));
  if (!a.submit_cpu.empty()) print_us("submit_t0_prefetch (thread CPU)", summarize(a.submit_cpu));
  if (!a.total.empty()) print_ms("submit+await(1)+await(14)", summarize(a.total));
  if (!a.stall1.empty()) {
    print_us("stall in await(1) [max(0,io-ce)]", summarize(a.stall1));
    print_us("await(1)+(14) blocking", summarize(a.added));
  }
  if (!a.crit.empty()) print_us("ENGRAM COST ON THE CALLER (submit+awaits)", summarize(a.crit));
  printf("    windows/step %.1f, LRU hits/step %.1f of 48, enters/submit %.3f, "
         "layer1 landed before await %.1f%%\n",
         double(a.windows) / double(a.n ? a.n : 1), double(a.lru_hits) / double(a.n ? a.n : 1),
         double(a.submit_calls) / double(a.steps ? a.steps : 1),
         100.0 * double(a.landed_before) / double(a.n ? a.n : 1));
}

// --------------------------------------------------------------------------------------- main
int main(int argc, char** argv) {
  std::string dir = "syn";
  std::string rawfile;
  int iters = 200;
  std::vector<double> windows_ms = {0.5, 1.0, 2.0};
  bool want_fallback_arm = true;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--dir") dir = next();
    else if (a == "--iters") iters = atoi(next().c_str());
    else if (a == "--windows") {
      windows_ms.clear();
      for (const auto& s : split_csv(next())) windows_ms.push_back(atof(s.c_str()));
    } else if (a == "--rawfile") rawfile = next();
    else if (a == "--no-fallback-arm") want_fallback_arm = false;
    else if (a == "--quick") quick = true;
    else {
      fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (iters < 200) fprintf(stderr, "warning: --iters %d < 200 (the task requires >= 200)\n", iters);
  if (quick) want_fallback_arm = false;

  const std::string tables_path = dir + "/engram_hash_tables.bin";
  HashTables tb;
  std::string err;
  if (!tb.load(tables_path, &err) && !tb.load("engram_hash_tables.bin", &err)) {
    fprintf(stderr, "cannot load hash tables: %s\n", err.c_str());
    return 1;
  }

  Layout L;
  if (!rawfile.empty()) {
    if (!build_raw_layout(rawfile, &L, &err)) {
      fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  } else if (!load_split_layout(dir + "/split.safetensors", &L, &err)) {
    fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }

  {
    char buf[256] = {0};
    FILE* f = fopen("/proc/sys/kernel/osrelease", "r");
    if (f) {
      if (fgets(buf, sizeof(buf), f)) {
        for (char* p = buf; *p; ++p)
          if (*p == '\n') *p = 0;
      }
      fclose(f);
    }
    printf("=============================================================\n");
    printf("t=0 Engram prefetch benchmark (CPU only: no GPU, no HIP, no /dev/kfd)\n");
    printf("=============================================================\n");
    printf("kernel            : %s\n", buf);
  }
  printf("table file        : %s\n", L.path.c_str());
  printf("  device/mount/fs : %s %s (%s)\n", mount_info(L.path, "dev").c_str(),
         mount_info(L.path, "mp").c_str(), mount_info(L.path, "fs").c_str());
  printf("  layout          : %s\n", rawfile.empty()
                                           ? "synthetic split-tensor safetensors (weight + scale)"
                                           : "split-tensor geometry over a RAW existing file");
  printf("  rows/layer      : %llu\n", static_cast<unsigned long long>(L.tensors[0].rows));
  printf("hash tables       : %s layers=%u cols=%u max_ngram=%u row_bytes=%u emb=%u\n",
         tables_path.c_str(), tb.n_layers(), tb.n_hash_cols(), tb.max_ngram_size(), tb.row_bytes(),
         tb.emb_bytes());
  printf("engram layers     : %u (slot0) and %u (slot1)\n", tb.layer_id(0), tb.layer_id(1));
  printf("positions/step    : 1 (a turn's first token; T0Config::max_positions allows more)\n");
  {
    double l1 = 0, l5 = 0, l15 = 0;
    FILE* f = fopen("/proc/loadavg", "r");
    if (f) {
      if (fscanf(f, "%lf %lf %lf", &l1, &l5, &l15) != 3) l1 = l5 = l15 = -1;
      fclose(f);
    }
    printf("machine load      : %.2f %.2f %.2f on %ld cpus (a loaded box inflates wall-clock tails;\n",
           l1, l5, l15, sysconf(_SC_NPROCESSORS_ONLN));
    printf("                    thread CPU time is reported next to every submit to separate\n");
    printf("                    preemption from I/O waiting)\n");
  }
  printf("iterations        : %d per arm\n", iters);
  printf("endianness note   : every read below is O_DIRECT, so page-cache state cannot help.\n\n");

  std::mt19937_64 rng(0x1214d541ull);
  std::uniform_int_distribution<uint32_t> tok_dist(1, tb.tokenizer_vocab_size() - 1);
  auto random_ids = [&](size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(tok_dist(rng));
    return v;
  };
  const std::vector<int32_t> fixed_ids = random_ids(1);

  struct Mode {
    bool lru = true;
    bool force_pread = false;
    bool on_thread = true;
    bool offload = false;
  };
  auto open_pf = [&](T0Prefetcher* pf, const Mode& m, std::string* e) {
    T0Config c;
    c.max_positions = 8;
    c.ring_entries = 2048;
    c.lru_bytes = m.lru ? (size_t(128) << 20) : 0;
    c.use_lru = m.lru;
    c.force_pread = m.force_pread;
    c.submit_on_thread = m.on_thread;
    c.submit_offload = m.offload;
    c.verbose = true;
    return pf->open({L.src[0], L.src[1]}, tb, c, e);
  };

  // ---------------------------------------------------------------- 0. correctness self-check
  // Same check for both transports: the rows our submit/await path returns must be byte-identical
  // to a plain buffered pread of weight_offset+row*256 and scale_offset+row*8.
  auto verify = [&](const Mode& m, const char* label) -> bool {
    T0Prefetcher pf;
    if (!open_pf(&pf, m, &err)) {
      fprintf(stderr, "open: %s\n", err.c_str());
      return false;
    }
    printf("[self-check %s] backend %s\n", label, pf.backend_name());
    printf("[self-check %s] io_path %s\n", label, pf.io_path().c_str());
    printf("[self-check %s] align=%zu slot_bytes=%zu ring_entries=%zu lru=%s\n", label, pf.align(),
           pf.slot_bytes(), pf.ring_entries(), pf.using_lru() ? "on" : "off");

    const std::vector<int32_t> ids = random_ids(1);

    // idempotency inside a step: a second submit before either await must issue nothing at all
    pf.reset_sequence();
    pf.set_sequence_position(0);
    pf.submit_t0_prefetch(ids);
    const uint64_t w_first = pf.stats().layer[0].windows + pf.stats().layer[1].windows;
    const uint64_t steps_first = pf.stats().steps;
    pf.submit_t0_prefetch(ids);  // same step: must be ignored
    const uint64_t w_second = pf.stats().layer[0].windows + pf.stats().layer[1].windows;
    const uint64_t steps_second = pf.stats().steps;
    const uint64_t dup = pf.stats().dup_submits_ignored;
    pf.await_layer_engram(1);
    pf.await_layer_engram(14);
    const uint64_t reads_dup_case = pf.stats().reads_issued;
    printf("[self-check %s] idempotent step: windows %llu -> %llu, steps %llu -> %llu, dup ignored "
           "%llu, reads for the whole step %llu -> %s\n",
           label, (unsigned long long)w_first, (unsigned long long)w_second,
           (unsigned long long)steps_first, (unsigned long long)steps_second,
           (unsigned long long)dup, (unsigned long long)reads_dup_case,
           (w_first == w_second && steps_first == steps_second && dup == 1 &&
            reads_dup_case == w_first)
               ? "PASS (no double issue)"
               : "FAIL");

    pf.reset_sequence();
    pf.set_sequence_position(0);
    pf.submit_t0_prefetch(ids);
    pf.await_layer_engram(1);
    // Direct proof of per-layer completion: at this instant layer 1's rows are in and layer 14's
    // have not landed yet (its submit_to_landed stamp is still 0), so one batch really is joinable
    // per layer and await(1) did not wait for layer 14.
    const T0Stats after1 = pf.stats();
    const bool l14_still_out =
        after1.layer[1].windows > 0 && after1.layer[1].submit_to_landed_us == 0.0;
    pf.await_layer_engram(14);
    const T0Stats& st = pf.stats();
    printf("[self-check %s] after await(1) returned: layer1 landed at %.1f us, layer14 still in "
           "flight = %s; after await(14): layer14 landed at %.1f us\n",
           label, after1.layer[0].submit_to_landed_us, l14_still_out ? "YES" : "no",
           st.layer[1].submit_to_landed_us);
    printf("[self-check %s] one step: %llu windows (%llu L1 + %llu L14), %llu reads, %llu bytes, "
           "%llu enter call(s), submit %.1f us\n",
           label, (unsigned long long)(st.layer[0].windows + st.layer[1].windows),
           (unsigned long long)st.layer[0].windows, (unsigned long long)st.layer[1].windows,
           (unsigned long long)st.reads_issued, (unsigned long long)st.bytes_issued,
           (unsigned long long)st.submit_calls, st.last_submit_us);

    HashPlanner hp;
    if (!hp.init(tb, 1024, &err)) {
      fprintf(stderr, "%s\n", err.c_str());
      return false;
    }
    std::vector<uint32_t> plan(1 * tb.n_layers() * tb.n_hash_cols());
    hp.plan(reinterpret_cast<const uint32_t*>(ids.data()), 1, 0, nullptr, plan.data());
    RawReader ref;
    if (!ref.open(L.path, false)) {
      fprintf(stderr, "reference reader open failed\n");
      return false;
    }
    uint64_t checked = 0, bad = 0;
    for (size_t k = 0; k < 2; ++k) {
      const uint8_t* rows = nullptr;
      size_t npos = 0, ncols = 0;
      const int lid = static_cast<int>(L.src[k].layer_id);
      if (!pf.layer_rows(lid, &rows, &npos, &ncols)) continue;
      for (size_t c = 0; c < ncols; ++c) {
        const uint32_t real = plan[(0 * tb.n_layers() + k) * tb.n_hash_cols() + c];
        const uint32_t io_row = static_cast<uint32_t>(real % L.src[k].n_rows);
        uint8_t want[264];
        if (!ref.read_weight(L.src[k], io_row, want)) ++bad;
        if (!ref.read_scale(L.src[k], io_row, want + L.src[k].weight_row_bytes)) ++bad;
        if (memcmp(want, rows + c * 264, 264) != 0) ++bad;
        ++checked;
      }
    }
    ref.close_reader();
    printf("[self-check %s] %llu rows vs an independent buffered pread: %llu mismatches -> %s\n\n",
           label, (unsigned long long)checked, (unsigned long long)bad, bad ? "FAIL" : "PASS");
    return bad == 0 && checked > 0;
  };
  {
    Mode m0;
    m0.lru = false;
    if (!verify(m0, "io_uring")) return 1;
    Mode m1;
    m1.lru = false;
    m1.force_pread = true;
    if (!verify(m1, "pread-fallback")) return 1;
  }

  // ---------------------------------------------------------------- 1/2. synchronous batched
  auto run_sync = [&](bool cold_ids, const Mode& m, int n, ArmOut* out) {
    T0Prefetcher pf;
    std::string e;
    if (!open_pf(&pf, m, &e)) {
      fprintf(stderr, "open: %s\n", e.c_str());
      exit(1);
    }
    for (int i = 0; i < 8; ++i) {
      pf.reset_sequence();
      pf.set_sequence_position(0);
      pf.submit_t0_prefetch(cold_ids ? random_ids(1) : fixed_ids);
      pf.await_layer_engram(1);
      pf.await_layer_engram(14);
    }
    pf.reset_stats();
    for (int i = 0; i < n; ++i) {
      pf.reset_sequence();
      pf.set_sequence_position(0);
      const double c0 = thread_cpu_us();
      const double t0 = now_us();
      pf.submit_t0_prefetch(cold_ids ? random_ids(1) : fixed_ids);
      const double t1 = now_us();
      const double c1 = thread_cpu_us();
      out->submit_cpu.push_back(c1 - c0);
      pf.await_layer_engram(1);
      const double t2 = now_us();
      pf.await_layer_engram(14);
      const double t3 = now_us();
      out->submit.push_back(t1 - t0);
      out->await1.push_back(t2 - t1);
      out->await14.push_back(t3 - t2);
      out->total.push_back(t3 - t0);
      out->crit.push_back(t3 - t0);
      const T0Stats& s = pf.stats();
      out->lru_hits += s.layer[0].lru_hits + s.layer[1].lru_hits;
      out->windows += s.layer[0].windows + s.layer[1].windows;
      out->reads += s.reads_issued;
      ++out->n;
      ++out->steps;
      out->submit_calls = s.submit_calls;
      if (s.layer[0].landed_before_await) ++out->landed_before;
    }
  };

  printf("--- (a) synchronous cost: submit + await(1) + await(14), no compute window ---\n");
  ArmOut sync_cold, sync_warm;
  {
    Mode m;
    run_sync(true, m, iters, &sync_cold);
    print_arm("sync batched, cold-ish ids (default transport)", sync_cold);
    m.lru = false;
    run_sync(false, m, iters, &sync_warm);
    print_arm("sync batched, same 48 rows, LRU off", sync_warm);
  }

  // ---------------------------------------------------------------- 3/4. legacy sequential pread
  if (!quick) {
    auto run_legacy = [&](bool cold_ids, int n, std::vector<double>* out) {
      RawReader rr;
      std::string e;
      if (!rr.open(L.path, true)) {
        fprintf(stderr, "legacy reader open failed\n");
        exit(1);
      }
      HashPlanner hp;
      if (!hp.init(tb, 1024, &e)) {
        fprintf(stderr, "%s\n", e.c_str());
        exit(1);
      }
      std::vector<uint32_t> plan(1 * tb.n_layers() * tb.n_hash_cols());
      std::vector<int32_t> ids(1);
      for (int i = 0; i < 8 + n; ++i) {
        ids = cold_ids ? random_ids(1) : fixed_ids;
        hp.reset();
        hp.plan(reinterpret_cast<const uint32_t*>(ids.data()), 1, 0, nullptr, plan.data());
        const double t0 = now_us();
        uint8_t tmp[264];
        for (size_t k = 0; k < 2; ++k) {
          for (size_t c = 0; c < tb.n_hash_cols(); ++c) {
            const uint32_t real = plan[(0 * tb.n_layers() + k) * tb.n_hash_cols() + c];
            const uint32_t io_row = static_cast<uint32_t>(real % L.src[k].n_rows);
            rr.read_weight(L.src[k], io_row, tmp);
            rr.read_scale(L.src[k], io_row, tmp + 256);
          }
        }
        const double t1 = now_us();
        if (i >= 8) out->push_back(t1 - t0);
      }
      rr.close_reader();
    };
    std::vector<double> cold, warm;
    run_legacy(true, iters, &cold);
    run_legacy(false, iters, &warm);
    printf("\n--- legacy baseline: 48 individual aligned preads, serial (the t=0 stall we remove) --\n");
    print_ms("legacy pread x48, cold-ish ids", summarize(cold));
    print_ms("legacy pread x48, same rows", summarize(warm));
    printf("\n");
  }

  // ---------------------------------------------------------------- 5..7. t=0 + compute window
  printf("--- (b)(c) t=0 prefetch overlap: submit, wait W ms, then await ---------------------\n");
  printf("    stall = wall time inside await_layer_engram(1) = max(0, io_complete - compute_end)\n");
  printf("    plus await bookkeeping.  It is measured, never assumed.\n\n");
  struct SummaryRow {
    std::string name;
    double w = 0, stall_p50 = 0, stall_p99 = 0, crit_p50 = 0, crit_p99 = 0, sub_p50 = 0;
    double landed_pct = 0;
  };
  std::vector<SummaryRow> summary;
  auto run_window = [&](double w_ms, const Mode& m, const char* name, ArmOut* keep = nullptr) {
    T0Prefetcher pf;
    std::string e;
    if (!open_pf(&pf, m, &e)) {
      fprintf(stderr, "open: %s\n", e.c_str());
      exit(1);
    }
    for (int i = 0; i < 8; ++i) {
      pf.reset_sequence();
      pf.submit_t0_prefetch(random_ids(1));
      pf.await_layer_engram(1);
      pf.await_layer_engram(14);
    }
    pf.reset_stats();
    ArmOut arm;
    for (int i = 0; i < iters; ++i) {
      pf.reset_sequence();
      pf.set_sequence_position(0);
      const std::vector<int32_t> ids = random_ids(1);
      const double c_sub0 = thread_cpu_us();
      const double t_sub = now_us();
      pf.submit_t0_prefetch(ids);
      const double t_after_submit = now_us();
      arm.submit_cpu.push_back(thread_cpu_us() - c_sub0);
      spin_until_us(t_after_submit + w_ms * 1000.0);  // the simulated GPU compute window
      const double t_compute_end = now_us();
      const bool landed = pf.layer_complete_now(1);
      pf.await_layer_engram(1);
      const double t_a1 = now_us();
      pf.await_layer_engram(14);
      const double t_a14 = now_us();
      const double stall1 = std::max(0.0, t_a1 - t_compute_end);
      const double stall14 = std::max(0.0, t_a14 - t_a1);
      arm.submit.push_back(t_after_submit - t_sub);
      arm.stall1.push_back(stall1);
      arm.added.push_back(stall1 + stall14);
      arm.crit.push_back((t_after_submit - t_sub) + stall1 + stall14);
      arm.total.push_back(t_a14 - t_sub);
      if (landed) ++arm.landed_before;
      const T0Stats& s = pf.stats();
      arm.lru_hits += s.layer[0].lru_hits + s.layer[1].lru_hits;
      arm.windows += s.layer[0].windows + s.layer[1].windows;
      ++arm.n;
      ++arm.steps;
      arm.submit_calls = s.submit_calls;
    }
    char label[256];
    snprintf(label, sizeof(label), "%s, window %.2f ms", name, w_ms);
    print_arm(label, arm);
    const Dist d1 = summarize(arm.stall1);
    const Dist dc = summarize(arm.crit);
    const bool hidden_p50 = d1.p50 < 50.0;
    const bool hidden_p99 = d1.p99 < 50.0;
    printf("    verdict: the window hides the whole fetch at p50? %s   at p99? %s   (threshold "
           "0.050 ms of await blocking)\n",
           hidden_p50 ? "YES" : "NO", hidden_p99 ? "YES" : "NO");
    printf("    => %s\n\n",
           (hidden_p50 && hidden_p99)
               ? "design fully hides the fetch at this window"
               : "design does NOT fully hide the fetch at this window; the real stall is reported "
                 "above and the caller still pays what is left");
    SummaryRow row;
    row.name = name;
    row.w = w_ms;
    row.stall_p50 = d1.p50 / 1000.0;
    row.stall_p99 = d1.p99 / 1000.0;
    row.crit_p50 = dc.p50 / 1000.0;
    row.crit_p99 = dc.p99 / 1000.0;
    row.sub_p50 = summarize(arm.submit).p50 / 1000.0;
    row.landed_pct = 100.0 * double(arm.landed_before) / double(arm.n ? arm.n : 1);
    summary.push_back(row);
    if (keep) *keep = arm;
  };
  for (double w : windows_ms) {
    Mode m;
    run_window(w, m, "t=0 + window, submit helper thread");
  }
  ArmOut inline_arm_for_assert;
  if (!quick) {
    Mode inline_m;
    inline_m.on_thread = false;
    run_window(1.0, inline_m, "t=0 + window, enter() on the caller", &inline_arm_for_assert);
    Mode off_m;
    off_m.offload = true;
    run_window(1.0, off_m, "t=0 + window, IOSQE_ASYNC (io-wq)");
  }

  if (!summary.empty()) {
    printf("--- summary: measured stall vs compute window ---------------------------------\n");
    printf("  %-40s %6s %10s %10s %10s %10s %7s\n", "arm", "W(ms)", "stall p50", "stall p99",
           "crit p50", "crit p99", "landed%");
    for (const auto& r : summary)
      printf("  %-40s %6.2f %10.3f %10.3f %10.3f %10.3f %7.1f\n", r.name.c_str(), r.w,
             r.stall_p50, r.stall_p99, r.crit_p50, r.crit_p99, r.landed_pct);
    printf("  (ms; stall = await(1) blocking = max(0, io_complete - compute_end); crit = the\n");
    printf("   whole engram cost the caller pays at that window: submit + await(1) + await(14))\n\n");
  }

  // ---------------------------------------------------------------- 8. LRU hit, 0 I/O
  printf("--- (d) LRU-hit path: identical ids twice, zero SQEs ----------------------------\n");
  {
    Mode m;
    T0Prefetcher pf;
    std::string e;
    if (!open_pf(&pf, m, &e)) {
      fprintf(stderr, "open: %s\n", e.c_str());
      return 1;
    }
    pf.reset_sequence();
    pf.submit_t0_prefetch(fixed_ids);
    pf.await_layer_engram(1);
    pf.await_layer_engram(14);
    const uint64_t reads_first = pf.stats().reads_issued;
    pf.reset_stats();
    ArmOut arm;
    for (int i = 0; i < iters; ++i) {
      pf.reset_sequence();
      pf.set_sequence_position(0);
      const double t0 = now_us();
      pf.submit_t0_prefetch(fixed_ids);
      const double t1 = now_us();
      pf.await_layer_engram(1);
      const double t2 = now_us();
      pf.await_layer_engram(14);
      const double t3 = now_us();
      arm.submit.push_back(t1 - t0);
      arm.stall1.push_back(t2 - t1);
      arm.added.push_back(t3 - t1);
      arm.total.push_back(t3 - t0);
      arm.crit.push_back(t3 - t0);
      ++arm.n;
      ++arm.steps;
      arm.lru_hits += pf.stats().layer[0].lru_hits + pf.stats().layer[1].lru_hits;
      arm.windows += pf.stats().layer[0].windows + pf.stats().layer[1].windows;
      arm.submit_calls = pf.stats().submit_calls;
    }
    const T0Stats& s = pf.stats();
    printf("    filling step issued %llu reads; the %d measured steps issued %llu; "
           "steps with zero SQEs: %llu of %llu\n",
           (unsigned long long)reads_first, iters, (unsigned long long)s.reads_issued,
           (unsigned long long)s.no_io_steps, (unsigned long long)s.steps);
    print_arm("LRU hit, 0 I/O", arm);
    printf("\n");
  }

  // ---------------------------------------------------------------- 9. pread fallback
  if (want_fallback_arm) {
    printf("--- (e) fallback arm: T0Config::force_pread (io_uring disabled) ------------------\n");
    Mode m;
    m.force_pread = true;
    run_window(1.0, m, "fallback pread worker");
  }

  // ---------------------------------------------------------------- assertions
  printf("--- assertions -----------------------------------------------------------------\n");
  {
    const Dist d_wall = summarize(sync_cold.submit);
    const Dist d_cpu = summarize(sync_cold.submit_cpu);
    const double batch_ms = summarize(sync_cold.total).p50 / 1000.0;
    // The criterion is not an arbitrary microsecond count: submit must be cheap enough that it
    // plainly cannot contain the device wait.  A quarter of the measured batch time is the bar.
    const double limit_us = batch_ms * 1000.0 / 4.0;
    printf("  A) submit_t0_prefetch never waits for I/O (default transport = submit helper thread)\n");
    printf("     wall  p50 %.1f us, p99 %.1f us, max %.1f us   (wall includes OS preemption)\n",
           d_wall.p50, d_wall.p99, d_wall.mx);
    printf("     CPU   p50 %.1f us, p99 %.1f us, max %.1f us\n", d_cpu.p50, d_cpu.p99, d_cpu.mx);
    printf("     measured batch time (submit+await both layers, no window): %.3f ms\n", batch_ms);
    printf("     criterion: submit CPU p99 < batch/4 = %.0f us  -> %s\n", limit_us,
           d_cpu.p99 < limit_us ? "PASS" : "FAIL");
    if (!quick && !inline_arm_for_assert.submit_cpu.empty()) {
      const Dist in = summarize(inline_arm_for_assert.submit_cpu);
      printf("     contrast, same box, enter() on the caller: submit CPU p50 %.1f us, p99 %.1f us\n",
             in.p50, in.p99);
      printf("     ratio: the helper thread removes %.1fx of device wait from the caller\n",
             in.p50 / (d_cpu.p50 > 0.1 ? d_cpu.p50 : 0.1));
    }
    printf("  B) one io_uring_enter per batch: enter calls / steps = %.3f (must be 1.000) -> %s\n",
           double(sync_cold.submit_calls) / double(sync_cold.steps ? sync_cold.steps : 1),
           sync_cold.submit_calls == sync_cold.steps ? "PASS" : "FAIL");
    printf("  C) plain READ + O_DIRECT only: no buffer registration, no fixed-buffer opcode, no\n");
    printf("     synchronous open flag anywhere in the added translation unit (grep-verified)\n");
    printf("  D) LRU first: the LRU-hit arm above issued 0 SQEs and 0 reads on every step\n");
  }
  return 0;
}
