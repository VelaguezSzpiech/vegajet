// core/engram_dma.cpp -- double-buffered pinned H2D DMA pump (see core/engram_dma.hpp).
#include "core/engram_dma.hpp"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#if !defined(VEGAJET_CPU_ONLY)
#include "core/kfd_device.hpp"
#endif

namespace vegajet::vmengine {
namespace {

double mono_us() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

}  // namespace

struct EngramDmaPump::Impl {
  struct Slot {
    uint8_t* host = nullptr;
    uint64_t gpu_va = 0;
    void* ctx = nullptr;
  };
  struct Job {
    int id = 0;
    size_t slot = 0;
    uint32_t bytes = 0;
    std::vector<std::pair<uint32_t, uint64_t>> dsts;
    bool done = false;
    bool ok = true;
    std::string err;
    bool slot_busy = false;
  };

  size_t slots = 0, slot_bytes = 0;
  std::vector<Slot> stage;
  Alloc alloc;
  Free free_fn;
  Sink sink;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<Job*> queue;
  std::vector<std::unique_ptr<Job>> jobs;
  std::vector<Job*> slot_owner;  // job currently using a staging slot (nullptr = free)
  std::thread worker;
  bool stop = false;
  bool failed = false;
  std::string err;
  int next_id = 1;
  EngramDmaStats stats;

  void worker_main();
  void finish_slot(Job* j);
};

void EngramDmaPump::Impl::finish_slot(Job* j) {
  if (j && j->slot < slot_owner.size() && slot_owner[j->slot] == j) slot_owner[j->slot] = nullptr;
}

void EngramDmaPump::Impl::worker_main() {
  for (;;) {
    Job* job = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return stop || !queue.empty(); });
      if (stop && queue.empty()) return;
      job = queue.front();
      queue.pop_front();
    }
    const Slot& s = stage[job->slot];
    bool ok = true;
    std::string why;
    for (const auto& d : job->dsts) {
      if (!ok) break;
      if (!sink || !sink(d.first, d.second, s.host, s.gpu_va, job->bytes, &why)) {
        ok = false;
        if (why.empty()) why = "engram DMA sink failed";
        break;
      }
    }
    const auto t0 = mono_us();
    (void)t0;
    {
      std::lock_guard<std::mutex> lk(mu);
      job->ok = ok;
      job->err = ok ? std::string() : why;
      job->done = true;
      if (ok) {
        stats.copies += job->dsts.size();
        stats.bytes += static_cast<uint64_t>(job->bytes) * job->dsts.size();
      } else {
        if (!failed) {
          failed = true;
          err = why;
        }
        ++stats.errors;
      }
      finish_slot(job);
    }
    cv.notify_all();
  }
}

EngramDmaPump::EngramDmaPump(size_t slots, size_t slot_bytes, Alloc alloc_fn, Free free_fn)
    : p_(new Impl()) {
  Impl& I = *p_;
  I.slots = slots < 2 ? 2 : slots;
  I.slot_bytes = slot_bytes;
  I.alloc = std::move(alloc_fn);
  I.free_fn = std::move(free_fn);
  I.stage.resize(I.slots);
  I.slot_owner.assign(I.slots, nullptr);
  bool ok = true;
  for (size_t i = 0; i < I.slots; ++i) {
    auto& s = I.stage[i];
    if (I.alloc) {
      void* host = nullptr;
      uint64_t va = 0;
      void* ctx = nullptr;
      if (!I.alloc(I.slot_bytes, &host, &va, &ctx) || !host) {
        ok = false;
        break;
      }
      s.host = static_cast<uint8_t*>(host);
      s.gpu_va = va;
      s.ctx = ctx;
    } else {
      void* p = nullptr;
      if (posix_memalign(&p, 4096, I.slot_bytes) != 0 || !p) {
        ok = false;
        break;
      }
      s.host = static_cast<uint8_t*>(p);
      s.gpu_va = 0;
      s.ctx = nullptr;
    }
  }
  if (!ok) {
    I.failed = true;
    I.err = "EngramDmaPump: staging allocation failed";
    for (size_t i = 0; i < I.slots; ++i) {
      if (I.stage[i].host && I.alloc && I.free_fn && I.stage[i].ctx) I.free_fn(I.stage[i].ctx);
      else if (I.stage[i].host) std::free(I.stage[i].host);
      I.stage[i].host = nullptr;
    }
    return;
  }
  I.worker = std::thread([&I] { I.worker_main(); });
}

EngramDmaPump::~EngramDmaPump() {
  if (!p_) return;
  Impl& I = *p_;
  {
    std::lock_guard<std::mutex> lk(I.mu);
    I.stop = true;
  }
  I.cv.notify_all();
  if (I.worker.joinable()) I.worker.join();
  for (auto& s : I.stage) {
    if (!s.host) continue;
    if (I.alloc && I.free_fn && s.ctx) I.free_fn(s.ctx);
    else std::free(s.host);
    s.host = nullptr;
  }
  p_.reset();
}

void EngramDmaPump::set_sink(Sink sink) {
  // The sink is installed before the first enqueue_copy in production; guard with the job mutex so
  // a concurrent worker cannot read a half-written std::function.
  std::lock_guard<std::mutex> lk(p_->mu);
  p_->sink = std::move(sink);
}
size_t EngramDmaPump::slot_bytes() const { return p_->slot_bytes; }
size_t EngramDmaPump::slots() const { return p_->slots; }
bool EngramDmaPump::failed() const {
  std::lock_guard<std::mutex> lk(p_->mu);
  return p_->failed;
}
const std::string& EngramDmaPump::error() const { return p_->err; }

int EngramDmaPump::enqueue_copy(const std::vector<std::pair<uint32_t, uint64_t>>& dsts, const void* src,
                                size_t bytes, std::string* why) {
  Impl& I = *p_;
  if (!src || bytes == 0 || bytes > I.slot_bytes || dsts.empty()) {
    if (why) *why = "EngramDmaPump: invalid source/destination/bytes";
    return -1;
  }
  if (!I.sink) {
    if (why) *why = "EngramDmaPump: no sink armed";
    return -1;
  }
  std::unique_lock<std::mutex> lk(I.mu);
  if (I.failed) {
    if (why) *why = I.err;
    return -1;
  }
  // Pick the next slot; if its previous job is still running wait for it (double buffering lets
  // the caller overlap one running copy with one staging fill, and only blocks on the third).
  size_t pick = I.slots;
  for (size_t tries = 0; tries < I.slots && pick == I.slots; ++tries) {
    const size_t idx = static_cast<size_t>(I.next_id + static_cast<int>(tries)) % I.slots;
    if (I.slot_owner[idx] == nullptr) pick = idx;
  }
  if (pick == I.slots) {
    // Both slots busy: wait for the oldest job to finish, then take its slot.
    pick = static_cast<size_t>(I.next_id) % I.slots;
    I.cv.wait(lk, [&] { return I.slot_owner[pick] == nullptr || I.stop; });
    if (I.slot_owner[pick] != nullptr) {
      if (why) *why = "EngramDmaPump: stopped";
      return -1;
    }
  }
  // Bound the completed-job record list: keep recent ids for ready()/wait(), never grow per step.
  while (I.jobs.size() > 512 && I.jobs.front()->done) I.jobs.erase(I.jobs.begin());
  auto job = std::make_unique<Impl::Job>();
  job->id = I.next_id++;
  job->slot = pick;
  job->bytes = static_cast<uint32_t>(bytes);
  job->dsts = dsts;
  job->slot_busy = true;
  std::memcpy(I.stage[pick].host, src, bytes);
  Impl::Job* jp = job.get();
  I.jobs.push_back(std::move(job));
  I.slot_owner[pick] = jp;
  I.queue.push_back(jp);
  ++I.stats.jobs;
  lk.unlock();
  I.cv.notify_all();
  return jp->id;
}

bool EngramDmaPump::ready(int job) const {
  if (job <= 0) return false;
  Impl& I = *p_;
  std::lock_guard<std::mutex> lk(I.mu);
  for (const auto& j : I.jobs)
    if (j->id == job) return j->done;
  return false;
}

bool EngramDmaPump::wait(int job, std::string* why) {
  if (job <= 0) {
    if (why) *why = "EngramDmaPump: invalid job";
    return false;
  }
  Impl& I = *p_;
  const double t0 = mono_us();
  std::unique_lock<std::mutex> lk(I.mu);
  auto it = I.jobs.begin();
  while (it != I.jobs.end() && (*it)->id != job) ++it;
  if (it == I.jobs.end()) {
    if (why) *why = "EngramDmaPump: unknown job";
    return false;
  }
  Impl::Job* j = it->get();
  I.cv.wait(lk, [&] { return j->done; });
  I.stats.wait_us += mono_us() - t0;
  const bool ok = j->ok;
  const std::string jerr = j->err;
  // Recycle completed job records once no longer referenced (jobs are ids, never reused).
  lk.unlock();
  if (!ok && why) *why = jerr;
  return ok;
}

EngramDmaStats EngramDmaPump::stats() const {
  std::lock_guard<std::mutex> lk(p_->mu);
  return p_->stats;
}

std::unique_ptr<EngramDmaPump> make_kfd_engram_dma_pump(kfd::Device* dev, size_t slots, size_t slot_bytes,
                                                         std::string* why) {
#if defined(VEGAJET_CPU_ONLY)
  (void)dev;
  (void)slots;
  (void)slot_bytes;
  if (why) *why = "CPU-only build has no SDMA device";
  return nullptr;
#else
  if (!dev) {
    if (why) *why = "no KFD device";
    return nullptr;
  }
  struct PinnedSet {
    std::vector<kfd::KfdBuffer> bufs;
  };
  auto alloc = [dev](size_t bytes, void** host, uint64_t* gpu_va, void** ctx) -> bool {
    auto* set = new PinnedSet();
    // One userptr BO per slot mapped to all GPUs: each rank's SDMA reads its local mapping at the
    // same VA, so the host fills the payload once.
    kfd::KfdBuffer b;
    if (!dev->alloc_userptr_pinned(bytes, b, /*map_all_gpus=*/true)) {
      delete set;
      return false;
    }
    set->bufs.push_back(b);
    *host = b.host_ptr;
    *gpu_va = b.va;
    *ctx = set;
    return true;
  };
  auto free_fn = [dev](void* ctx) {
    auto* set = static_cast<PinnedSet*>(ctx);
    if (!set) return;
    for (auto& b : set->bufs) (void)dev->release_buffer(b);
    delete set;
  };
  auto pump = std::make_unique<EngramDmaPump>(slots, slot_bytes, alloc, free_fn);
  pump->set_sink([dev](uint32_t rank, uint64_t dst_va, const void* src_host, uint64_t src_gpu_va, size_t bytes,
                       std::string* err) -> bool {
    std::string e;
    if (src_gpu_va != 0) {
      if (dev->sdma_copy(rank, dst_va, src_gpu_va, bytes, nullptr, nullptr, &e)) return true;
    } else if (dev->sdma_upload(rank, dst_va, src_host, bytes, &e)) {
      return true;
    }
    if (err) *err = "SDMA engram upload: " + e;
    return false;
  });
  if (pump->failed()) {
    if (why) *why = pump->error();
    return nullptr;
  }
  return pump;
#endif
}

}  // namespace vegajet::vmengine
