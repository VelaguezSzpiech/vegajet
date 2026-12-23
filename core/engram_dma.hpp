// core/engram_dma.hpp -- double-buffered pinned H2D DMA pump for Engram layer rows.
//
// The optional deep-prefetch path (VJ_DS41_ENGRAM_DEEP_PREFETCH=1) streams raw or decoded Engram
// rows to every TP rank.  Doing that with one synchronous kfd_memcpy_u32 dispatch per (token,
// layer, rank) serialises PCIe behind the AQL compute queue.  This pump owns two (configurable)
// pinned staging slots and one worker thread:
//
//   enqueue_copy(dsts, src, bytes)   copies `src` into the next free pinned slot (host side) and
//                                    hands the job to the worker thread;
//   worker                           runs the injected Sink for every (rank, va) destination
//                                    (KFD: SDMA COPY_LINEAR from the pinned BO VA, which executes
//                                    on the SDMA engine independently of the AQL compute queue);
//   wait(job)                        joins that job; the caller overlaps the copy with the GPU
//                                    prefix range it already submitted.
//
// Slots are double-buffered: while slot A is being read by the DMA engine, the host fills slot B
// for the next layer/ticket.  The Sink seam lets CPU tests prove slot reuse, ordering, overlap and
// bit-exact payloads without touching a device node.
#ifndef VEGAJET_ENGRAM_DMA_HPP
#define VEGAJET_ENGRAM_DMA_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::kfd {
class Device;
}

namespace vegajet::vmengine {

struct EngramDmaStats {
  uint64_t jobs = 0;
  uint64_t copies = 0;
  uint64_t bytes = 0;
  uint64_t errors = 0;
  double wait_us = 0;
};

class EngramDmaPump {
 public:
  // Sink: move `bytes` to dst_va on rank.  src_host is the staging slot host pointer; src_gpu_va is
  // the DMA-capable device VA of the same bytes when a pinned allocator is armed, else 0.
  using Sink = std::function<bool(uint32_t rank, uint64_t dst_va, const void* src_host, uint64_t src_gpu_va,
                                  size_t bytes, std::string* why)>;
  // Allocator for one staging slot (`bytes`).  On success sets host pointer, device VA and ctx.
  using Alloc = std::function<bool(size_t bytes, void** host, uint64_t* gpu_va, void** ctx)>;
  using Free = std::function<void(void* ctx)>;

  EngramDmaPump(size_t slots, size_t slot_bytes, Alloc alloc = {}, Free free_fn = {});
  ~EngramDmaPump();
  EngramDmaPump(const EngramDmaPump&) = delete;
  EngramDmaPump& operator=(const EngramDmaPump&) = delete;

  void set_sink(Sink sink);
  size_t slot_bytes() const;
  size_t slots() const;
  bool failed() const;
  const std::string& error() const;

  // Returns a job id >= 0, or -1 when `bytes` exceeds the slot capacity / no staging memory / the
  // pump already latched a failure.  Copies `src` into the next slot before returning.
  int enqueue_copy(const std::vector<std::pair<uint32_t, uint64_t>>& dsts, const void* src, size_t bytes,
                   std::string* why);
  // Blocks until the job completed.  Returns false on any copy error (latched; later calls fail).
  bool wait(int job, std::string* why);
  // Non-blocking completion check (does not consume the error).
  bool ready(int job) const;
  EngramDmaStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// Builds a pump whose staging slots are pinned userptr BOs mapped to all GPUs, with the Sink
// driving Device::sdma_copy from the pinned VA (SDMA v4.0 COPY_LINEAR).  Returns nullptr when the
// device is null or no SDMA-capable pinned staging can be created; `why` explains the refusal.
std::unique_ptr<EngramDmaPump> make_kfd_engram_dma_pump(kfd::Device* dev, size_t slots = 2,
                                                         size_t slot_bytes = 512u * 1024u,
                                                         std::string* why = nullptr);

}  // namespace vegajet::vmengine

#endif  // VEGAJET_ENGRAM_DMA_HPP
