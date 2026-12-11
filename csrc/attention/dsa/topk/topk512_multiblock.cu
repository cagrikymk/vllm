// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
#include <cstdint>

#include "ops.h"
#include "torch_utils.h"

#ifdef USE_ROCM
#include <hip/hip_runtime.h>
// Multi-workgroup sampled-threshold top-512 for few long rows (gfx950).
//
// A row is spread over P workgroups (P x 4 waves) in one launch. Every
// workgroup derives the same threshold T from the same sample of the row:
// 256 x g single logits strided over the row (g = 1 to 32 with its length),
// in 256 groups of g far-apart ones; T is the q-th largest group maximum, q a few standard deviations
// above the expected count of groups holding a top-512 logit. Each wave
// writes the (key, column) pairs of its columns at or above T to its own
// sub-region and publishes their count; workgroup 0 of the row (the merger)
// waits for every count, gathers the sub-regions and takes the exact top 512
// of the union. A wave's columns are 64-column units dealt round-robin over
// the row's waves, so a hot window of recent columns spreads over many
// sub-regions.
//
// Exact for any T: if the union holds at least 512 keys, every key left out
// is below T and so below the union's 512th. If it holds fewer, or a sub-
// region or the merge buffer overflows, the merger selects from the whole
// row instead (slow, rare). Ties at the cut take any of the tied columns;
// keys equal to T are capped per wave so a mass of equal keys does not flood
// the merge.
//
// Hand-off without fences or tickets: device-scope (SC1) stores and loads
// tagged with the row's call epoch. A count word {max key, epoch, count} is
// current when its epoch matches; an entry {key, column, tag} when its tag
// matches; the merger reloads what is not current yet. It clears the words
// and entries it consumed, so a slot holds either 0 or this call's data, and
// bumps the epoch for the next call. Only the merger spins, on producers
// that need nothing from it, so any grid size is deadlock-free.

namespace vllm::topk512_multiblock {

[[maybe_unused]] constexpr int kTopK = 512;
[[maybe_unused]] constexpr int NT = 256;
[[maybe_unused]] constexpr int kWave = 64;
[[maybe_unused]] constexpr int kWaves = NT / kWave;
[[maybe_unused]] constexpr int kBins = 2048;
[[maybe_unused]] constexpr int kSumBins = 64;                // bins of the summary histogram
[[maybe_unused]] constexpr int kSumWidth = kBins / kSumBins;  // 32
[[maybe_unused]] constexpr int kFinalCap = 4096;             // merged candidates held in LDS
[[maybe_unused]] constexpr int kFinalItems = kFinalCap / NT;
[[maybe_unused]] constexpr int kDirectCap = 4096;            // rows up to this: one workgroup
[[maybe_unused]] constexpr int kDirectItems = kDirectCap / NT;
[[maybe_unused]] constexpr int kMaxPerGroup = 32;            // sample points a thread loads at most
[[maybe_unused]] constexpr int kTileV = 8;                   // float4 per thread per tile
[[maybe_unused]] constexpr int kMaxP = 64;
[[maybe_unused]] constexpr int kSpec = 32;                   // entries a sub-region publishes with its word
[[maybe_unused]] constexpr int kCapSub = 512;                // entries a sub-region holds
[[maybe_unused]] constexpr int kTieCap = 8;                  // keys equal to T a wave keeps per tile
[[maybe_unused]] constexpr int kStageSeg = kFinalCap / kWaves;  // a producer wave's staged hits

__device__ __forceinline__ uint32_t floatKey(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename T>
__device__ __forceinline__ void storeDev(T* p, T v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <typename T>
__device__ __forceinline__ T loadDev(const T* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

struct Args {
  const float* logits;
  int64_t stride0;
  const int* lens;
  int* out;
  int64_t outStride;
  uint64_t* cand;   // [rows][P][kWaves][capSub]: key << 32 | column << 12 | tag
  uint64_t* words;  // [rows][P][kWaves]: max key << 32 | epoch16 << 16 | count
  int* epochs;      // [rows]
  int P;
  int capSub;
  int width;
  int64_t wordStride;  // words a row
  int64_t candStride;  // entries a row
};

struct Smem {
  uint64_t cand[kFinalCap];
  int hist[3][kBins];
  int summ[3][kSumBins];
  uint32_t gmax[NT];
  int subStart[NT];  // merger: dense offsets of the sub-regions' overflow
  int waveSum[kWaves];
  int waveSum2[kWaves];
  uint32_t waveMax[kWaves];
  uint32_t waveMin[kWaves];
  int waveFail[kWaves];
  uint64_t dummy[NT];
  int outCount;
  int inCount;
};

// A workgroup barrier that waits for LDS traffic only: __syncthreads() also
// waits for every global load and store in flight.
__device__ __forceinline__ void ldsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ int laneId() { return threadIdx.x & (kWave - 1); }
__device__ __forceinline__ int waveId() {
  return __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
}

// Inclusive scans over a wave's lanes (DPP row shifts, then the row
// broadcasts of lanes 15 and 31); lane 63 ends with the whole wave's value.
__device__ __forceinline__ int waveInclusiveSum(int x) {
  x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xA, 0xF, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xC, 0xF, false);
  return x;
}
__device__ __forceinline__ uint32_t waveMax(uint32_t x) {
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, false));
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, false));
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, false));
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, false));
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x142, 0xA, 0xF, false));
  x = max(x, (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x143, 0xC, 0xF, false));
  return __builtin_amdgcn_readlane((int)x, kWave - 1);
}
__device__ __forceinline__ uint32_t waveMin(uint32_t x) { return ~waveMax(~x); }

// Exclusive sum over the block in thread order; *total gets the block sum.
// One barrier.
__device__ __forceinline__ int blockExclusiveSum(int v, int* waveSum, int* total) {
  const int incl = waveInclusiveSum(v);
  if (laneId() == kWave - 1) waveSum[waveId()] = incl;
  ldsBarrier();
  int before = 0, all = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const int x = waveSum[w];
    before += w < waveId() ? x : 0;
    all += x;
  }
  *total = all;
  return before + incl - v;
}

// Reserves `hit` slots per lane in *counter; returns the lane's first slot.
__device__ __forceinline__ int reserve(int hit, int* counter) {
  const int incl = waveInclusiveSum(hit);
  const int total = __builtin_amdgcn_readlane(incl, kWave - 1);
  int base = 0;
  if (total != 0) {
    if (laneId() == kWave - 1) base = atomicAdd(counter, total);
    base = __builtin_amdgcn_readlane(base, kWave - 1);
  }
  return base + incl - hit;
}

// Item sources for the exact select: forEach(f) calls f(key, column, valid),
// the same number of times in every lane of a wave.
template <int KI>
struct RegSource {  // item j of thread t is item j * NT + t of n
  uint32_t key[KI];
  int col[KI];
  int n;
  template <typename F>
  __device__ __forceinline__ void forEach(F&& f) const {
#pragma unroll
    for (int j = 0; j < KI; ++j) {
      if (j * NT >= n) break;
      f(key[j], col[j], j * NT + (int)threadIdx.x < n);
    }
  }
};

struct RowSource {
  const float* row;
  int n;
  template <typename F>
  __device__ __forceinline__ void forEach(F&& f) const {
    const int last = (n - 1) & ~3;
    for (int base = 0; base < n; base += 4 * NT) {
      const int c = base + 4 * (int)threadIdx.x;
      const float4 x = *reinterpret_cast<const float4*>(row + min(c, last));
      f(floatKey(x.x), c, c < n);
      f(floatKey(x.y), c + 1, c + 1 < n);
      f(floatKey(x.z), c + 2, c + 2 < n);
      f(floatKey(x.w), c + 3, c + 3 < n);
    }
  }
};

template <typename Src>
__device__ void keyRange(const Src& src, Smem& s, uint32_t* lo, uint32_t* hi) {
  uint32_t mn = 0xFFFFFFFFu, mx = 0;
  src.forEach([&](uint32_t key, int, bool valid) {
    if (valid) {
      mn = min(mn, key);
      mx = max(mx, key);
    }
  });
  mn = waveMin(mn);
  mx = waveMax(mx);
  if (laneId() == 0) {
    s.waveMin[waveId()] = mn;
    s.waveMax[waveId()] = mx;
  }
  ldsBarrier();
  *lo = 0xFFFFFFFFu;
  *hi = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    *lo = min(*lo, s.waveMin[w]);
    *hi = max(*hi, s.waveMax[w]);
  }
}

__device__ __forceinline__ void zeroHist(Smem& s, int b) {
  int4* h = reinterpret_cast<int4*>(s.hist[b]);
  const int4 z = make_int4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < kBins / 4 / NT; ++i) h[i * NT + threadIdx.x] = z;
  if (threadIdx.x < kSumBins) s.summ[b][threadIdx.x] = 0;
}

struct Cut {
  int bin;    // the bin holding the needed-th largest
  int inBin;  // its count
  int above;  // the count in the bins above it
};

// The cut of a complete 2048-bin histogram (bin 2047 the largest), found by
// every wave on its own: summary bins of 32, then the bins of one of them.
__device__ __forceinline__ Cut findCut(const int* hist, int needed) {
  const int lane = laneId();
  int sc = 0;
  {
    const int4* h4 =
        reinterpret_cast<const int4*>(hist + (kSumBins - 1 - lane) * kSumWidth);
#pragma unroll
    for (int i = 0; i < kSumWidth / 4; ++i) {
      const int4 x = h4[i];
      sc += x.x + x.y + x.z + x.w;
    }
  }
  const int sIncl = waveInclusiveSum(sc);
  const int L = __builtin_ctzll(__ballot(sIncl >= needed));
  const int sb = kSumBins - 1 - L;
  const int aboveSum = __builtin_amdgcn_readlane(sIncl - sc, L);
  const int c = lane < kSumWidth ? hist[sb * kSumWidth + kSumWidth - 1 - lane] : 0;
  const int incl = waveInclusiveSum(c) + aboveSum;
  const int i = __builtin_ctzll(__ballot(lane < kSumWidth && incl >= needed));
  Cut r;
  r.bin = sb * kSumWidth + kSumWidth - 1 - i;
  r.inBin = __builtin_amdgcn_readlane(c, i);
  r.above = __builtin_amdgcn_readlane(incl, i) - r.inBin;
  return r;
}

__device__ __forceinline__ float keyFloat(uint32_t key) {
  return __uint_as_float((key & 0x80000000u) ? (key ^ 0x80000000u) : ~key);
}

// The exact top-k of a source holding more than k items, all in [lo, hi],
// written to out[0, k) in no particular order. Each pass histograms the keys
// of the current range into 2048 bins and narrows the range to the bin
// holding the needed-th largest; keys above the range are taken, below it
// dropped. Every wave finds the cut on its own, so a pass takes one barrier;
// with three buffers a pass zeroes the next one, last read two passes ago.
// s.hist[buf] must be zero on entry.
template <typename Src>
__device__ void selectKeys(const Src& src, int k, uint32_t lo, uint32_t hi,
                           int* out, Smem& s, int buf) {
  int needed = k;
  bool takeAll = false;
  while (hi != lo) {
    const int shift = max(0, 32 - __clz(hi - lo) - 11);
    int* hist = s.hist[buf];
    src.forEach([&](uint32_t key, int, bool valid) {
      if (valid && key >= lo && key <= hi) atomicAdd(&hist[(key - lo) >> shift], 1);
    });
    zeroHist(s, buf == 2 ? 0 : buf + 1);
    ldsBarrier();
    const Cut cut = findCut(hist, needed);
    needed -= cut.above;
    const uint32_t newLo = lo + ((uint32_t)cut.bin << shift);
    const uint32_t width = shift == 0 ? 0u : (1u << shift) - 1u;
    hi = (hi - newLo) > width ? newLo + width : hi;
    lo = newLo;
    buf = buf == 2 ? 0 : buf + 1;
    if (cut.inBin == needed) {
      takeAll = true;
      break;
    }
    if (shift == 0) break;
  }
  // [lo, hi] is one bin: take all of it, or any `needed` of its equal keys.
  // Slots [0, k - needed) take the keys above it.
  if (threadIdx.x == 0) {
    s.outCount = 0;
    s.inCount = 0;
  }
  ldsBarrier();
  int above = 0, inside = 0;
  src.forEach([&](uint32_t key, int, bool valid) {
    above += valid && key > hi;
    inside += valid && key >= lo && key <= hi;
  });
  int slot = reserve(above, &s.outCount);
  int tie = reserve(inside, &s.inCount);
  const int base = k - needed;
  src.forEach([&](uint32_t key, int col, bool valid) {
    if (valid && key > hi) out[slot++] = col;
    if (valid && key >= lo && key <= hi) {
      if (tie < needed) out[base + tie] = col;
      ++tie;
    }
  });
  (void)takeAll;
}

// As selectKeys, but the first pass bins the values linearly over
// [lo, hi], which spreads a candidate set (most of it near its low end)
// well enough that the cut bin holds a few keys. Those are gathered and
// ranked by one wave; a crowded cut bin goes to selectKeys. s.hist[0] must
// be zero on entry.
template <typename Src>
__device__ void selectValues(const Src& src, int k, uint32_t lo, uint32_t hi,
                             int* out, Smem& s) {
  const float flo = keyFloat(lo);
  const float range = keyFloat(hi) - flo;
  const float scale = 2047.5f * __builtin_amdgcn_rcpf(range);
  if (!(range > 0.f) || !(scale < 3.0e38f) || !(scale > 0.f)) {
    selectKeys(src, k, lo, hi, out, s, 0);
    return;
  }
  auto binOf = [&](uint32_t key) {
    return min(kBins - 1, max(0, (int)((keyFloat(key) - flo) * scale)));
  };
  src.forEach([&](uint32_t key, int, bool valid) {
    if (valid) atomicAdd(&s.hist[0][binOf(key)], 1);
  });
  zeroHist(s, 1);
  if (threadIdx.x == 0) {
    s.outCount = 0;
    s.inCount = 0;
  }
  ldsBarrier();
  const Cut cut = findCut(s.hist[0], k);
  const int needed = k - cut.above;
  // Keys above the cut bin go to [0, cut.above); the cut bin's keys are
  // gathered into s.cand (free by now) unless all of them are taken.
  const bool takeAll = cut.inBin == needed;
  int above = 0, inside = 0;
  src.forEach([&](uint32_t key, int, bool valid) {
    const int b = binOf(key);
    above += valid && b > cut.bin;
    inside += valid && b == cut.bin;
  });
  int slot = reserve(above, &s.outCount);
  int tie = reserve(inside, &s.inCount);
  src.forEach([&](uint32_t key, int col, bool valid) {
    const int b = binOf(key);
    if (valid && b > cut.bin) out[slot++] = col;
    if (valid && b == cut.bin) {
      if (takeAll) out[cut.above + tie] = col;
      else s.cand[tie] = ((uint64_t)key << 32) | (uint32_t)col;
      ++tie;
    }
  });
  if (takeAll) return;
  ldsBarrier();
  if (cut.inBin <= kWave) {
    // One wave ranks the cut bin's keys: rank = keys above, ties by slot.
    if (waveId() == 0) {
      const int lane = laneId();
      const uint64_t e = s.cand[min(lane, cut.inBin - 1)];
      const uint32_t key = (uint32_t)(e >> 32);
      int rank = 0;
      for (int j = 0; j < cut.inBin; ++j) {
        const uint32_t kj = __builtin_amdgcn_readlane((int)key, j);
        rank += kj > key || (kj == key && j < lane);
      }
      if (lane < cut.inBin && rank < needed) out[cut.above + rank] = (int)(uint32_t)e;
    }
    return;
  }
  RegSource<kFinalItems> sub;
  sub.n = cut.inBin;
#pragma unroll
  for (int j = 0; j < kFinalItems; ++j) {
    const uint64_t e = s.cand[min(j * NT + (int)threadIdx.x, cut.inBin - 1)];
    sub.key[j] = (uint32_t)(e >> 32);
    sub.col[j] = (int)(uint32_t)e;
  }
  uint32_t slo, shi;
  keyRange(sub, s, &slo, &shi);
  selectKeys(sub, needed, slo, shi, out + cut.above, s, 1);
}

// Bisection for the q-th largest of the NT group maxima in s.gmax, done by
// every wave alike. Stops once the count at the lower bound is within
// q + q / 4: a lower threshold only admits more candidates.
__device__ __forceinline__ uint32_t sampleThreshold(const Smem& s, int q) {
  constexpr int kPer = NT / kWave;
  uint32_t g[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) g[i] = s.gmax[laneId() + kWave * i];
  uint32_t mn = g[0], mx = g[0];
#pragma unroll
  for (int i = 1; i < kPer; ++i) {
    mn = min(mn, g[i]);
    mx = max(mx, g[i]);
  }
  mn = waveMin(mn);
  mx = waveMax(mx);
  if (mn == mx) return mn;
  int bit = 31 - __clz(mn ^ mx);
  uint32_t ans = mn & ~((2u << bit) - 1u);  // count(>= ans) = NT
  int countAns = NT;
  const int good = q + (q >> 2);
  for (; bit >= 0 && countAns > good; --bit) {
    const uint32_t cand = ans | (1u << bit);
    int c = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i) c += __popcll(__ballot(g[i] >= cand));
    if (c >= q) {
      ans = cand;
      countAns = c;
    }
  }
  return ans;
}

// Entry i of sub-region u of a row. The first kSpec entries of every
// sub-region are interleaved (entry i of sub-regions 0, 1, ... contiguous) so
// the merger's first loads are coalesced; the rest follow per sub-region.
__device__ __forceinline__ uint64_t* entryPtr(const Args& a, int row, int u, int i) {
  const int U = a.P * kWaves;
  uint64_t* base = a.cand + row * a.candStride;
  return i < kSpec ? base + i * U + u
                   : base + kSpec * U + (int64_t)u * (a.capSub - kSpec) + (i - kSpec);
}

// The merger of a row, workgroup 0, after its own chunk.
__device__ __forceinline__ void mergeRow(const Args& a, Smem& s, int row, uint32_t T,
                                      uint32_t epoch, int len, const float* logits,
                                      int* out) {
  const int t = threadIdx.x;
  const int lane = laneId();
  const int wv = waveId();
  const int P = a.P;
  const uint64_t tag = epoch % 4095u + 1u;
  const uint64_t ep16 = epoch % 0xFFFFu + 1u;
  // The merger. Thread u < U owns sub-region u: its word and first kSpec
  // entries are loaded at once; what is not current yet is reloaded.
  zeroHist(s, 0);
  zeroHist(s, 1);
  const int U = P * kWaves;
  const int u = min(t, U - 1);
  uint64_t* wordP = a.words + row * a.wordStride + u;
  uint64_t word = loadDev(wordP);
  uint64_t e[kSpec];
#pragma unroll
  for (int i = 0; i < kSpec; ++i) e[i] = loadDev(entryPtr(a, row, u, i));
  if (((word >> 16) & 0xFFFF) != ep16) {
    do {
      __builtin_amdgcn_s_sleep(1);
      word = loadDev(wordP);
    } while (((word >> 16) & 0xFFFF) != ep16);
#pragma unroll
    for (int i = 0; i < kSpec; ++i) e[i] = loadDev(entryPtr(a, row, u, i));
  }
  const int cnt = t < U ? (int)(word & 0xFFFF) : 0;
  const int m = min(cnt, a.capSub);
  const int m0 = min(m, kSpec);
#pragma unroll
  for (int i = 0; i < kSpec; ++i) {
    if (i < m0) {
      while ((e[i] & 0xFFF) != tag) {
        __builtin_amdgcn_s_sleep(1);
        e[i] = loadDev(entryPtr(a, row, u, i));
      }
    }
  }
  // Dense offsets: the first kSpec entries of every sub-region, then the
  // rest (overflow) of every sub-region.
  // One scan of both counts: m0 <= kSpec in the low 14 bits (a sum <=
  // 256 * 32), the overflow (<= capSub - kSpec each) in the high 18.
  static_assert(NT * kSpec < (1 << 14) && NT * (kCapSub - kSpec) < (1 << 18), "");
  int packed;
  const int offP = blockExclusiveSum(m0 | ((m - m0) << 14), s.waveSum, &packed);
  const int off0 = offP & 0x3FFF, offO = (int)((uint32_t)offP >> 14);
  const int total0 = packed & 0x3FFF, totalO = (int)((uint32_t)packed >> 14);
  const uint32_t hk = waveMax(t < U && cnt > 0 ? (uint32_t)(word >> 32) : 0u);
  const bool fail = __ballot(cnt > a.capSub) != 0;
  if (lane == 0) {
    s.waveMax[wv] = hk;
    s.waveFail[wv] = fail;
  }
  const int total = total0 + totalO;
  if (total <= kFinalCap) {
#pragma unroll
    for (int i = 0; i < kSpec; ++i) {
      if (i < m0) s.cand[off0 + i] = e[i];
    }
  }
  if (t < U) {  // coalesced: entry i of consecutive sub-regions is contiguous
#pragma unroll
    for (int i = 0; i < kSpec; ++i) *entryPtr(a, row, u, i) = 0;
    *wordP = 0;
  }
  s.subStart[t] = offO;
  ldsBarrier();
  if (totalO > 0) {
    // Overflow entries, all threads: item d belongs to the sub-region whose
    // overflow range holds it (binary search over s.subStart).
    for (int d = t; d < totalO; d += NT) {
      int lo = 0, hi = U - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (s.subStart[mid] <= d) lo = mid; else hi = mid - 1;
      }
      uint64_t* p = entryPtr(a, row, lo, kSpec + d - s.subStart[lo]);
      uint64_t x = loadDev(p);
      while ((x & 0xFFF) != tag) {
        __builtin_amdgcn_s_sleep(1);
        x = loadDev(p);
      }
      if (total <= kFinalCap) s.cand[total0 + d] = x;
      *p = 0;
    }
    ldsBarrier();
  }
  uint32_t hiKey = 0;
  bool anyFail = false;
#pragma unroll
  for (int v = 0; v < kWaves; ++v) {
    hiKey = max(hiKey, s.waveMax[v]);
    anyFail |= s.waveFail[v] != 0;
  }
  if (t == 0) a.epochs[row] = (int)(epoch + 1u);
  if (anyFail || total > kFinalCap || total < kTopK) {
    // Too few candidates (T above the 512th) or an overflow. Sub-regions
    // past capSub were not gathered: clear what they hold.
    if (anyFail && t < U && cnt > a.capSub) {
      for (int i = kSpec; i < a.capSub; ++i) *entryPtr(a, row, u, i) = 0;
    }
    RowSource src{logits, len};
    uint32_t lo, hi;
    keyRange(src, s, &lo, &hi);
    selectKeys(src, kTopK, lo, hi, out, s, 0);
    return;
  }
  RegSource<kFinalItems> src;
  src.n = total;
#pragma unroll
  for (int j = 0; j < kFinalItems; ++j) {
    if (j * NT >= total) break;
    const uint64_t x = s.cand[min(j * NT + t, total - 1)];
    src.key[j] = (uint32_t)(x >> 32);
    src.col[j] = (int)((uint32_t)x >> 12);
  }
  selectValues(src, kTopK, T, hiKey, out, s);
}

__global__ void __launch_bounds__(NT) topk512Sampled(Args a) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx942__) || defined(__gfx950__)
  __shared__ Smem s;
  const int row = blockIdx.x;
  const int w = blockIdx.y;
  const int t = threadIdx.x;
  const int lane = laneId();
  const int wv = waveId();
  const int len = min(max(0, a.lens[row]), a.width);
  const uint32_t epoch = (uint32_t)a.epochs[row];
  int* out = a.out + (int64_t)row * a.outStride;
  const float* logits = a.logits + (int64_t)row * a.stride0;
  if (len <= kTopK) {
    if (w == 0) {
      for (int i = t; i < kTopK; i += NT) out[i] = i < len ? i : -1;
    }
    return;
  }
  if (len <= kDirectCap) {
    if (w != 0) return;
    RegSource<kDirectItems> src;
    src.n = len;
#pragma unroll
    for (int j = 0; j < kDirectItems; ++j) {
      const int c = j * NT + t;
      src.col[j] = c;
      src.key[j] = floatKey(logits[min(c, len - 1)]);
    }
    zeroHist(s, 0);
    zeroHist(s, 1);
    uint32_t lo, hi;
    keyRange(src, s, &lo, &hi);
    selectKeys(src, kTopK, lo, hi, out, s, 0);
    return;
  }

  // The workgroup's columns: blocks of 4 * NT columns, block b to
  // workgroup b % P (cyclic, so a hot window of recent columns spreads over
  // several workgroups); thread t holds the float4 at 4 t of each. Loads are
  // clamped into the row rather than branched around, and only those that
  // hold data are issued.
  const int P = a.P;
  constexpr int kBlock = 4 * NT;
  const int nblocks = (len + kBlock - 1) / kBlock;
  const int lastLoad = (len - 1) & ~3;
  float4 tile[kTileV];
  auto blockOf = [&](int k, int v) { return w + (k * kTileV + v) * P; };
  auto loadTile = [&](int k) {
#pragma unroll
    for (int v = 0; v < kTileV; ++v) {
      if (blockOf(k, v) < nblocks) {
        tile[v] = *reinterpret_cast<const float4*>(
            logits + min(blockOf(k, v) * kBlock + 4 * t, lastLoad));
      }
    }
  };
  loadTile(0);
  // The sample: NT x g single logits strided over the row, loaded directly
  // (each a separate line: the loads cost issue time); group t is points t,
  // t + NT, ... (far apart). g grows with the row so that about 12 groups
  // are expected to hold a top-512 logit (6 at 1M), up to kMaxPerGroup.
  const int g = min(kMaxPerGroup, 1 << (31 - __clz(max(1, (int)((int64_t)len * 12 / (NT * kTopK))))));
  const float pg = 1.f - __builtin_amdgcn_exp2f(-1.4426950f * (float)(kTopK * g) *
                                                __builtin_amdgcn_rcpf((float)len));
  const float mu = NT * pg;
  const int q = min(NT, (int)(mu + 4.f * __builtin_amdgcn_sqrtf(mu) + 5.f));
  uint32_t gm = 0;
#pragma unroll
  for (int j = 0; j < kMaxPerGroup; ++j) {
    if (j >= g) break;
    gm = max(gm, floatKey(logits[(int64_t)(j * NT + t) * len / (g * NT)]));
  }
  s.gmax[t] = gm;
  ldsBarrier();
  const uint32_t T = sampleThreshold(s, q);

  // Each wave stages its hits in its own LDS segment (no barrier: one wave),
  // copies them to its sub-region with coalesced stores and publishes their
  // count. Staging writes are branch-free: a miss writes the lane's dummy.
  const uint64_t tag = epoch % 4095u + 1u;
  const uint64_t ep16 = epoch % 0xFFFFu + 1u;
  const int subU = w * kWaves + wv;
  uint64_t* stage = &s.cand[wv * kStageSeg];
  const int stageCap = min(a.capSub, kStageSeg);
  int count = 0;  // wave-uniform
  uint32_t myMax = 0;
  // Float compares (a key >= T test that also admits -0.0 against +0.0).
  const float fT = keyFloat(T);
  for (int k = 0; blockOf(k, 0) < nblocks; ++k) {
    if (k != 0) loadTile(k);
    uint32_t hits = 0;
#pragma unroll
    for (int v = 0; v < kTileV; ++v) {
      const int b = blockOf(k, v);
      if (b >= nblocks) break;
      const int c = b * kBlock + 4 * t;
      const float x[4] = {tile[v].x, tile[v].y, tile[v].z, tile[v].w};
      if ((b + 1) * kBlock <= len) {  // the whole block in the row
#pragma unroll
        for (int i = 0; i < 4; ++i) hits |= (uint32_t)(x[i] >= fT) << (4 * v + i);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) hits |= (uint32_t)(x[i] >= fT && c + i < len) << (4 * v + i);
      }
    }
    // Keys equal to T are capped at kTieCap a wave per tile: a mass of equal
    // keys at T (a row mostly 0, say) must not flood the merge. Dropping
    // some is exact: if the 512th key is above T they are not needed, and
    // if it is T any of the tied columns will do, as long as the kept ones
    // with the keys above T make 512 (else the merger selects from the row).
    uint32_t ties = 0;
    if (__ballot(hits != 0) != 0) {
#pragma unroll
      for (int v = 0; v < kTileV; ++v) {
        if (blockOf(k, v) >= nblocks) break;
        const float x[4] = {tile[v].x, tile[v].y, tile[v].z, tile[v].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ties |= (uint32_t)(((hits >> (4 * v + i)) & 1) && x[i] == fT &&
                             floatKey(x[i]) == T) << (4 * v + i);
        }
      }
    }
    if (__ballot(ties != 0) != 0) {
      const int nt = __popc(ties);
      const int tieBase = waveInclusiveSum(nt) - nt;
      const int keep = min(nt, max(0, kTieCap - tieBase));
      uint32_t kept = ties;
      while (__popc(kept) > keep) kept &= ~(1u << (31 - __clz(kept)));
      hits &= ~(ties & ~kept);
    }
    const int nh = __popc(hits);
    const int incl = waveInclusiveSum(nh);
    int slot = count + incl - nh;
    count += __builtin_amdgcn_readlane(incl, kWave - 1);
#pragma unroll
    for (int v = 0; v < kTileV; ++v) {
      const int b = blockOf(k, v);
      if (b >= nblocks) break;
      if (__ballot((hits >> (4 * v)) & 0xF) == 0) continue;
      const int c = b * kBlock + 4 * t;
      const float x[4] = {tile[v].x, tile[v].y, tile[v].z, tile[v].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool hit = (hits >> (4 * v + i)) & 1;
        const uint32_t key = floatKey(x[i]);
        myMax = hit ? max(myMax, key) : myMax;
        const uint64_t e = ((uint64_t)key << 32) | (((uint32_t)(c + i) << 12) | (uint32_t)tag);
        uint64_t* dst = hit && slot < stageCap ? stage + slot : &s.dummy[t];
        *dst = e;
        slot += hit;
      }
    }
  }
  // Same-wave LDS writes then reads: only a wait, no barrier.
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  for (int i = lane; i < min(count, stageCap); i += kWave) {
    storeDev(entryPtr(a, row, subU, i), stage[i]);
  }
  myMax = waveMax(myMax);
  if (lane == 0) {
    storeDev(a.words + row * a.wordStride + subU, ((uint64_t)myMax << 32) | (ep16 << 16) |
                                (uint64_t)min(count, 0xFFFF));
  }
  if (w != 0) return;

  mergeRow(a, s, row, T, epoch, len, logits, out);
#endif
}

}  // namespace vllm::topk512_multiblock
#endif  // USE_ROCM

// int64 elements of topk512_multiblock's workspace for up to max_rows rows:
// count words, entries (64 blocks x 4 waves x 512 each) and epochs.
static int64_t topk512_multiblock_workspace_size(int64_t max_rows) {
  return max_rows * (64 * 4 * (1 + 512) + 1);
}

// indices[r, :512] gets the columns of row r's 512 largest logits among
// [0, lengths[r]), in no particular order (ties at the cut take any of the
// tied columns), -1 past a row shorter than 512. One launch of rows x
// num_blocks workgroups. workspace (int64, topk512_multiblock_workspace_size
// elements for max_rows) must be zero before its first call; each call
// leaves it fit for the next, so calls sharing it must be stream ordered.
void topk512_multiblock(const torch::stable::Tensor& logits,
                        const torch::stable::Tensor& lengths,
                        torch::stable::Tensor& output,
                        torch::stable::Tensor& workspace, int64_t num_blocks,
                        int64_t max_rows) {
  namespace K = vllm::topk512_multiblock;
  STD_TORCH_CHECK(logits.is_cuda() && lengths.is_cuda() && output.is_cuda() &&
                      workspace.is_cuda(),
                  "topk512_multiblock: tensors must be on the GPU");
  STD_TORCH_CHECK(logits.scalar_type() == torch::headeronly::ScalarType::Float &&
                      logits.dim() == 2 && logits.stride(1) == 1 &&
                      logits.stride(0) % 4 == 0 &&
                      reinterpret_cast<uintptr_t>(logits.const_data_ptr()) % 16 == 0,
                  "topk512_multiblock: logits must be float32 [rows, cols] "
                  "with 16-byte aligned contiguous rows");
  STD_TORCH_CHECK(logits.size(1) <= (1 << 20),
                  "topk512_multiblock: at most 2^20 columns");
  const int64_t rows = logits.size(0);
  STD_TORCH_CHECK(lengths.scalar_type() == torch::headeronly::ScalarType::Int &&
                      lengths.is_contiguous() && lengths.numel() == rows,
                  "topk512_multiblock: lengths must be int32, one per row");
  STD_TORCH_CHECK(output.scalar_type() == torch::headeronly::ScalarType::Int &&
                      output.dim() == 2 && output.stride(1) == 1 &&
                      output.size(0) == rows && output.size(1) >= K::kTopK,
                  "topk512_multiblock: output must be int32 [rows, >= 512]");
  STD_TORCH_CHECK(num_blocks >= 1 && num_blocks <= K::kMaxP && rows <= max_rows,
                  "topk512_multiblock: 1 <= num_blocks <= 64, rows <= max_rows");
  STD_TORCH_CHECK(workspace.scalar_type() == torch::headeronly::ScalarType::Long &&
                      workspace.is_contiguous() &&
                      workspace.numel() >= topk512_multiblock_workspace_size(max_rows),
                  "topk512_multiblock: workspace too small");
  if (rows == 0) return;
#ifdef USE_ROCM
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  auto* ws = reinterpret_cast<uint64_t*>(workspace.mutable_data_ptr());
  K::Args a;
  a.logits = logits.const_data_ptr<float>();
  a.stride0 = logits.stride(0);
  a.lens = lengths.const_data_ptr<int>();
  a.out = output.mutable_data_ptr<int>();
  a.outStride = output.stride(0);
  a.P = static_cast<int>(num_blocks);
  a.capSub = K::kCapSub;
  a.width = static_cast<int>(logits.size(1));
  a.wordStride = (int64_t)K::kMaxP * K::kWaves;
  a.candStride = (int64_t)K::kMaxP * K::kWaves * K::kCapSub;
  a.words = ws;
  a.cand = ws + max_rows * a.wordStride;
  a.epochs = reinterpret_cast<int*>(ws + max_rows * (a.wordStride + a.candStride));
  K::topk512Sampled<<<dim3(rows, num_blocks), K::NT, 0,
                      get_current_cuda_stream()>>>(a);
#else
  STD_TORCH_CHECK(false, "topk512_multiblock: ROCm only");
#endif
}
