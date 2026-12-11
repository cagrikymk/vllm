# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's Markov chain, vocab-sharded across TP ranks, in one
launch.

Each rank keeps its lm_head logit shard; per position every CTA computes
`argmax(bf16(base[v] + bf16(W1[prev] . W2[v])))` over its tile and pushes a
tagged (epoch, position) best word to every rank's peer mailbox, then polls for
all `tp * T` words. All `T` CTAs must be co-resident. A poll that runs out
(a rank that did not launch) traps, so the process fails instead of going on
with stale words; a row count's first launch compiles on every rank before any
rank launches it. The bias may differ from vLLM's GEMV in a last bf16 bit.

Probabilistic drafts (`_markov_sample_kernel`) take the Gumbel-max of the same
logits instead. The noise is keyed by request seed, draft step, position and
token id, so the argmax over the shards' maxima is the token that
ops/fused_markov.py draws from the full vocabulary, with its bias sums and
roundings, bit for bit. The rejection sampler needs every step's full
vocabulary logits on every rank: each rank stores its shard into its own cache
and into every peer's staging, and copies the peers' shards from its staging
once their last words are in.

The design follows ATOM's DSpark draft head (ROCm/ATOM, MIT); this is an
independent Triton implementation and no ATOM code is used.
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
)

logger = init_logger(__name__)

# Requests at most (the lanes of a mailbox word group).
MAX_ROWS = 8
# CTAs x ranks: the words a CTA polls for each request, at most.
_WORDS_PER_REQUEST = 512
# CTAs a rank at most: the tile of a CTA is its shard / CTAs ids.
MAX_CTAS = 128
# Token ids of a tile of a CTA (a CTA runs `sub` of them in turn).
TILE = 256
# Polls of a position before the launch gives up.
_MAX_POLLS = 1 << 22
NUM_WARPS = 8


MAX_PEERS = 8


@triton.jit
def push_to_peers(p0, p1, p2, p3, p4, p5, p6, p7, TP: tl.constexpr, at, value, mask):
    """Store `value` at word offsets `at` (where `mask`) of every TP rank's
    mailbox (base addresses p0 .. p7) with one write-through store."""
    peer = tl.arange(0, TP)
    base = tl.zeros([TP], dtype=tl.int64) + p0
    if TP > 1:
        base = tl.where(peer == 1, p1, base)
    if TP > 2:
        base = tl.where(peer == 2, p2, base)
    if TP > 3:
        base = tl.where(peer == 3, p3, base)
    if TP > 4:
        base = tl.where(peer == 4, p4, base)
    if TP > 5:
        base = tl.where(peer == 5, p5, base)
    if TP > 6:
        base = tl.where(peer == 6, p6, base)
    if TP > 7:
        base = tl.where(peer == 7, p7, base)
    ptrs = base.to(tl.pointer_type(tl.int64))[:, None] + at[None, :]
    tl.store(
        ptrs,
        tl.broadcast_to(value[None, :], ptrs.shape),
        mask=tl.broadcast_to(mask[None, :], ptrs.shape),
        cache_modifier=".wt",
    )


@triton.jit
def trap_on_timeout(pending):
    """Abort the kernel (and the process) if a poll ran out with words still
    missing: a launch must never go on with another rank's stale word."""
    if pending > 0:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v,v", [pending], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _order_key(value):
    """The 16-bit order key of a bf16 value held in fp32: larger value, larger
    key; -0 counted as +0; NaN as -inf."""
    value = tl.where(value != value, float("-inf"), value)
    bits = value.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    bits = tl.where(bits == 0x8000, 0, bits)
    return tl.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)


@triton.jit
def _tile_best(acc, base, gid, vmask):
    """The best (key, inverted id) word of each request lane over a tile."""
    bias = acc.to(tl.bfloat16).to(tl.float32)
    # vLLM adds the two bf16 tensors: fp32 sum, one rounding to bf16
    logits = (base.to(tl.float32) + bias).to(tl.bfloat16).to(tl.float32)
    cand = (_order_key(logits).to(tl.int64) << 17) | (0x1FFFF - gid[:, None])
    return tl.max(tl.where(vmask[:, None], cand, 0), axis=0)


@triton.jit
def _markov_head_kernel(
    base_ptr,  # local logits [ROWS * STEPS, >= nvalid] bf16, row r * STEPS + j
    base_stride,
    w1_ptr,  # markov_w1 [vocab, RANK] bf16
    w2_ptr,  # markov_w2 [vocab, RANK] bf16
    input_ids_ptr,
    anchor_ptr,  # [ROWS] step 0's previous token: input_ids[anchor[r]]
    tokens_ptr,  # draft_tokens [max_num_reqs, STEPS] (int64)
    tokens_stride,
    mail_ptr,  # this rank's mailbox: [STEPS, TP, T, RS] int64
    p0,  # every rank's mailbox address (p0 .. p7: the first TP)
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    epoch_ptr,  # [1] int32, moved on by the last CTA
    done_ptr,  # [1] int32, CTAs finished
    rank,
    vstart,  # the shard's first token id
    nvalid,  # the shard's token ids that are in the vocabulary
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
    RANK: tl.constexpr,
    TP: tl.constexpr,
    T: tl.constexpr,
    TILE: tl.constexpr,
    SUB: tl.constexpr,
    RS: tl.constexpr,
    KC: tl.constexpr,
    MAX_POLLS: tl.constexpr,
):
    t = tl.program_id(0)
    epoch = tl.load(epoch_ptr)
    lane = tl.arange(0, 16)  # a request a column of the bias MFMA
    live = lane < ROWS
    lanes_v = tl.arange(0, TILE)
    kc = tl.arange(0, KC)
    # the words of one position: (src rank, CTA) rows x the request lanes
    word = tl.arange(0, TP * T)
    lane_p = tl.arange(0, RS)  # the polled request lanes
    mail = mail_ptr.to(tl.pointer_type(tl.int64))
    anchor = tl.load(anchor_ptr + lane, mask=live, other=0)
    prev = tl.load(input_ids_ptr + anchor, mask=live, other=0).to(tl.int64)
    # One tile per CTA: W2 rows stay resident; next base logits prefetched.
    RESIDENT: tl.constexpr = SUB == 1 and RANK == 4 * KC
    if RESIDENT:
        v = t * TILE + lanes_v
        vmask = v < nvalid
        gid = (vstart + v).to(tl.int64)
        wrow = w2_ptr + gid[:, None] * RANK + kc[None, :]
        w_0 = tl.load(wrow, mask=vmask[:, None], other=0.0)
        w_1 = tl.load(wrow + KC, mask=vmask[:, None], other=0.0)
        w_2 = tl.load(wrow + 2 * KC, mask=vmask[:, None], other=0.0)
        w_3 = tl.load(wrow + 3 * KC, mask=vmask[:, None], other=0.0)
        bmask = vmask[:, None] & live[None, :]
        base = tl.load(
            base_ptr + lane[None, :] * STEPS * base_stride + v[:, None],
            mask=bmask,
            other=0.0,
        )
    for j in tl.static_range(STEPS):
        tag = ((epoch * STEPS + j) & 0x1FFFFFFF) + 1
        if RESIDENT:
            # the tile's bias of every request: W2 rows . W1[prev] rows
            e_row = w1_ptr + prev[None, :] * RANK + kc[:, None]
            acc = tl.zeros([TILE, 16], dtype=tl.float32)
            acc = tl.dot(w_0, tl.load(e_row), acc)
            acc = tl.dot(w_1, tl.load(e_row + KC), acc)
            acc = tl.dot(w_2, tl.load(e_row + 2 * KC), acc)
            acc = tl.dot(w_3, tl.load(e_row + 3 * KC), acc)
            best = _tile_best(acc, base, gid, vmask)
        else:
            best = tl.zeros([16], dtype=tl.int64)
            for sub in range(SUB):
                v = (t * SUB + sub) * TILE + lanes_v
                vmask = v < nvalid
                gid = (vstart + v).to(tl.int64)
                acc = tl.zeros([TILE, 16], dtype=tl.float32)
                for k0 in tl.static_range(0, RANK, KC):
                    k = k0 + kc
                    w = tl.load(
                        w2_ptr + gid[:, None] * RANK + k[None, :],
                        mask=vmask[:, None],
                        other=0.0,
                    )
                    e = tl.load(w1_ptr + prev[None, :] * RANK + k[:, None])
                    acc = tl.dot(w, e, acc)
                base_j = tl.load(
                    base_ptr + (lane[None, :] * STEPS + j) * base_stride + v[:, None],
                    mask=vmask[:, None] & live[None, :],
                    other=0.0,
                )
                best = tl.maximum(best, _tile_best(acc, base_j, gid, vmask))
        packed = (tag.to(tl.int64) << 33) | best
        # push it to every rank, one tagged word a request
        slot = ((j * TP + rank) * T + t) * RS + lane
        push_to_peers(
            p0, p1, p2, p3, p4, p5, p6, p7, TP, slot, packed, lane < RS
        )  # fmt: skip
        at = mail + (j * TP * T + word[:, None]) * RS + lane_p[None, :]
        if RESIDENT and j + 1 < STEPS:
            base = tl.load(
                base_ptr + (lane[None, :] * STEPS + j + 1) * base_stride + v[:, None],
                mask=bmask,
                other=0.0,
            )
        # poll this rank's mailbox for every rank's (and CTA's) word
        got = tl.load(at, cache_modifier=".cv", volatile=True)
        pending = tl.sum(((got >> 33) != tag).to(tl.int32))
        polls = 0
        while (pending > 0) & (polls < MAX_POLLS):
            got = tl.load(at, cache_modifier=".cv", volatile=True)
            pending = tl.sum(((got >> 33) != tag).to(tl.int32))
            polls += 1
        trap_on_timeout(pending)
        payload = got & ((1 << 33) - 1)
        win = tl.max(payload, axis=0)
        # the polled lanes are fewer than the MFMA's columns: spread them
        win = tl.sum(
            tl.where(lane_p[:, None] == lane[None, :], win[:, None], 0), axis=0
        )
        prev = tl.where(live, 0x1FFFF - (win & 0x1FFFF), 0)
        if t == 0:
            tl.store(tokens_ptr + lane * tokens_stride + j, prev, mask=live)
    old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        tl.store(done_ptr, 0)
        tl.store(epoch_ptr, epoch + 1)


# ------------------------------------------------- probabilistic (Gumbel) drafts
# Vocabulary tokens of a CTA's tile, and its Markov rank columns a chunk: the
# bias is summed as in ops/fused_markov.py (BLOCK, K_CHUNK), so its fp32 sum
# and the bf16 logits are bit-equal to that path's.
SAMPLE_TILE = 256
SAMPLE_K_CHUNK = 64
# Bytes of the mailbox region before the staged logits. A mailbox word is a
# 14-bit tag | the 32-bit order key of the noised logit | the 17-bit inverted
# token id.
_MAIL_BYTES = 1 << 18


@triton.jit
def _peer(p: tl.constexpr, p0, p1, p2, p3, p4, p5, p6, p7):
    """The address of rank `p` (a constexpr) among p0 .. p7."""
    addr = p0
    if p == 1:
        addr = p1
    if p == 2:
        addr = p2
    if p == 3:
        addr = p3
    if p == 4:
        addr = p4
    if p == 5:
        addr = p5
    if p == 6:
        addr = p6
    if p == 7:
        addr = p7
    return addr


@triton.jit
def _order_key32(value):
    """The unsigned 32-bit order key of an fp32 value, in an int64: larger
    value, larger key; -0 counted as +0, so equal values tie as in tl.max."""
    bits = value.to(tl.int32, bitcast=True).to(tl.int64)
    bits = tl.where(bits == -2147483648, 0, bits)
    return tl.where(bits < 0, -1 - bits, bits + 0x80000000)


@triton.jit
def _wait_stores(x):
    # A peer reads the staged logits once it sees this rank's word of the
    # last step, so they must have landed first (tl.debug_barrier only waits
    # on LDS traffic on AMD).
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _gumbel(seed, pos, gid):
    """gumbel_noised_argmax's fp32 draft noise, for seeds and positions [R, 1]
    and token ids [1, TILE]."""
    u = murmur3_uniform32(seed, pos + _DRAFT_NOISE_SALT, gid)
    return -tl.log(-_log1p_neg_stable(u))


@triton.jit
def _stage(
    p0, p1, p2, p3, p4, p5, p6, p7, TP: tl.constexpr, rank, MAIL_BYTES, row, x, on
):
    """Store `x` at element offsets `row` of every peer's staged logits."""
    for p in tl.static_range(TP):
        peer = _peer(p, p0, p1, p2, p3, p4, p5, p6, p7)
        to = (peer + MAIL_BYTES).to(tl.pointer_type(tl.bfloat16))
        tl.store(to + row, x, mask=on & (rank != p), cache_modifier=".wt")


@triton.jit
def _pick(x, rl, r, fill):
    """Row `r` of `x` [R, TILE], exactly (a max over `fill` elsewhere)."""
    return tl.max(tl.where(rl[:, None] == r, x, fill), axis=0)


@triton.jit
def _at(x, sp, j):
    """Column `j` of `x` [R, SP]: the step's value of each row."""
    return tl.sum(tl.where(sp[None, :] == j, x, 0), axis=1)


@triton.jit
def _markov_sample_kernel(
    base_ptr,  # local logits [ROWS * STEPS, >= nvalid] bf16, row r * STEPS + j
    base_stride,
    w1_ptr,  # markov_w1 [vocab, RANK] bf16
    w2_ptr,  # markov_w2 [vocab, RANK] bf16
    input_ids_ptr,
    anchor_ptr,  # [ROWS] step 0's previous token: input_ids[anchor[r]]
    tokens_ptr,  # draft_tokens [max_num_reqs, STEPS] (int64)
    tokens_stride,
    cache_ptr,  # draft_logits [max_num_reqs, STEPS, VOCAB] bf16
    cache_stride0,
    cache_stride1,
    idx_map_ptr,  # [ROWS, STEPS] the row's request state index
    idx_stride,
    pos_ptr,  # [ROWS, STEPS] the sampled token's position
    pos_stride,
    temp_ptr,
    seeds_ptr,
    mail_ptr,  # this rank's peer buffer: mailbox [STEPS, TP, T, MAX_ROWS] int64,
    # then at MAIL_BYTES the staged logits [2, MAX_ROWS, STEPS, VOCAB] bf16
    p0,  # every rank's peer buffer address (p0 .. p7: the first TP)
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    epoch_ptr,  # [1] int32, moved on by the last CTA
    done_ptr,  # [1] int32, CTAs finished
    rank,
    nvalid,  # token ids a rank: rank p holds [p * nvalid, (p + 1) * nvalid)
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
    RANK: tl.constexpr,
    TP: tl.constexpr,
    T: tl.constexpr,
    TILE: tl.constexpr,
    KC: tl.constexpr,
    RS: tl.constexpr,
    SP: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    MAIL_BYTES: tl.constexpr,
    MAX_POLLS: tl.constexpr,
):
    t = tl.program_id(0)
    epoch = tl.load(epoch_ptr)
    parity = (epoch & 1).to(tl.int64)
    rl = tl.arange(0, RS)  # a request row a lane
    live = rl < ROWS
    # Every launch pushes all MAX_ROWS lanes of its words, so a word it polls
    # is never older than the previous launch's.
    lane = tl.arange(0, MAX_ROWS)
    sp = tl.arange(0, SP)
    word = tl.arange(0, TP * T)
    kc = tl.arange(0, KC)
    v = t * TILE + tl.arange(0, TILE)
    vmask = v < nvalid
    vstart = rank * nvalid
    gid = vstart + v  # the token ids of this CTA's tile
    mask2 = live[:, None] & vmask[None, :]
    mail = mail_ptr.to(tl.pointer_type(tl.int64))
    staged = (mail_ptr + MAIL_BYTES).to(tl.pointer_type(tl.bfloat16))
    # The sampling state of every (row, step), read once.
    rs = live[:, None] & (sp[None, :] < STEPS)
    req2 = tl.load(
        idx_map_ptr + rl[:, None] * idx_stride + sp[None, :], mask=rs, other=-1
    ).to(tl.int64)
    on2 = req2 >= 0
    pos2 = tl.load(pos_ptr + rl[:, None] * pos_stride + sp[None, :], mask=rs, other=1)
    temp2 = tl.load(temp_ptr + req2, mask=on2, other=0.0).to(tl.float32)
    seed2 = tl.load(seeds_ptr + req2, mask=on2, other=0)
    anchor = tl.load(anchor_ptr + rl, mask=live, other=0)
    prev = tl.load(input_ids_ptr + anchor, mask=live, other=0).to(tl.int64)
    # The tile's markov_w2 rows, read once for all steps.
    wrow = w2_ptr + gid[:, None].to(tl.int64) * RANK + kc[None, :]
    w_0 = tl.load(wrow, mask=vmask[:, None], other=0.0)
    w_1 = tl.load(wrow + KC, mask=vmask[:, None], other=0.0)
    w_2 = tl.load(wrow + 2 * KC, mask=vmask[:, None], other=0.0)
    w_3 = tl.load(wrow + 3 * KC, mask=vmask[:, None], other=0.0)
    base2 = tl.load(
        base_ptr + rl[:, None] * STEPS * base_stride + v[None, :], mask=mask2, other=0.0
    )
    noise2 = _gumbel(
        spec_step_seed(_at(seed2, sp, 0), 0)[:, None],
        (_at(pos2, sp, 0) - 1)[:, None],
        gid[None, :],
    )
    for j in tl.static_range(STEPS):
        tag = ((epoch * STEPS + j) & 0x1FFF) + 1
        req_j = _at(req2, sp, j)
        temp_j = _at(temp2, sp, j)
        packed = tl.zeros([RS], dtype=tl.int64)
        logits2 = tl.zeros([RS, TILE], dtype=tl.bfloat16)
        for r in range(ROWS):
            p_r = tl.sum(tl.where(rl == r, prev, 0), axis=0)
            # ops/fused_markov.py's bias: the same chunks, sums and roundings
            acc = tl.zeros([TILE], dtype=tl.float32)
            e = tl.load(w1_ptr + p_r * RANK + kc).to(tl.float32)
            acc += tl.sum(w_0.to(tl.float32) * e[None, :], axis=1)
            e = tl.load(w1_ptr + p_r * RANK + KC + kc).to(tl.float32)
            acc += tl.sum(w_1.to(tl.float32) * e[None, :], axis=1)
            e = tl.load(w1_ptr + p_r * RANK + 2 * KC + kc).to(tl.float32)
            acc += tl.sum(w_2.to(tl.float32) * e[None, :], axis=1)
            e = tl.load(w1_ptr + p_r * RANK + 3 * KC + kc).to(tl.float32)
            acc += tl.sum(w_3.to(tl.float32) * e[None, :], axis=1)
            bias = acc.to(tl.bfloat16).to(tl.float32)
            base = _pick(base2.to(tl.float32), rl, r, float("-inf"))
            logits = (base + bias).to(tl.bfloat16)
            logits2 = tl.where(rl[:, None] == r, logits[None, :], logits2)
            # gumbel_noised_argmax of the pre-temperature logits
            temp = tl.sum(tl.where(rl == r, temp_j, 0.0), axis=0)
            lf = tl.where(vmask, logits.to(tl.float32), float("-inf"))
            if temp != 0.0:
                lf = lf / temp + _pick(noise2, rl, r, float("-inf"))
            value, idx = tl.max(lf, axis=0, return_indices=True)
            best = (_order_key32(value) << 17) | (0x1FFFF - (vstart + t * TILE + idx))
            packed = tl.where(rl == r, best, packed)
        # the logits into this rank's cache and into every peer's staging, from
        # which the peer copies them into its own cache
        on = mask2 & (req_j >= 0)[:, None]
        own = req_j[:, None] * cache_stride0 + j * cache_stride1 + gid[None, :]
        tl.store(cache_ptr + own, logits2, mask=on)
        row = ((parity * MAX_ROWS + rl[:, None]) * STEPS + j) * VOCAB + gid[None, :]
        if j == STEPS - 1:
            # every staged logit must land before the last word
            _stage(
                p0, p1, p2, p3, p4, p5, p6, p7, TP, rank, MAIL_BYTES, row, logits2, on
            )
            _wait_stores(t)
            tl.debug_barrier()
        packed = tl.sum(tl.where(rl[:, None] == lane[None, :], packed[:, None], 0), 0)
        packed |= tag.to(tl.int64) << 49
        slot = ((j * TP + rank) * T + t) * MAX_ROWS + lane
        push_to_peers(p0, p1, p2, p3, p4, p5, p6, p7, TP, slot, packed, lane >= 0)
        if j + 1 < STEPS:
            _stage(
                p0, p1, p2, p3, p4, p5, p6, p7, TP, rank, MAIL_BYTES, row, logits2, on
            )
            # the next step's base logits and noise while the words travel
            base2 = tl.load(
                base_ptr + (rl[:, None] * STEPS + j + 1) * base_stride + v[None, :],
                mask=mask2,
                other=0.0,
            )
            noise2 = _gumbel(
                spec_step_seed(_at(seed2, sp, j + 1), j + 1)[:, None],
                (_at(pos2, sp, j + 1) - 1)[:, None],
                gid[None, :],
            )
        at = mail + (j * TP * T + word[:, None]) * MAX_ROWS + rl[None, :]
        got = tl.load(at, cache_modifier=".cv", volatile=True)
        pending = tl.sum(((got >> 49) != tag).to(tl.int32))
        polls = 0
        while (pending > 0) & (polls < MAX_POLLS):
            got = tl.load(at, cache_modifier=".cv", volatile=True)
            pending = tl.sum(((got >> 49) != tag).to(tl.int32))
            polls += 1
        trap_on_timeout(pending)
        win = tl.max(got & ((1 << 49) - 1), axis=0)
        prev = tl.where(live, 0x1FFFF - (win & 0x1FFFF), 0)
        if t == 0:
            tl.store(tokens_ptr + rl * tokens_stride + j, prev, mask=live)
    # the peers' shards of every step, from this rank's staging into its cache
    pp = tl.arange(0, TP)[:, None, None]
    src = pp * nvalid + v[None, None, :]
    m = (pp != rank) & (sp[None, :, None] < STEPS) & vmask[None, None, :]
    for r in range(ROWS):
        req_r = tl.sum(tl.where(rl[:, None] == r, req2, 0), axis=0)[None, :, None]
        srow = (parity * MAX_ROWS + r) * STEPS + sp[None, :, None]
        x = tl.load(
            staged + srow * VOCAB + src, mask=m & (req_r >= 0), cache_modifier=".cv"
        )
        cell = req_r * cache_stride0 + sp[None, :, None] * cache_stride1 + src
        tl.store(cache_ptr + cell, x, mask=m & (req_r >= 0))
    old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        tl.store(done_ptr, 0)
        tl.store(epoch_ptr, epoch + 1)


def _launch(kernel, grid, args, meta, compiled: set, group) -> None:
    """`kernel[grid](*args, **meta)`. A row count's first launch compiles on
    every rank first: a rank still compiling would leave its peers' bounded
    polls to run out."""
    if meta["ROWS"] not in compiled:
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import tp_agree

        kernel.warmup(*args, grid=grid, **meta)
        tp_agree(True, group)
        compiled.add(meta["ROWS"])
    kernel[grid](*args, **meta)


def geometry(tp: int, nvalid: int) -> tuple[int, int]:
    """(CTAs per rank, tiles per CTA) for a shard of `nvalid` token ids;
    `tp * CTAs` is a power of two."""
    assert tp >= 2 and _WORDS_PER_REQUEST % tp == 0, tp
    ctas = min(MAX_CTAS, _WORDS_PER_REQUEST // tp)
    return ctas, triton.cdiv(nvalid, ctas * TILE)


class ShardedMarkovHead:
    """This rank's mailbox, the peers' addresses and the epoch/done words. Built
    at the same point on every TP rank (the handshake is collective)."""

    def __init__(
        self,
        group,
        rank: int,
        tp: int,
        device: torch.device,
        vocab_start: int,
        nvalid: int,
        steps: int,
    ):
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        self.tp, self.rank, self.steps = tp, rank, steps
        self.group, self.compiled = group, set()
        self.vocab_start, self.nvalid = vocab_start, nvalid
        self.ctas, self.sub = geometry(tp, nvalid)
        self.tile = TILE
        self.lanes = MAX_ROWS  # request lanes of a mailbox word group
        words = steps * tp * self.ctas * self.lanes
        self.peer = PeerBuffer(words * 8, group, rank, tp, device)
        assert self.peer.bytes is not None
        self.mail = self.peer.bytes.view(torch.int64)
        # the kernel's p0 .. p7
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        self.mail.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.done = torch.zeros(1, dtype=torch.int32, device=device)
        # nobody may launch before every rank zeroed its mailbox
        torch.accelerator.synchronize()
        tp_agree(True, group)

    def launch(
        self,
        local_logits: torch.Tensor,  # [rows * steps, >= nvalid] bf16
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        rows: int,
    ) -> None:
        assert 1 <= rows <= MAX_ROWS and local_logits.shape[0] == rows * self.steps
        assert local_logits.dtype == torch.bfloat16 and local_logits.stride(1) == 1
        rank_r = markov_w1.shape[1]
        args = (
            local_logits,
            local_logits.stride(0),
            markov_w1,
            markov_w2,
            input_ids,
            anchor_idx,
            draft_tokens,
            draft_tokens.stride(0),
            self.mail,
            *self.addresses,
            self.epoch,
            self.done,
            self.rank,
            self.vocab_start,
            self.nvalid,
        )
        meta = dict(
            ROWS=rows,
            STEPS=self.steps,
            RANK=rank_r,
            TP=self.tp,
            T=self.ctas,
            TILE=self.tile,
            SUB=self.sub,
            RS=triton.next_power_of_2(rows),
            KC=64,
            MAX_POLLS=_MAX_POLLS,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
        _launch(
            _markov_head_kernel, (self.ctas,), args, meta, self.compiled, self.group
        )

    def close(self) -> None:
        self.peer.close()


class ShardedMarkovSampler:
    """The probabilistic chain's peer buffer (mailbox, then the staged logits
    of two launch parities), the peers' addresses and the epoch/done words.
    Built at the same point on every TP rank (the handshake is collective).

    Rank p holds token ids [p * nvalid, (p + 1) * nvalid) of a `vocab` of
    `tp * nvalid`; `T` = 512 / tp CTAs of SAMPLE_TILE token ids each cover
    a shard. A launch writes its staged logits into the peers' buffers at the
    parity of its epoch: a rank can only reach the launch after next once
    every peer finished copying this one's (a launch ends after every peer's
    last word, which a peer sends in a launch that follows its previous one).
    """

    def __init__(
        self,
        group,
        rank: int,
        tp: int,
        device: torch.device,
        nvalid: int,
        steps: int,
    ):
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        self.tp, self.rank, self.steps = tp, rank, steps
        self.group, self.compiled = group, set()
        self.nvalid, self.vocab = nvalid, tp * nvalid
        self.ctas = _WORDS_PER_REQUEST // tp
        assert self.ctas * SAMPLE_TILE >= nvalid
        # the inverted token id field of a word (17 bits) covers every tile
        assert (tp - 1) * nvalid + self.ctas * SAMPLE_TILE <= 1 << 17
        words = steps * tp * self.ctas * MAX_ROWS
        assert words * 8 <= _MAIL_BYTES
        staged = 2 * MAX_ROWS * steps * self.vocab * 2
        self.peer = PeerBuffer(_MAIL_BYTES + staged, group, rank, tp, device)
        assert self.peer.bytes is not None
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        self.peer.bytes[:_MAIL_BYTES].zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.done = torch.zeros(1, dtype=torch.int32, device=device)
        # nobody may launch before every rank zeroed its mailbox
        torch.accelerator.synchronize()
        tp_agree(True, group)

    def launch(
        self,
        local_logits: torch.Tensor,  # [rows * steps, >= nvalid] bf16
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        cache: torch.Tensor,  # draft_logits.values [max_num_reqs, steps, vocab]
        idx_map: torch.Tensor,  # [rows, steps]
        sample_pos: torch.Tensor,  # [rows, steps]
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        rows: int,
    ) -> None:
        assert 1 <= rows <= MAX_ROWS and local_logits.shape[0] == rows * self.steps
        assert local_logits.dtype == torch.bfloat16 and local_logits.stride(1) == 1
        assert cache.dtype == torch.bfloat16 and cache.stride(2) == 1
        assert cache.shape[1:] == (self.steps, self.vocab)
        assert idx_map.stride(1) == 1 and sample_pos.stride(1) == 1
        args = (
            local_logits,
            local_logits.stride(0),
            markov_w1,
            markov_w2,
            input_ids,
            anchor_idx,
            draft_tokens,
            draft_tokens.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            idx_map,
            idx_map.stride(0),
            sample_pos,
            sample_pos.stride(0),
            temperature,
            seeds,
            self.peer.bytes,
            *self.addresses,
            self.epoch,
            self.done,
            self.rank,
            self.nvalid,
        )
        meta = dict(
            ROWS=rows,
            STEPS=self.steps,
            RANK=markov_w1.shape[1],
            TP=self.tp,
            T=self.ctas,
            TILE=SAMPLE_TILE,
            KC=SAMPLE_K_CHUNK,
            RS=triton.next_power_of_2(rows),
            SP=triton.next_power_of_2(self.steps),
            MAX_ROWS=MAX_ROWS,
            VOCAB=self.vocab,
            MAIL_BYTES=_MAIL_BYTES,
            MAX_POLLS=_MAX_POLLS,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
        _launch(
            _markov_sample_kernel, (self.ctas,), args, meta, self.compiled, self.group
        )

    def close(self) -> None:
        self.peer.close()


# ---------------------------------------------------------------- the hook
def _why_not(spec, num_reqs: int) -> str | None:
    """Why this step takes vLLM's own sampling, or None. Must agree on every TP
    rank, since the launches wait for each other."""
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
    from vllm.platforms.rocm import get_cdna_version

    if not monokernel_cdna3_or_4() or get_cdna_version() != 4:
        return "not --monokernel on gfx950"
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return "no Markov head"
    if getattr(model, "lm_head", None) is None:
        return "no lm_head"
    tp = get_tensor_model_parallel_world_size()
    if tp not in (2, 4, 8):
        return f"TP {tp}"
    if spec.draft_watermarker is not None:
        return "a draft watermarker"
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head:
        return "the confidence head"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    if not 1 <= num_reqs <= MAX_ROWS:
        return f"{num_reqs} requests"
    if spec.num_speculative_steps > 8:
        return f"{spec.num_speculative_steps} draft steps"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    if w1.shape[1] != w2.shape[1] or w1.shape[1] % 64:
        return "Markov rank"
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weight layout"
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    lm_head, lp = model.lm_head, model.logits_processor
    if not isinstance(lm_head.quant_method, UnquantizedEmbeddingMethod):
        return "a quantized lm_head"
    if lm_head.tp_size != tp or lm_head.weight.dtype != torch.bfloat16:
        return "lm_head layout"
    if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input:
        return "logits soft cap or scale"
    if lp.head_dtype not in (None, torch.bfloat16):
        return "a head_dtype"
    if spec.draft_logits is not None:
        return _why_not_sampled(spec, tp)
    return None


def _why_not_sampled(spec, tp: int) -> str | None:
    """Why probabilistic drafts take ops/fused_markov.py, or None."""
    cache = spec.draft_logits
    if cache.row_mapping is not None:
        return "a batch-sharded draft logits cache"
    if cache.values.dtype != torch.bfloat16:
        return f"a {cache.values.dtype} draft logits cache"
    if spec.use_fp64_gumbel:
        return "fp64 Gumbel noise"
    model = spec.model
    head = model.model.markov_head
    vocab = cache.values.shape[-1]
    shard = model.lm_head.shard_indices
    if (
        vocab % tp
        or model.logits_processor.org_vocab_size != vocab
        or shard.num_org_elements != vocab // tp
        or shard.num_elements_padded != vocab // tp
    ):
        return f"a vocabulary of {vocab} for {tp} ranks"
    w1 = head.markov_w1.weight
    if w1.shape[1] != 4 * SAMPLE_K_CHUNK:
        return "Markov rank"
    if min(w1.shape[0], head.markov_w2.weight.shape[0]) < vocab:
        return "Markov head rows"
    return None


def _build(spec) -> ShardedMarkovHead:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    model = spec.model
    idx = model.lm_head.shard_indices
    start = idx.org_vocab_start_index
    end = min(idx.org_vocab_end_index, model.logits_processor.org_vocab_size)
    head = ShardedMarkovHead(
        get_tp_group().cpu_group,
        get_tensor_model_parallel_rank(),
        get_tensor_model_parallel_world_size(),
        spec.device,
        start,
        end - start,
        spec.num_speculative_steps,
    )
    logger.info(
        "DSpark sharded Markov head: %d ranks x %d CTAs, %d token ids a rank "
        "(from %d), %d steps",
        head.tp, head.ctas, head.nvalid, start, head.steps,
    )  # fmt: skip
    return head


def _build_sampler(spec) -> ShardedMarkovSampler:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    tp = get_tensor_model_parallel_world_size()
    sampler = ShardedMarkovSampler(
        get_tp_group().cpu_group,
        get_tensor_model_parallel_rank(),
        tp,
        spec.device,
        spec.draft_logits.values.shape[-1] // tp,
        spec.num_speculative_steps,
    )
    logger.info(
        "DSpark sharded Markov sampling: %d ranks x %d CTAs, %d token ids a "
        "rank, %d steps",
        sampler.tp, sampler.ctas, sampler.nvalid, sampler.steps,
    )  # fmt: skip
    return sampler


def sampled_rows(spec, num_reqs: int, head_hidden: torch.Tensor) -> torch.Tensor:
    """`head_hidden[spec.sample_indices[:rows]]`, as a slice where the sampled
    rows are consecutive."""
    n_spec = spec.num_speculative_steps
    anchor = getattr(spec, "sample_from_anchor", None)
    if anchor and spec.num_query_per_req == n_spec:
        return head_hidden[: num_reqs * n_spec]
    if anchor is not None and not anchor and num_reqs == 1:
        return head_hidden[1 : 1 + n_spec]
    return head_hidden[spec.sample_indices[: num_reqs * n_spec]]


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` with the sharded chain: greedy
    drafts by argmax, probabilistic ones by Gumbel-max with the draft logits
    cached for the rejection sampler. Returns False, having done nothing, when
    vLLM's sampling must run."""
    why = _why_not(spec, num_reqs)
    if why is not None:
        logger.debug_once("DSpark sharded Markov head off for a step: %s", why)
        return False
    sampled = spec.draft_logits is not None
    attr = "_sharded_markov_sampler" if sampled else "_sharded_markov"
    head = getattr(spec, attr, None)
    if head is None:
        if torch.cuda.is_current_stream_capturing():
            # the collective peer handshake cannot run inside graph capture
            logger.warning_once(
                "DSpark sharded Markov head first reached inside a CUDA graph "
                "capture: this step keeps vLLM's sampling"
            )
            return False
        head = _build_sampler(spec) if sampled else _build(spec)
        setattr(spec, attr, head)
    sample_hidden = sampled_rows(spec, num_reqs, head_hidden)
    local = spec.model.compute_draft_logits_shard(sample_hidden)
    markov = spec.model.model.markov_head
    if not sampled:
        head.launch(
            local,
            markov.markov_w1.weight,
            markov.markov_w2.weight,
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            spec.draft_tokens,
            num_reqs,
        )
        return True
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    head.launch(
        local,
        markov.markov_w1.weight,
        markov.markov_w2.weight,
        spec.input_buffers.input_ids,
        spec._anchor_idx,
        spec.draft_tokens,
        spec.draft_logits.values,
        spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
        spec.sample_pos[:num_sample].view(num_reqs, n_spec),
        spec.temperature,
        spec.seeds,
        num_reqs,
    )
    return True
