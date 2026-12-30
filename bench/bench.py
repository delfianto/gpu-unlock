#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""
GPU Unlock Benchmark & Silicon Census (Python + CUDA/cuBLAS + NVML -> CSV).

Measures both unlocks cleanly:
  1. Tensor Core Speed-Selector (SS0/SS1) unlock:
     - 8192^3 cuBLAS GEMM FP16 -> FP32 accumulate (CUBLAS_COMPUTE_32F)
     - 8192^3 cuBLAS GEMM BF16 -> FP32 accumulate (CUBLAS_COMPUTE_32F)
     - 8192^3 cuBLAS GEMM TF32 -> FP32 accumulate (CUBLAS_COMPUTE_32F_FAST_TF32)
     - 8192^3 cuBLAS GEMM FP16 -> FP16 accumulate (CUBLAS_COMPUTE_16F control:
       on a locked GeForce card, FP16_acc32 is ~0.5x FP16_acc16; unlocked ~1.0x)
  2. Ada GPC_OVR SM / TPC unlock (e.g. RTX 4080 76 -> 78 or 80 SMs):
     - Hardware PTX %smid / %nsmid census across all SMs + bit-exact ALU check
     - Tail-wave-free grid = 59,280 blocks = lcm(76, 78, 80) * 1:
       * fp32_fma   (CUDA core FP32 throughput, TFLOPS)
       * int32_mad  (INT32 ALU throughput, TOPS)
       * smem_bw    (Per-SM shared memory SRAM bandwidth, TB/s)
       * vram_bw    (256 MiB GDDR6X bandwidth control, GB/s)

Tip for A/B testing a +2.63% (76 -> 78 SM) unlock without GPU Boost clock noise:
  sudo nvidia-smi -i 0 -lgc 2100,2100 -lmc 11201,11201
  python3 bench/bench.py --tag 76sm-locked-clk
  # (after rebooting with sm-unlock)
  sudo nvidia-smi -i 0 -lgc 2100,2100 -lmc 11201,11201
  python3 bench/bench.py --tag 78sm-locked-clk
  sudo nvidia-smi -i 0 -rgc -rmc
  python3 bench/bench.py --compare
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast, final

BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / ".cache"
DEFAULT_CSV = BENCH_DIR / "results.csv"

# 59,280 = lcm(76, 78, 80): divides 76 (780), 78 (760), and 80 (741) with 0 remainder.
LCM_GRID_4080 = 59280

CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) return -(int)err; \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) return -1000 - (int)st; \
} while (0)

__global__ void k_sm_census_verify(uint32_t *smids, uint32_t *nsmids, uint32_t *bad_count) {
    uint32_t smid = 0, nsmid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    asm volatile("mov.u32 %0, %%nsmid;" : "=r"(nsmid));
    if (threadIdx.x == 0) {
        smids[blockIdx.x] = smid;
        nsmids[blockIdx.x] = nsmid;
    }

    /* Bit-exact FP32 + INT32 sanity check across every thread on every active SM. */
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc_i = tid ^ 0x9e3779b9u;
    float acc_f = (float)(tid & 1023u) * 0.001953125f + 1.0f;
    float step = 0.5f;
    #pragma unroll 1
    for (int i = 0; i < 256; i++) {
        acc_i = acc_i * 1664525u + 1013904223u;
        acc_f = __fmaf_rn(acc_f, 1.0009765625f, step);
    }

    uint32_t ref_i = tid ^ 0x9e3779b9u;
    float ref_f = (float)(tid & 1023u) * 0.001953125f + 1.0f;
    for (int i = 0; i < 256; i++) {
        ref_i = ref_i * 1664525u + 1013904223u;
        ref_f = __fmaf_rn(ref_f, 1.0009765625f, step);
    }
    if (acc_i != ref_i || __float_as_uint(acc_f) != __float_as_uint(ref_f)) {
        atomicAdd(bad_count, 1u);
    }
}

/* 8 independent FP32 accumulators x 2 FMA ops = 16 FLOPs per inner loop step per thread. */
__global__ void k_fp32_fma(float *out, float a_val, float b_val, int iters) {
    float r0 = a_val + (float)threadIdx.x * 1e-6f;
    float r1 = r0 + 0.1f, r2 = r0 + 0.2f, r3 = r0 + 0.3f;
    float r4 = r0 + 0.4f, r5 = r0 + 0.5f, r6 = r0 + 0.6f, r7 = r0 + 0.7f;
    #pragma unroll 4
    for (int i = 0; i < iters; i++) {
        r0 = __fmaf_rn(r0, a_val, b_val);
        r1 = __fmaf_rn(r1, a_val, b_val);
        r2 = __fmaf_rn(r2, a_val, b_val);
        r3 = __fmaf_rn(r3, a_val, b_val);
        r4 = __fmaf_rn(r4, a_val, b_val);
        r5 = __fmaf_rn(r5, a_val, b_val);
        r6 = __fmaf_rn(r6, a_val, b_val);
        r7 = __fmaf_rn(r7, a_val, b_val);
    }
    if (r0 == -1234567.0f) {
        out[blockIdx.x] = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
    }
}

/* 8 independent INT32 accumulators x 2 ops (mul+add) = 16 INT32 ops per inner loop step. */
__global__ void k_int32_mad(uint32_t *out, uint32_t mul_v, uint32_t add_v, int iters) {
    uint32_t r0 = threadIdx.x + 1u;
    uint32_t r1 = r0 + 3u, r2 = r0 + 5u, r3 = r0 + 7u;
    uint32_t r4 = r0 + 11u, r5 = r0 + 13u, r6 = r0 + 17u, r7 = r0 + 19u;
    #pragma unroll 4
    for (int i = 0; i < iters; i++) {
        r0 = r0 * mul_v + add_v;
        r1 = r1 * mul_v + add_v;
        r2 = r2 * mul_v + add_v;
        r3 = r3 * mul_v + add_v;
        r4 = r4 * mul_v + add_v;
        r5 = r5 * mul_v + add_v;
        r6 = r6 * mul_v + add_v;
        r7 = r7 * mul_v + add_v;
    }
    if (r0 == 0xdeadbeefu) {
        out[blockIdx.x] = r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7;
    }
}

/* Per-SM shared memory bandwidth: 128-bit (16B) volatile PTX ld.shared.v4.u32 loads
 * so ptxas cannot hoist constant shared-memory reads into registers. */
__global__ void k_smem_bw(uint32_t *out, int iters) {
    __shared__ uint4 smem[1024]; /* 16 KiB */
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        uint32_t v = idx + 1u;
        smem[idx] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
    __syncthreads();

    uint32_t acc = 0;
    uint32_t base = threadIdx.x;
    uint32_t smem_ptr = (uint32_t)__cvta_generic_to_shared(smem);
    #pragma unroll 4
    for (int i = 0; i < iters; i++) {
        uint32_t x0, y0, z0, w0, x1, y1, z1, w1;
        uint32_t addr0 = smem_ptr + (((base + 0u) & 1023u) << 4);
        uint32_t addr1 = smem_ptr + (((base + 512u) & 1023u) << 4);
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x0), "=r"(y0), "=r"(z0), "=r"(w0) : "r"(addr0));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x1), "=r"(y1), "=r"(z1), "=r"(w1) : "r"(addr1));
        acc ^= (x0 + y0 + z0 + w0) ^ (x1 + y1 + z1 + w1);
        base = (base + 32u) & 1023u;
    }
    if (acc == 0x7fffffffu) {
        out[blockIdx.x] = acc;
    }
}

/* 128-bit vectorized VRAM copy (read 16B + write 16B = 32B transferred per uint4). */
__global__ void k_vram_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n_vec) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_vram_init(uint4 *buf, size_t n_vec) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint32_t v = (uint32_t)(i * 2654435761u);
        buf[i] = make_uint4(v, ~v, v ^ 0x55aa55aau, v + 17u);
    }
}

__global__ void k_vram_verify(const uint4 *buf, size_t n_vec, uint32_t *bad) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint32_t v = (uint32_t)(i * 2654435761u);
        uint4 got = buf[i];
        if (got.x != v || got.y != ~v || got.z != (v ^ 0x55aa55aau) || got.w != (v + 17u)) {
            atomicAdd(bad, 1u);
        }
    }
}

extern "C" {

int bench_census(int device, int blocks, int *out_cuda_sms, int *out_hw_nsmid,
                 int *out_unique_sms, int *out_min_smid, int *out_max_smid,
                 int *out_min_bocks_sm, int *out_max_blocks_sm,
                 int *out_major, int *out_minor, uint32_t *out_mismatches) {
    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    *out_cuda_sms = prop.multiProcessorCount;
    *out_major = prop.major;
    *out_minor = prop.minor;

    uint32_t *d_smids = nullptr, *d_nsmids = nullptr, *d_bad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_smids, blocks * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_nsmids, blocks * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(uint32_t)));

    k_sm_census_verify<<<blocks, 256>>>(d_smids, d_nsmids, d_bad);
    CHECK_CUDA(cudaDeviceSynchronize());

    uint32_t *h_smids = new uint32_t[blocks];
    uint32_t *h_nsmids = new uint32_t[blocks];
    uint32_t h_bad = 0;
    CHECK_CUDA(cudaMemcpy(h_smids, d_smids, blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_nsmids, d_nsmids, blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    uint32_t counts[512] = {0};
    int unique_cnt = 0;
    uint32_t max_nsmid = 0;
    int min_s = 512, max_s = -1;
    for (int i = 0; i < blocks; i++) {
        uint32_t s = h_smids[i];
        if (s < 512) {
            if (counts[s] == 0) unique_cnt++;
            counts[s]++;
            if ((int)s < min_s) min_s = (int)s;
            if ((int)s > max_s) max_s = (int)s;
        }
        if (h_nsmids[i] > max_nsmid) max_nsmid = h_nsmids[i];
    }

    int min_blk = blocks, max_blk = 0;
    for (int s = 0; s < 512; s++) {
        if (counts[s] > 0) {
            if ((int)counts[s] < min_blk) min_blk = (int)counts[s];
            if ((int)counts[s] > max_blk) max_blk = (int)counts[s];
        }
    }
    if (unique_cnt == 0) {
        min_s = 0;
        max_s = 0;
        min_blk = 0;
    }

    *out_hw_nsmid = (int)max_nsmid;
    *out_unique_sms = unique_cnt;
    *out_min_smid = min_s;
    *out_max_smid = max_s;
    *out_min_bocks_sm = min_blk;
    *out_max_blocks_sm = max_blk;
    *out_mismatches = h_bad;

    delete[] h_smids;
    delete[] h_nsmids;
    cudaFree(d_smids);
    cudaFree(d_nsmids);
    cudaFree(d_bad);
    return 0;
}

int bench_micro(int device, int kind, int grid, int block, int inner_iters,
                int warmup, int repeats, float *out_ms) {
    CHECK_CUDA(cudaSetDevice(device));
    void *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)grid * sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto launch = [&]() {
        if (kind == 0)
            k_fp32_fma<<<grid, block>>>((float *)d_out, 1.000001f, 0.000001f, inner_iters);
        else if (kind == 1)
            k_int32_mad<<<grid, block>>>((uint32_t *)d_out, 1664525u, 1013904223u, inner_iters);
        else if (kind == 2)
            k_smem_bw<<<grid, block>>>((uint32_t *)d_out, inner_iters);
    };

    for (int w = 0; w < warmup; w++) launch();
    CHECK_CUDA(cudaDeviceSynchronize());

    for (int r = 0; r < repeats; r++) {
        CHECK_CUDA(cudaEventRecord(ev0));
        launch();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&out_ms[r], ev0, ev1));
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_out);
    return 0;
}

int bench_vram(int device, size_t bytes, int warmup, int repeats,
               float *out_ms, uint32_t *out_mismatches) {
    CHECK_CUDA(cudaSetDevice(device));
    size_t n_vec = bytes / sizeof(uint4);
    uint4 *d_src = nullptr, *d_dst = nullptr;
    uint32_t *d_bad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, n_vec * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_dst, n_vec * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(uint32_t)));

    int grid = 4740; /* multiple of 76/78/80-friendly wave size */
    k_vram_init<<<grid, 256>>>(d_src, n_vec);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (int w = 0; w < warmup; w++) k_vram_copy<<<grid, 256>>>(d_src, d_dst, n_vec);
    CHECK_CUDA(cudaDeviceSynchronize());

    for (int r = 0; r < repeats; r++) {
        CHECK_CUDA(cudaEventRecord(ev0));
        k_vram_copy<<<grid, 256>>>(d_src, d_dst, n_vec);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&out_ms[r], ev0, ev1));
    }

    k_vram_verify<<<grid, 256>>>(d_dst, n_vec, d_bad);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out_mismatches, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_bad);
    return 0;
}

/*
 * mode 0: FP16 inputs/outputs, FP32 accumulate (CUBLAS_COMPUTE_32F)       <- GeForce 1/2 cap target
 * mode 1: BF16 inputs/outputs, FP32 accumulate (CUBLAS_COMPUTE_32F)       <- GeForce 1/2 cap target
 * mode 2: FP32 inputs/outputs, TF32 MMA + FP32 acc (COMPUTE_32F_FAST_TF32)<- GeForce 1/2 cap target
 * mode 3: FP16 inputs/outputs, FP16 accumulate (CUBLAS_COMPUTE_16F)       <- Uncapped reference control
 */
int bench_cublas_gemm(int device, int mode, int n, int warmup, int repeats, float *out_ms) {
    CHECK_CUDA(cudaSetDevice(device));
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    size_t elem = (size_t)n * (size_t)n;
    size_t elem_bytes = (mode == 2) ? sizeof(float) : sizeof(uint16_t);
    void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, elem * elem_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, elem * elem_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, elem * elem_bytes));
    /* Non-zero deterministic fill (0x3800 = 0.5 in FP16, ~0.00003 in BF16, normal sub-1 float in FP32) */
    CHECK_CUDA(cudaMemset(d_a, 0x38, elem * elem_bytes));
    CHECK_CUDA(cudaMemset(d_b, 0x38, elem * elem_bytes));
    CHECK_CUDA(cudaMemset(d_c, 0x00, elem * elem_bytes));

    cudaDataType_t dtype = CUDA_R_16F;
    cublasComputeType_t ctype = CUBLAS_COMPUTE_32F;
    float alpha_f = 1.0f, beta_f = 0.0f;
    __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
    const void *alpha = &alpha_f, *beta = &beta_f;

    if (mode == 0) {
        dtype = CUDA_R_16F;
        ctype = CUBLAS_COMPUTE_32F;
    } else if (mode == 1) {
        dtype = CUDA_R_16BF;
        ctype = CUBLAS_COMPUTE_32F;
    } else if (mode == 2) {
        dtype = CUDA_R_32F;
        ctype = CUBLAS_COMPUTE_32F_FAST_TF32;
    } else {
        dtype = CUDA_R_16F;
        ctype = CUBLAS_COMPUTE_16F;
        alpha = &alpha_h;
        beta = &beta_h;
    }

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto run_once = [&]() -> cublasStatus_t {
        return cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            n, n, n,
                            alpha,
                            d_a, dtype, n,
                            d_b, dtype, n,
                            beta,
                            d_c, dtype, n,
                            ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };

    for (int w = 0; w < warmup; w++) {
        CHECK_CUBLAS(run_once());
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    for (int r = 0; r < repeats; r++) {
        CHECK_CUDA(cudaEventRecord(ev0));
        CHECK_CUBLAS(run_once());
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&out_ms[r], ev0, ev1));
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cublasDestroy(handle);
    return 0;
}

} /* extern "C" */
"""

CSV_FIELDS = [
    "timestamp_utc",
    "tag",
    "hostname",
    "kernel",
    "driver_version",
    "gpu_index",
    "gpu_name",
    "pci_bdf",
    "vbios",
    "cuda_sms",
    "hw_nsmid",
    "active_unique_sms",
    "verify_mismatches",
    "gfx_clock_mhz",
    "mem_clock_mhz",
    "power_w",
    "power_limit_w",
    "temp_c",
    "throttle_hex",
    "benchmark",
    "unit",
    "median",
    "mean",
    "best",
    "std",
    "median_ms",
]

type CIntPtr = ctypes._Pointer[ctypes.c_int]  # pyright: ignore[reportPrivateUsage]
type CUint32Ptr = ctypes._Pointer[ctypes.c_uint32]  # pyright: ignore[reportPrivateUsage]
type CUint64Ptr = ctypes._Pointer[ctypes.c_uint64]  # pyright: ignore[reportPrivateUsage]
type CFloatPtr = ctypes._Pointer[ctypes.c_float]  # pyright: ignore[reportPrivateUsage]
type CVoidPtrPtr = ctypes._Pointer[ctypes.c_void_p]  # pyright: ignore[reportPrivateUsage]


class _CuInitFn(Protocol):
    def __call__(self, flags: int, /) -> int: ...


class _CuDeviceGetFn(Protocol):
    def __call__(self, dev: CIntPtr, ordinal: int, /) -> int: ...


class _CuDeviceGetAttrFn(Protocol):
    def __call__(self, pi: CIntPtr, attrib: int, dev: ctypes.c_int, /) -> int: ...


class _BenchCensusFn(Protocol):
    def __call__(
        self,
        device: int,
        blocks: int,
        out_cuda_sms: CIntPtr,
        out_hw_nsmid: CIntPtr,
        out_unique_sms: CIntPtr,
        out_min_smid: CIntPtr,
        out_max_smid: CIntPtr,
        out_min_blocks_sm: CIntPtr,
        out_max_blocks_sm: CIntPtr,
        out_major: CIntPtr,
        out_minor: CIntPtr,
        out_mismatches: CUint32Ptr,
        /,
    ) -> int: ...


@final
@dataclass(frozen=True)
class CensusResult:
    cuda_sms: int
    hw_nsmid: int
    unique_sms: int
    min_smid: int
    max_smid: int
    min_blocks_per_sm: int
    max_blocks_per_sm: int
    major: int
    minor: int
    mismatches: int

    @property
    def contiguous(self) -> bool:
        return (
            self.unique_sms > 0
            and self.min_smid == 0
            and self.max_smid == self.unique_sms - 1
        )

    @property
    def consistent(self) -> bool:
        return (
            self.cuda_sms == self.hw_nsmid
            and self.cuda_sms == self.unique_sms
            and self.mismatches == 0
        )

    @property
    def cores_per_sm(self) -> int:
        if self.major == 7:
            return 64
        if self.major == 8 and self.minor == 0:
            return 64
        return 128


@final
@dataclass(frozen=True)
class SkuSpec:
    die: str
    stock_sms: int
    full_die_sms: int


KNOWN_SKUS: dict[int, SkuSpec] = {
    # Ada Lovelace (RTX 40-series & Workstation)
    0x2684: SkuSpec("AD102", 128, 144),  # RTX 4090
    0x2685: SkuSpec("AD102", 114, 144),  # RTX 4090 D
    0x2689: SkuSpec("AD102", 66, 144),  # RTX 4070 Ti SUPER (AD102)
    0x26B1: SkuSpec("AD102", 142, 144),  # RTX 6000 Ada
    0x2702: SkuSpec("AD103", 80, 80),  # RTX 4080 SUPER
    0x2704: SkuSpec("AD103", 76, 80),  # RTX 4080
    0x2705: SkuSpec("AD103", 66, 80),  # RTX 4070 Ti SUPER (AD103)
    0x2730: SkuSpec("AD103", 76, 80),  # RTX 5000 Ada Laptop
    0x2757: SkuSpec("AD103", 76, 80),  # RTX 4090 Laptop
    0x2782: SkuSpec("AD104", 60, 60),  # RTX 4070 Ti
    0x2783: SkuSpec("AD104", 56, 60),  # RTX 4070 SUPER
    0x2786: SkuSpec("AD104", 46, 60),  # RTX 4070
    0x2803: SkuSpec("AD106", 34, 36),  # RTX 4060 Ti 8GB
    0x2805: SkuSpec("AD106", 34, 36),  # RTX 4060 Ti 16GB
    0x2882: SkuSpec("AD107", 24, 24),  # RTX 4060
    # Ampere (common SKUs incl. secondary RTX 3060)
    0x2204: SkuSpec("GA102", 82, 84),  # RTX 3090
    0x2206: SkuSpec("GA102", 68, 84),  # RTX 3080 10GB
    0x2208: SkuSpec("GA102", 80, 84),  # RTX 3080 Ti
    0x220A: SkuSpec("GA102", 70, 84),  # RTX 3080 12GB
    0x2216: SkuSpec("GA102", 68, 84),  # RTX 3080 LHR
    0x2487: SkuSpec("GA104", 28, 48),  # RTX 3060 (GA104)
    0x2503: SkuSpec("GA106", 28, 30),  # RTX 3060
    0x2504: SkuSpec("GA106", 28, 30),  # RTX 3060 LHR
}


class _BenchMicroFn(Protocol):
    def __call__(
        self,
        device: int,
        kind: int,
        grid: int,
        block: int,
        inner_iters: int,
        warmup: int,
        repeats: int,
        out_ms: CFloatPtr,
        /,
    ) -> int: ...


class _BenchVramFn(Protocol):
    def __call__(
        self,
        device: int,
        nbytes: int,
        warmup: int,
        repeats: int,
        out_ms: CFloatPtr,
        out_mismatches: CUint32Ptr,
        /,
    ) -> int: ...


class _BenchGemmFn(Protocol):
    def __call__(
        self,
        device: int,
        mode: int,
        n: int,
        warmup: int,
        repeats: int,
        out_ms: CFloatPtr,
        /,
    ) -> int: ...


class _NvmlNoArgFn(Protocol):
    def __call__(self) -> int: ...


class _NvmlStrFn(Protocol):
    def __call__(self, buf: ctypes.Array[ctypes.c_char], length: int, /) -> int: ...


class _NvmlGetHandleFn(Protocol):
    def __call__(self, index: int, handle: CVoidPtrPtr, /) -> int: ...


class _NvmlDevStrFn(Protocol):
    def __call__(
        self, handle: ctypes.c_void_p, buf: ctypes.Array[ctypes.c_char], length: int, /
    ) -> int: ...


class _NvmlDevPciFn(Protocol):
    def __call__(
        self, handle: ctypes.c_void_p, pci: ctypes.Array[ctypes.c_char], /
    ) -> int: ...


class _NvmlDevEnumUintFn(Protocol):
    def __call__(
        self, handle: ctypes.c_void_p, kind: int, out: CUint32Ptr, /
    ) -> int: ...


class _NvmlDevUintFn(Protocol):
    def __call__(self, handle: ctypes.c_void_p, out: CUint32Ptr, /) -> int: ...


class _NvmlDevU64Fn(Protocol):
    def __call__(self, handle: ctypes.c_void_p, out: CUint64Ptr, /) -> int: ...


def detect_compute_arch(device: int) -> str:
    cuda = ctypes.CDLL("libcuda.so.1")
    cu_init = cast(_CuInitFn, cast(object, cuda.cuInit))
    cu_dev_get = cast(_CuDeviceGetFn, cast(object, cuda.cuDeviceGet))
    cu_get_attr = cast(_CuDeviceGetAttrFn, cast(object, cuda.cuDeviceGetAttribute))

    if cu_init(0) != 0:
        raise RuntimeError("cuInit(0) failed")
    dev = ctypes.c_int()
    if cu_dev_get(ctypes.pointer(dev), device) != 0:
        raise RuntimeError(f"cuDeviceGet({device}) failed")
    major, minor = ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR=75, MINOR=76
    _ = cu_get_attr(ctypes.pointer(major), 75, dev)
    _ = cu_get_attr(ctypes.pointer(minor), 76, dev)
    return f"sm_{major.value}{minor.value}"


@final
class CudaBenchLib:
    _census: _BenchCensusFn
    _micro: _BenchMicroFn
    _vram: _BenchVramFn
    _gemm: _BenchGemmFn

    def __init__(self, device: int) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        arch = detect_compute_arch(device)
        digest = hashlib.sha256((arch + "\n" + CUDA_SOURCE).encode()).hexdigest()[:12]
        so_path = CACHE_DIR / f"libgubench_{arch}_{digest}.so"
        cu_path = CACHE_DIR / f"gubench_{arch}_{digest}.cu"

        if not so_path.exists():
            _ = cu_path.write_text(CUDA_SOURCE)
            nvcc = os.environ.get("NVCC", "/opt/cuda/bin/nvcc")
            if not Path(nvcc).exists():
                nvcc = "nvcc"
            cmd = [
                nvcc,
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(cu_path),
                "-lcublas",
                "-o",
                str(so_path),
            ]
            print(
                f"[build] compiling CUDA benchmark kernel for {arch} -> {so_path.name} ..."
            )
            _ = subprocess.run(cmd, check=True)

        lib = ctypes.CDLL(str(so_path))
        lib.bench_census.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.bench_census.restype = ctypes.c_int

        lib.bench_micro.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.bench_micro.restype = ctypes.c_int

        lib.bench_vram.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.bench_vram.restype = ctypes.c_int

        lib.bench_cublas_gemm.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.bench_cublas_gemm.restype = ctypes.c_int

        self._census = cast(_BenchCensusFn, cast(object, lib.bench_census))
        self._micro = cast(_BenchMicroFn, cast(object, lib.bench_micro))
        self._vram = cast(_BenchVramFn, cast(object, lib.bench_vram))
        self._gemm = cast(_BenchGemmFn, cast(object, lib.bench_cublas_gemm))

    @staticmethod
    def _alloc_floats(repeats: int) -> tuple[ctypes.Array[ctypes.c_float], CFloatPtr]:
        buf = (ctypes.c_float * repeats)()
        ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))
        return buf, ptr

    @staticmethod
    def _floats_to_list(buf: ctypes.Array[ctypes.c_float]) -> list[float]:
        return list(memoryview(bytes(buf)).cast("f"))

    def census(self, device: int, blocks: int) -> CensusResult:
        cuda_sms = ctypes.c_int()
        hw_nsmid = ctypes.c_int()
        unique_sms = ctypes.c_int()
        min_smid = ctypes.c_int()
        max_smid = ctypes.c_int()
        min_blk = ctypes.c_int()
        max_blk = ctypes.c_int()
        major = ctypes.c_int()
        minor = ctypes.c_int()
        mismatches = ctypes.c_uint32()
        rc = self._census(
            device,
            blocks,
            ctypes.pointer(cuda_sms),
            ctypes.pointer(hw_nsmid),
            ctypes.pointer(unique_sms),
            ctypes.pointer(min_smid),
            ctypes.pointer(max_smid),
            ctypes.pointer(min_blk),
            ctypes.pointer(max_blk),
            ctypes.pointer(major),
            ctypes.pointer(minor),
            ctypes.pointer(mismatches),
        )
        if rc != 0:
            raise RuntimeError(f"bench_census failed ({rc})")
        return CensusResult(
            cuda_sms=cuda_sms.value,
            hw_nsmid=hw_nsmid.value,
            unique_sms=unique_sms.value,
            min_smid=min_smid.value,
            max_smid=max_smid.value,
            min_blocks_per_sm=min_blk.value,
            max_blocks_per_sm=max_blk.value,
            major=major.value,
            minor=minor.value,
            mismatches=int(mismatches.value),
        )

    def micro(
        self,
        device: int,
        kind: int,
        grid: int,
        block: int,
        inner_iters: int,
        warmup: int,
        repeats: int,
    ) -> list[float]:
        buf, ptr = self._alloc_floats(repeats)
        rc = self._micro(device, kind, grid, block, inner_iters, warmup, repeats, ptr)
        if rc != 0:
            raise RuntimeError(f"bench_micro(kind={kind}) failed ({rc})")
        return self._floats_to_list(buf)

    def vram(
        self, device: int, nbytes: int, warmup: int, repeats: int
    ) -> tuple[list[float], int]:
        buf, ptr = self._alloc_floats(repeats)
        bad = ctypes.c_uint32()
        rc = self._vram(device, nbytes, warmup, repeats, ptr, ctypes.pointer(bad))
        if rc != 0:
            raise RuntimeError(f"bench_vram failed ({rc})")
        return self._floats_to_list(buf), int(bad.value)

    def cublas_gemm(
        self, device: int, mode: int, n: int, warmup: int, repeats: int
    ) -> list[float]:
        buf, ptr = self._alloc_floats(repeats)
        rc = self._gemm(device, mode, n, warmup, repeats, ptr)
        if rc != 0:
            raise RuntimeError(f"bench_cublas_gemm(mode={mode}) failed ({rc})")
        return self._floats_to_list(buf)


@final
class NvmlProbe:
    """Direct ctypes binding to libnvidia-ml.so.1 (zero untyped third-party stubs)."""

    ok: bool
    driver: str
    name: str
    bdf: str
    vbios: str
    _handle: ctypes.c_void_p
    _get_clock: _NvmlDevEnumUintFn | None
    _get_power: _NvmlDevUintFn | None
    _get_plimit: _NvmlDevUintFn | None
    _get_temp: _NvmlDevEnumUintFn | None
    _get_throttle: _NvmlDevU64Fn | None

    def __init__(self, device: int) -> None:
        self.ok = False
        self.driver = "unknown"
        self.name = f"GPU-{device}"
        self.bdf = "unknown"
        self.vbios = "unknown"
        self._handle = ctypes.c_void_p()
        self._get_clock = None
        self._get_power = None
        self._get_plimit = None
        self._get_temp = None
        self._get_throttle = None

        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return

        nvml_init = cast(_NvmlNoArgFn, cast(object, lib.nvmlInit_v2))
        if nvml_init() != 0:
            return

        drv_buf = ctypes.create_string_buffer(80)
        get_drv = cast(_NvmlStrFn, cast(object, lib.nvmlSystemGetDriverVersion))
        if get_drv(drv_buf, 80) == 0:
            self.driver = bytes(drv_buf).split(b"\x00", 1)[0].decode()

        get_handle = cast(
            _NvmlGetHandleFn, cast(object, lib.nvmlDeviceGetHandleByIndex_v2)
        )
        if get_handle(device, ctypes.pointer(self._handle)) != 0:
            return

        str_buf = ctypes.create_string_buffer(96)
        get_name = cast(_NvmlDevStrFn, cast(object, lib.nvmlDeviceGetName))
        if get_name(self._handle, str_buf, 96) == 0:
            self.name = bytes(str_buf).split(b"\x00", 1)[0].decode()

        # nvmlPciInfo_t: busIdLegacy[16] @ +0, 5x uint32 @ +16..+36, busId[32] @ +36..+68
        pci_buf = ctypes.create_string_buffer(128)
        get_pci = cast(_NvmlDevPciFn, cast(object, lib.nvmlDeviceGetPciInfo_v3))
        if get_pci(self._handle, pci_buf) == 0:
            raw = bytes(pci_buf)
            bdf32 = raw[36:68].split(b"\x00", 1)[0].decode().lower()
            bdf16 = raw[0:16].split(b"\x00", 1)[0].decode().lower()
            self.bdf = bdf32 or bdf16

        get_vbios = cast(_NvmlDevStrFn, cast(object, lib.nvmlDeviceGetVbiosVersion))
        if get_vbios(self._handle, str_buf, 96) == 0:
            self.vbios = bytes(str_buf).split(b"\x00", 1)[0].decode()

        self._get_clock = cast(
            _NvmlDevEnumUintFn, cast(object, lib.nvmlDeviceGetClockInfo)
        )
        self._get_power = cast(
            _NvmlDevUintFn, cast(object, lib.nvmlDeviceGetPowerUsage)
        )
        self._get_plimit = cast(
            _NvmlDevUintFn, cast(object, lib.nvmlDeviceGetEnforcedPowerLimit)
        )
        self._get_temp = cast(
            _NvmlDevEnumUintFn, cast(object, lib.nvmlDeviceGetTemperature)
        )
        throttle_sym = getattr(
            lib,
            "nvmlDeviceGetCurrentClocksEventReasons",
            getattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None),
        )
        if throttle_sym is not None:
            self._get_throttle = cast(_NvmlDevU64Fn, throttle_sym)
        self.ok = True

    def sample(self) -> dict[str, str]:
        empty = {
            "gfx_clock_mhz": "",
            "mem_clock_mhz": "",
            "power_w": "",
            "power_limit_w": "",
            "temp_c": "",
            "throttle_hex": "",
        }
        if (
            not self.ok
            or self._get_clock is None
            or self._get_power is None
            or self._get_plimit is None
            or self._get_temp is None
        ):
            return empty

        gfx, mem = ctypes.c_uint32(), ctypes.c_uint32()
        pwr, lim, tmp = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        thr = ctypes.c_uint64()

        # NVML_CLOCK_GRAPHICS=0, NVML_CLOCK_MEM=2, NVML_TEMPERATURE_GPU=0
        _ = self._get_clock(self._handle, 0, ctypes.pointer(gfx))
        _ = self._get_clock(self._handle, 2, ctypes.pointer(mem))
        _ = self._get_power(self._handle, ctypes.pointer(pwr))
        _ = self._get_plimit(self._handle, ctypes.pointer(lim))
        _ = self._get_temp(self._handle, 0, ctypes.pointer(tmp))
        if self._get_throttle is not None:
            _ = self._get_throttle(self._handle, ctypes.pointer(thr))

        return {
            "gfx_clock_mhz": str(gfx.value),
            "mem_clock_mhz": str(mem.value),
            "power_w": f"{pwr.value / 1000.0:.1f}",
            "power_limit_w": f"{lim.value / 1000.0:.1f}",
            "temp_c": str(tmp.value),
            "throttle_hex": f"0x{thr.value:x}",
        }


def summarize_rates(
    times_ms: list[float], work_units: float
) -> tuple[float, float, float, float, float]:
    rates = [work_units / (t / 1000.0) for t in times_ms]
    med = statistics.median(rates)
    mean = statistics.fmean(rates)
    best = max(rates)
    std = statistics.stdev(rates) if len(rates) > 1 else 0.0
    med_ms = statistics.median(times_ms)
    return med, mean, best, std, med_ms


MATRIX_STATES = ("00-stock", "01-sm-unlock", "02-fp16-unlock", "03-all-unlock")
STAGE_ALIASES: dict[str, str] = {
    "00": "00-stock",
    "stock": "00-stock",
    "00-stock": "00-stock",
    "01": "01-sm-unlock",
    "sm-only": "01-sm-unlock",
    "sm-unlock": "01-sm-unlock",
    "01-sm-unlock": "01-sm-unlock",
    "02": "02-fp16-unlock",
    "fp16-only": "02-fp16-unlock",
    "fp16-unlock": "02-fp16-unlock",
    "02-fp16-unlock": "02-fp16-unlock",
    "03": "03-all-unlock",
    "all": "03-all-unlock",
    "all-unlock": "03-all-unlock",
    "fp16+sm": "03-all-unlock",
    "03-all-unlock": "03-all-unlock",
}


def _load_stage_or_csv_rows(csv_path: Path) -> tuple[list[dict[str, str]], str]:
    """Load rows from explicit csv_path if present, plus numbered stage CSVs in bench/."""
    candidates: list[Path] = []
    if csv_path != DEFAULT_CSV and csv_path.exists():
        candidates.append(csv_path)
    else:
        base_dir = csv_path.parent
        for st in MATRIX_STATES:
            p = base_dir / f"{st}.csv"
            if p.exists():
                candidates.append(p)
        if csv_path.exists() and csv_path not in candidates:
            candidates.append(csv_path)

    rows: list[dict[str, str]] = []
    for p in candidates:
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.append({k: (v or "") for k, v in r.items() if k is not None})
    label = ", ".join(p.name for p in candidates) if candidates else str(csv_path)
    return rows, label


def compare_csv(csv_path: Path, tag_a: str | None, tag_b: str | None) -> int:
    rows, source_label = _load_stage_or_csv_rows(csv_path)
    if not rows:
        print(f"No CSV rows found ({source_label})", file=sys.stderr)
        return 1

    if tag_a is not None:
        tag_a = STAGE_ALIASES.get(tag_a, tag_a)
    if tag_b is not None:
        tag_b = STAGE_ALIASES.get(tag_b, tag_b)

    tags: list[str] = []
    for r in rows:
        t = STAGE_ALIASES.get(r.get("tag", ""), r.get("tag", ""))
        if t and t not in tags:
            tags.append(t)
    if tag_a is None or tag_b is None:
        if len(tags) < 2:
            print(
                f"Need at least 2 distinct stages/tags in {source_label} to compare (found: {tags})",
                file=sys.stderr,
            )
            return 1
        tag_a = tag_a or tags[-2]
        tag_b = tag_b or tags[-1]

    by_tag: dict[str, dict[str, dict[str, str]]] = {tag_a: {}, tag_b: {}}
    for r in rows:
        rt = STAGE_ALIASES.get(r.get("tag", ""), r.get("tag", ""))
        rb = r.get("benchmark", "")
        if rt in by_tag and rb:
            by_tag[rt][rb] = r

    if not by_tag[tag_a] or not by_tag[tag_b]:
        print(
            f"Missing rows for tag '{tag_a}' or '{tag_b}' (available: {tags})",
            file=sys.stderr,
        )
        return 1

    any_a = next(iter(by_tag[tag_a].values()))
    any_b = next(iter(by_tag[tag_b].values()))
    print(f"=== A/B Comparison ({source_label}) ===")
    print(
        f"  A [{tag_a}]: {any_a['gpu_name']} | SMs={any_a['cuda_sms']} (active %smid={any_a['active_unique_sms']}) | driver={any_a['driver_version']}"
    )
    print(
        f"  B [{tag_b}]: {any_b['gpu_name']} | SMs={any_b['cuda_sms']} (active %smid={any_b['active_unique_sms']}) | driver={any_b['driver_version']}"
    )
    print()
    hdr = f"{'Benchmark':<24} {'Unit':<6} {tag_a:>14} {tag_b:>14} {'Delta':>10} {'Clk A/B (MHz)':>15}"
    print(hdr)
    print("-" * len(hdr))
    for bench, ra in by_tag[tag_a].items():
        rb_row = by_tag[tag_b].get(bench)
        if not rb_row:
            continue
        va = float(ra["median"])
        vb = float(rb_row["median"])
        pct = ((vb - va) / va * 100.0) if va else 0.0
        clks = f"{ra['gfx_clock_mhz']}/{rb_row['gfx_clock_mhz']}"
        print(
            f"{bench:<24} {ra['unit']:<6} {va:>14.3f} {vb:>14.3f} {pct:>+9.2f}% {clks:>15}"
        )
    return 0


def matrix_csv(csv_path: Path) -> int:
    rows, source_label = _load_stage_or_csv_rows(csv_path)
    if not rows:
        print(f"No CSV rows found ({source_label})", file=sys.stderr)
        return 1

    by_state: dict[str, dict[str, dict[str, str]]] = {s: {} for s in MATRIX_STATES}
    benches: list[str] = []
    for r in rows:
        st = STAGE_ALIASES.get(r.get("tag", ""), r.get("tag", ""))
        bn = r.get("benchmark", "")
        if st in by_state and bn:
            by_state[st][bn] = r
            if bn not in benches:
                benches.append(bn)

    present = [s for s in MATRIX_STATES if by_state[s]]
    if not present:
        print(
            f"No canonical stage tags ({', '.join(MATRIX_STATES)}) found in {source_label}.",
            file=sys.stderr,
        )
        return 1

    print(f"=== 4-Stage Evaluation Matrix ({source_label}) ===")
    for st in MATRIX_STATES:
        if by_state[st]:
            sample = next(iter(by_state[st].values()))
            print(
                f"  {st:<15}: SMs={sample['cuda_sms']} (active %smid={sample['active_unique_sms']}) | "
                + f"clk={sample['gfx_clock_mhz']} MHz | pl={sample['power_limit_w']} W | mismatches={sample['verify_mismatches']}"
            )
        else:
            print(f"  {st:<15}: [pending]")
    print()

    hdr = (
        f"{'Benchmark':<22} {'Unit':<6} {'00-stock':>10} "
        + f"{'01-sm-unlock':>19} {'02-fp16-unlock':>19} {'03-all-unlock':>19}"
    )
    print(hdr)
    print("-" * len(hdr))
    for bn in benches:
        unit = ""
        for st in present:
            if bn in by_state[st]:
                unit = by_state[st][bn]["unit"]
                break
        base_row = by_state["00-stock"].get(bn)
        base_val = float(base_row["median"]) if base_row else None

        cols: list[str] = []
        for st in MATRIX_STATES:
            cell_row = by_state[st].get(bn)
            if not cell_row:
                cols.append(f"{'n/a':>10}" if st == "00-stock" else f"{'n/a':>19}")
                continue
            val = float(cell_row["median"])
            if st == "00-stock":
                cols.append(f"{val:>10.2f}")
            elif base_val:
                pct = (val - base_val) / base_val * 100.0
                cols.append(f"{val:>9.2f} ({pct:>+7.2f}%)")
            else:
                cols.append(f"{val:>19.2f}")
        print(f"{bn:<22} {unit:<6} {cols[0]} {cols[1]} {cols[2]} {cols[3]}")
    return 0


def _normalize_pci_bdf(bdf: str) -> str:
    """Normalize NVML 8-digit domain (00000000:01:00.0) to Linux sysfs 4-digit domain."""
    parts = bdf.strip().lower().split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def _read_text_quiet(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _collect_kernel_logs(sysfs_bdf: str) -> tuple[list[str], int | None]:
    """Read dmesg or journalctl -k -b (if permitted) for gpu_unlock and NVRM Xid lines."""
    text = ""
    dmesg_bin = shutil.which("dmesg")
    if dmesg_bin is not None:
        try:
            proc = subprocess.run(
                [dmesg_bin], capture_output=True, text=True, check=False, timeout=5
            )
            if proc.returncode == 0 and proc.stdout:
                text = proc.stdout
        except (OSError, subprocess.SubprocessError):
            pass

    if not text:
        jctl_bin = shutil.which("journalctl")
        if jctl_bin is not None:
            try:
                proc = subprocess.run(
                    [jctl_bin, "-k", "-b", "--no-pager"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=8,
                )
                if proc.returncode == 0 and proc.stdout:
                    text = proc.stdout
            except (OSError, subprocess.SubprocessError):
                pass

    if not text:
        return [], None

    # NVRM prints PCI:0000:01:00 (without .0 function suffix), pci_info prints 0000:01:00.0.
    short_bdf = sysfs_bdf.split(".", 1)[0]
    gu_lines: list[str] = []
    xid_count = 0
    for line in text.splitlines():
        low = line.lower()
        if "nvrm: xid" in low and short_bdf in low:
            xid_count += 1
        if "gpu_unlock:" in low and (
            sysfs_bdf in low or "tpc-scan" in low or "ovr-race" in low
        ):
            if sysfs_bdf in low:
                idx = line.find(sysfs_bdf)
                gu_lines.append(line[idx:].strip())
            else:
                idx = low.find("gpu_unlock:")
                gu_lines.append(line[idx:].strip())
    return gu_lines[-8:], xid_count


def print_sm_diagnostics(device: int, nvml: NvmlProbe, census: CensusResult) -> None:
    sysfs_bdf = _normalize_pci_bdf(nvml.bdf)
    pci_dir = Path("/sys/bus/pci/devices") / sysfs_bdf
    ven_s = _read_text_quiet(pci_dir / "vendor") or ""
    dev_s = _read_text_quiet(pci_dir / "device") or ""
    sven_s = _read_text_quiet(pci_dir / "subsystem_vendor") or ""
    sdev_s = _read_text_quiet(pci_dir / "subsystem_device") or ""

    dev_id: int | None = None
    if dev_s.startswith("0x"):
        try:
            dev_id = int(dev_s, 16)
        except ValueError:
            dev_id = None

    pci_id_str = (
        f"{ven_s.removeprefix('0x')}:{dev_s.removeprefix('0x')}"
        if ven_s and dev_s
        else "unknown"
    )
    subsys_str = (
        f"{sven_s.removeprefix('0x')}:{sdev_s.removeprefix('0x')}"
        if sven_s and sdev_s
        else "unknown"
    )

    sku = KNOWN_SKUS.get(dev_id) if dev_id is not None else None
    die_label = sku.die if sku is not None else "unknown-die"
    tpcs = census.cuda_sms // 2
    cuda_cores = census.cuda_sms * census.cores_per_sm
    tensor_cores = census.cuda_sms * 4
    rt_cores = census.cuda_sms

    print("  [SM & Unlock Diagnostics]")
    print(
        f"    PCI / Silicon  : {sysfs_bdf} | ID {pci_id_str} (subsys {subsys_str}) | "
        + f"die={die_label} | arch=sm_{census.major}{census.minor}"
    )
    print(
        f"    CUDA Topology  : {census.cuda_sms} SMs ({tpcs} TPCs | {cuda_cores} CUDA cores | "
        + f"{tensor_cores} Tensor cores | {rt_cores} RT cores)"
    )

    contig_tag = "contiguous" if census.contiguous else "GAPS-PRESENT"
    sync_tag = "MATCH" if census.consistent else "MISMATCH-WARN"
    print(
        f"    PTX %smid Scan : %nsmid={census.hw_nsmid} | active unique %smid={census.unique_sms}/{census.cuda_sms} "
        + f"[{census.min_smid}..{census.max_smid}, {contig_tag}] | blocks/SM={census.min_blocks_per_sm}..{census.max_blocks_per_sm} | "
        + f"ALU mismatches={census.mismatches} ({sync_tag})"
    )

    if sku is not None:
        delta_sms = census.cuda_sms - sku.stock_sms
        delta_tpcs = delta_sms // 2
        delta_cores = delta_sms * census.cores_per_sm
        pct = (delta_sms / sku.stock_sms * 100.0) if sku.stock_sms else 0.0
        cut_vs_die = sku.full_die_sms - census.cuda_sms
        if delta_sms > 0 and census.consistent:
            verdict = (
                f"UNLOCKED (+{delta_sms} SMs / +{delta_tpcs} TPC / +{delta_cores} CUDA cores, "
                + f"+{pct:.2f}% over {sku.stock_sms}-SM stock; {census.cuda_sms}/{sku.full_die_sms} {sku.die} full die)"
            )
        elif delta_sms == 0 and census.consistent:
            verdict = (
                f"STOCK ({census.cuda_sms}/{sku.stock_sms} SKU stock SMs; "
                + f"{cut_vs_die} SMs / {cut_vs_die // 2} TPCs disabled vs {sku.full_die_sms}-SM full {sku.die} die)"
            )
        else:
            verdict = (
                f"ANOMALY (driver={census.cuda_sms} SMs, PTX unique={census.unique_sms}, "
                + f"stock={sku.stock_sms}, mismatches={census.mismatches})"
            )
    else:
        verdict = f"{census.cuda_sms} SMs active ({'verified healthy' if census.consistent else 'check mismatches'})"
    print(f"    SM Verdict     : {verdict}")

    mod_dir = Path("/sys/module/gpu_unlock")
    if mod_dir.exists():
        mod_ver = _read_text_quiet(mod_dir / "version") or "?"
        p_dir = mod_dir / "parameters"
        param_names = (
            "targets",
            "ss_unlock",
            "sm_unlock",
            "ovr_drop_ms",
            "ovr_restore_ms",
            "ovr_gpc_mask",
            "resume",
        )
        kv: list[str] = []
        has_sm_param = (p_dir / "sm_unlock").exists()
        for pname in param_names:
            val = _read_text_quiet(p_dir / pname)
            if val is not None:
                kv.append(f"{pname}={val}")
        note = (
            ""
            if has_sm_param
            else " [pre-sm-unlock module loaded; install rebuilt DKMS & reboot for SM unlock]"
        )
        print(f"    gpu_unlock.ko  : loaded v{mod_ver} ({', '.join(kv)}){note}")
    else:
        print("    gpu_unlock.ko  : not loaded")

    gu_logs, xid_count = _collect_kernel_logs(sysfs_bdf)
    if xid_count is not None:
        print(
            f"    NVRM Xid Check : {xid_count} Xid event(s) in current kernel log for GPU {device} ({sysfs_bdf})"
        )
    if gu_logs:
        print("    Boot Unlock Log:")
        for gl in gu_logs:
            print(f"      {gl}")
    print()


@final
class _CliNamespace(argparse.Namespace):
    device: int = 0
    tag: str | None = None
    csv: Path = DEFAULT_CSV
    repeats: int = 10
    warmup: int = 3
    gemm_n: int = 8192
    grid: int = LCM_GRID_4080
    diag_only: bool = False
    overwrite: bool = False
    compare: bool = False
    matrix: bool = False
    tag_a: str | None = None
    tag_b: str | None = None


def parse_args() -> _CliNamespace:
    ap = argparse.ArgumentParser(description="GPU Tensor & SM Unlock Benchmark -> CSV")
    _ = ap.add_argument(
        "--device", "-d", type=int, default=0, help="CUDA device index (default: 0)"
    )
    _ = ap.add_argument(
        "--tag",
        "-t",
        default=None,
        help="Run label for CSV (e.g. 76sm-stock, 78sm-unlocked)",
    )
    _ = ap.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Output CSV path (default: {DEFAULT_CSV})",
    )
    _ = ap.add_argument(
        "--repeats",
        "-r",
        type=int,
        default=10,
        help="Timed repeats per benchmark (default: 10)",
    )
    _ = ap.add_argument(
        "--warmup",
        "-w",
        type=int,
        default=3,
        help="Warmup launches per benchmark (default: 3)",
    )
    _ = ap.add_argument(
        "--gemm-n",
        type=int,
        default=8192,
        help="Square cuBLAS GEMM dimension N (default: 8192)",
    )
    _ = ap.add_argument(
        "--grid",
        type=int,
        default=LCM_GRID_4080,
        help=f"Microkernel grid blocks (default: {LCM_GRID_4080} = lcm(76,78,80))",
    )
    _ = ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --csv instead of appending (default for per-stage CSV files)",
    )
    _ = ap.add_argument(
        "--diag-only",
        action="store_true",
        help="Run SM query, silicon PTX census, and gpu_unlock diagnostics only, then exit",
    )
    _ = ap.add_argument(
        "--compare",
        action="store_true",
        help="Compare two tagged runs in --csv and exit",
    )
    _ = ap.add_argument(
        "--matrix",
        action="store_true",
        help="Print 4-state evaluation matrix (stock, fp16-only, sm-only, fp16+sm) and exit",
    )
    _ = ap.add_argument(
        "--tag-a",
        default=None,
        help="Baseline tag for --compare (default: second-to-last tag)",
    )
    _ = ap.add_argument(
        "--tag-b",
        default=None,
        help="Target tag for --compare (default: last tag)",
    )
    return ap.parse_args(namespace=_CliNamespace())


def main() -> int:
    args = parse_args()

    if args.matrix:
        return matrix_csv(args.csv)
    if args.compare:
        return compare_csv(args.csv, args.tag_a, args.tag_b)

    lib = CudaBenchLib(args.device)
    nvml = NvmlProbe(args.device)
    census = lib.census(args.device, args.grid)
    cuda_sms = census.cuda_sms
    hw_nsmid = census.hw_nsmid
    unique_sms = census.unique_sms
    census_bad = census.mismatches

    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    tag = args.tag or f"{cuda_sms}sm-{datetime.now().strftime('%H%M%S')}"
    host = socket.gethostname()
    kern = platform.release()

    print(f"=== GPU Unlock Benchmark [{tag}] ===")
    print(
        f"  GPU {args.device}: {nvml.name} ({nvml.bdf}) | VBIOS {nvml.vbios} | Driver {nvml.driver}"
    )
    print(
        f"  Grid = {args.grid} blocks (lcm(76,78,80)={LCM_GRID_4080}) | GEMM = {args.gemm_n}^3 | Repeats = {args.repeats}"
    )
    print()
    print_sm_diagnostics(args.device, nvml, census)
    if args.diag_only:
        return 0 if census.consistent else 1

    block = 256
    fp32_iters = 4096
    int32_iters = 4096
    smem_iters = 2048
    vram_bytes = 256 * 1024 * 1024
    n = args.gemm_n
    gemm_tflops_work = (2.0 * (n**3)) / 1e12

    results: list[dict[str, str]] = []
    hdr = f"{'Benchmark':<24} {'Median':>10} {'Best':>10} {'Std':>8} {'Unit':<6} {'Time(ms)':>9} {'Clock':>9} {'Power':>8} {'Temp':>5}"
    print(hdr)
    print("-" * len(hdr))

    def record_row(
        name: str,
        unit: str,
        ms_list: list[float],
        work: float,
        tele: dict[str, str],
        extra_bad: int = 0,
    ) -> None:
        med, mean, best, std, med_ms = summarize_rates(ms_list, work)
        total_bad = census_bad + extra_bad
        clk_s = f"{tele['gfx_clock_mhz']}MHz" if tele["gfx_clock_mhz"] else "n/a"
        pwr_s = f"{tele['power_w']}W" if tele["power_w"] else "n/a"
        tmp_s = f"{tele['temp_c']}C" if tele["temp_c"] else "n/a"
        print(
            f"{name:<24} {med:>10.3f} {best:>10.3f} {std:>8.3f} {unit:<6} {med_ms:>9.3f} {clk_s:>9} {pwr_s:>8} {tmp_s:>5}"
        )
        results.append(
            {
                "timestamp_utc": ts,
                "tag": tag,
                "hostname": host,
                "kernel": kern,
                "driver_version": nvml.driver,
                "gpu_index": str(args.device),
                "gpu_name": nvml.name,
                "pci_bdf": nvml.bdf,
                "vbios": nvml.vbios,
                "cuda_sms": str(cuda_sms),
                "hw_nsmid": str(hw_nsmid),
                "active_unique_sms": str(unique_sms),
                "verify_mismatches": str(total_bad),
                "gfx_clock_mhz": tele["gfx_clock_mhz"],
                "mem_clock_mhz": tele["mem_clock_mhz"],
                "power_w": tele["power_w"],
                "power_limit_w": tele["power_limit_w"],
                "temp_c": tele["temp_c"],
                "throttle_hex": tele["throttle_hex"],
                "benchmark": name,
                "unit": unit,
                "median": f"{med:.4f}",
                "mean": f"{mean:.4f}",
                "best": f"{best:.4f}",
                "std": f"{std:.4f}",
                "median_ms": f"{med_ms:.4f}",
            }
        )

    # Pre-warm GPU out of P8 idle into P0 boost before timed microkernels start.
    _ = lib.micro(args.device, 0, args.grid, block, fp32_iters, 8, 2)

    # 1. FP32 FMA (16 FLOPs / iter / thread)
    ms = lib.micro(
        args.device, 0, args.grid, block, fp32_iters, args.warmup, args.repeats
    )
    record_row(
        "fp32_fma",
        "TFLOPS",
        ms,
        (args.grid * block * fp32_iters * 16.0) / 1e12,
        nvml.sample(),
    )

    # 2. INT32 MAD (16 INT32 ops / iter / thread)
    ms = lib.micro(
        args.device, 1, args.grid, block, int32_iters, args.warmup, args.repeats
    )
    record_row(
        "int32_mad",
        "TOPS",
        ms,
        (args.grid * block * int32_iters * 16.0) / 1e12,
        nvml.sample(),
    )

    # 3. Per-SM Shared Memory Bandwidth (2 x 16B = 32B / iter / thread)
    ms = lib.micro(
        args.device, 2, args.grid, block, smem_iters, args.warmup, args.repeats
    )
    record_row(
        "smem_bw",
        "TB/s",
        ms,
        (args.grid * block * smem_iters * 32.0) / 1e12,
        nvml.sample(),
    )

    # 4. VRAM Bandwidth Control (read + write = 2 * vram_bytes) + bit-exact verify
    ms, vram_bad = lib.vram(args.device, vram_bytes, args.warmup, args.repeats)
    record_row(
        "vram_bw",
        "GB/s",
        ms,
        (2.0 * vram_bytes) / 1e9,
        nvml.sample(),
        vram_bad,
    )

    # 5-8. cuBLAS 8192^3 Tensor Core GEMMs (SS0/SS1 unlock + SM scaling)
    gemm_modes = [
        ("cublas_fp16_acc32", 0),
        ("cublas_bf16_acc32", 1),
        ("cublas_tf32_acc32", 2),
        ("cublas_fp16_acc16_ref", 3),
    ]
    for gname, gmode in gemm_modes:
        ms = lib.cublas_gemm(args.device, gmode, n, args.warmup, args.repeats)
        record_row(gname, "TFLOPS", ms, gemm_tflops_work, nvml.sample())

    # Single-boot SS unlock verdict from FP16_acc32 / FP16_acc16 ratio:
    fp16_acc32 = float(
        next(r["median"] for r in results if r["benchmark"] == "cublas_fp16_acc32")
    )
    fp16_acc16 = float(
        next(r["median"] for r in results if r["benchmark"] == "cublas_fp16_acc16_ref")
    )
    ratio = fp16_acc32 / fp16_acc16 if fp16_acc16 else 0.0
    ss_state = (
        "UNLOCKED (full-rate FP32 accumulate)"
        if ratio > 0.75
        else "LOCKED (GeForce 1/2 cap active)"
    )
    print()
    print(f"  Tensor SS Verdict: FP16_acc32 / FP16_acc16 = {ratio:.3f}x -> {ss_state}")
    print(f"  Bit-exact Verify : {census_bad + vram_bad} mismatches")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "a"
    write_header = (
        args.overwrite or not args.csv.exists() or args.csv.stat().st_size == 0
    )
    with args.csv.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(results)
    verb = "written" if args.overwrite else "appended"
    print(
        f"  CSV saved        : {args.csv} ({len(results)} rows {verb} under tag '{tag}')"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
