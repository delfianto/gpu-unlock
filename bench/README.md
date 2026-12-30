# RTX 4080 (`AD103`) 4-Stage Unlock Benchmark Suite & Reference Data

Self-contained CUDA / cuBLAS / PTX benchmark harness (`bench.py` + `run_bench.sh`) and validated 4-stage reference dataset for measuring **both** hardware unlocks on Ada Lovelace (`AD103`, `10de:2704`):

1. **FP16 / BF16 / TF32 Speed-Selector (`SS0`/`SS1`) Unlock:** Lifts the GeForce 1/2-rate cap on Tensor Core MMA operations with FP32 accumulation (`CUBLAS_COMPUTE_32F` / `CUBLAS_COMPUTE_32F_FAST_TF32`).
2. **SM / TPC (`GPC_OVR`) Unlock:** Re-enables unmarked `RECONF`-cut TPCs in kernel space via `RECONFIG_PLM` (`0x008200d8 = 0xffffffff`) and the 3-phase `GPC_OVR` sandwich synchronized to `WPR_ALLOW_READ` / `WPR_ALLOW_WRITE` (`0x1fa814` / `0x1fa818`).

All modifications are **volatile BAR0 register writes only** and reset to factory defaults on cold power-off. No VBIOS or eFuse is modified.

---

## Reference Machine Specification

| Component | Specification |
|---|---|
| **Hostname** | `maschine` |
| **OS / Kernel** | CachyOS (`Linux 7.4.0-6-cachyos #1 SMP PREEMPT_DYNAMIC x86_64`, Clang 23.1.7) |
| **CPU** | AMD Ryzen 9 9950X (16C / 32T) |
| **Motherboard / BIOS** | MSI MPG X870E CARBON WIFI (`MS-7E49` rev `1.0`), BIOS `1.AAA` (`2026-11-16`) |
| **Memory** | 62 GiB DDR5 |
| **Target GPU** | Gigabyte GeForce RTX 4080 (`10de:2704`, subsys `1458:40bc`, BDF `0000:01:00.0`) |
| **Silicon / VBIOS** | `AD103` (`PMC_BOOT_0 = 0x193000a1`, `sm_89`, 16,376 MiB GDDR6X), VBIOS `95.03.0E.40.BB` |
| **PCIe Link** | PCIe 4.0 x8 (capable x16) |
| **Power Limits** | Default `340.00 W` / VBIOS Max **`400.00 W`** |
| **NVIDIA Driver / CUDA** | `620.85.02` (Open Kernel Module) / CUDA `13.5` |
| **Secondary GPU** | RTX 3060 (`0000:02:00.0`, `GA106`, `10de:2503` — SS unlock only; `RECONF = 0`) |
| **Kernel Cmdline** | `... iommu=pt pcie_aspm=off gpu_unlock.targets=all` |

### Reference AD103 Floor-Sweep & `ovr-race` Telemetry

Observed post-FLR (`gpu_unlock.ko` v2.0.0, `sm-unlock` branch `ca70df7`):

```text
0000:01:00.0: gpu_unlock: tpc-scan GPC0 width=6 gpc_off=0 status=0x1 opt=0x0 reconf=0x1 ctrl=0x0 ovr=0x0 def=0x0 cp=0x0 usable_rec_mask=0x1
0000:01:00.0: gpu_unlock: tpc-scan GPC1 width=6 gpc_off=0 status=0x8 opt=0x8 reconf=0x0 ctrl=0x0 ovr=0x0 def=0x8 cp=0x0 usable_rec_mask=0x0
0000:01:00.0: gpu_unlock: tpc-scan die=AD103 active=38/40 TPC (76/80 SM) cuts: opt=0 reconf=1 def=1 -> unlockable=1 TPC (+2 SM) reconfig_plm=0xffffffff
0000:01:00.0: gpu_unlock: ovr-race Phase 1 armed GPC0 mask=0x1 ovr=0x0->0x1 status=0x1->0x0
0000:01:00.0: gpu_unlock: ovr-race RESULT=RACE-OK plans=1 tgsp=+908117us drop=+1243121us(tgsp+335004us) lock=+1264603us(margin=21482us) restore=+1265607us wpr1_lo=0x1ffffe00->0x3f30000
```

* **`GPC0.TPC0`:** Clean unmarked `RECONF` cut (`opt=0`, `reconf=1`, `def=0`, `cp=0`) — **unlocked** (`+1 TPC`, `+2 SMs`, `+256 CUDA cores`, `+8 Tensor cores`, `+2 RT cores`, `+8 TMUs`).
* **`GPC1.TPC3`:** Factory-marked defective cut (`opt=0x8`, `def=0x8`) — **excluded**.
* **Timing Precision:** Drop at `T_gsp + 335.004 ms` (`4 us` jitter), `21.482 ms` drop-to-WPR1-lock margin, restore at `WPR1_lock + 1.004 ms`.
* **Hardware Census (`78 SMs`):** `%nsmid=78`, active unique `%smid=78/78 [0..77, contiguous]`, `blocks/SM=757..761`, `0` ALU/VRAM mismatches, `0` `NVRM: Xid` events.

---

## Reference 4-Stage Benchmark Data

All 4 stages were executed under identical locked-ceiling conditions (`./bench/run_bench.sh --state <stage>`): Persistence Mode `ON`, Power Limit **`400.00 W`**, `-lgc 3285,3285`, `-lmc 11951,11951`, `grid = 59,280 = lcm(76, 78, 80)`, `GEMM = 8192^3`, `10` timed repeats after warmup.

Raw CSV artifacts:
* [`00-stock.csv`](00-stock.csv) — `76 SMs`, `ss_unlock=N` (`ss0=0x34323104, ss1=0x4 -> readout=0x410080`)
* [`01-sm-unlock.csv`](01-sm-unlock.csv) — `78 SMs`, `ss_unlock=N` (`ss0=0x0, ss1=0x0 -> readout=0x410080`)
* [`02-fp16-unlock.csv`](02-fp16-unlock.csv) — `76 SMs`, `ss_unlock=Y` (`ss0=0x88888888, ss1=0x8 -> readout=0x0`)
* [`03-all-unlock.csv`](03-all-unlock.csv) — `78 SMs`, `ss_unlock=Y` (`ss0=0x88888888, ss1=0x8 -> readout=0x0`)

### Summary Matrix (`python3 bench/bench.py --matrix`)

| Benchmark | Unit | `00-stock` (`76 SM`) | `01-sm-unlock` (`78 SM`) | `02-fp16-unlock` (`76 SM`) | `03-all-unlock` (`78 SM`) |
|---|---|---:|---:|---:|---:|
| `fp32_fma` | `TFLOPS` | `47.54` | `48.56` (`+2.15%`) | `47.33` (`-0.43%`) | **`48.56` (`+2.15%`)** |
| `int32_mad` | `TOPS` | `28.12` | `28.84` (`+2.59%`) | `28.12` (`+0.02%`) | **`28.85` (`+2.59%`)** |
| `smem_bw` | `TB/s` | `28.05` | `28.77` (`+2.57%`) | `28.05` (`+0.01%`) | **`28.78` (`+2.61%`)** |
| `vram_bw` *(control)* | `GB/s` | `647.52` | `648.28` (`+0.12%`) | `647.28` (`-0.04%`) | `648.26` (`+0.11%`) |
| `cublas_fp16_acc32` | `TFLOPS` | `111.60` | `113.49` (`+1.70%`) | `214.75` (`+92.43%`) | **`219.12` (`+96.35%`)** |
| `cublas_bf16_acc32` | `TFLOPS` | `111.58` | `113.99` (`+2.16%`) | `214.64` (`+92.37%`) | **`219.27` (`+96.52%`)** |
| `cublas_tf32_acc32` | `TFLOPS` | `57.01` | `57.16` (`+0.26%`) | `112.75` (`+97.77%`) | **`113.25` (`+98.63%`)** |
| `cublas_fp16_acc16_ref` | `TFLOPS` | `212.55` | `216.93` (`+2.06%`) | `148.37` (`-30.19%`*) | **`216.79` (`+1.99%`)** |

*Theoretical `78 / 76` SM scaling is **`+2.63%`** (at identical clocks). On the `78 SM` runs, VREL settled 15 MHz lower (`2955 MHz` vs `2970 MHz`, `-0.50%`), explaining `fp32_fma`'s `+2.15%` (`+2.15% + 0.50% ≈ +2.65%`) while `int32_mad` (`+2.59%`) and `smem_bw` (`+2.61%`) match theory closely. `vram_bw` remained invariant (`+0.11%`). \*In `02-fp16-unlock`, `cublas_fp16_acc16_ref` median caught a transient clock dip; its best was `213.51 TFLOPS`.*

---

## Methodology & Technical Design

### 1. Eliminating Tail-Wave Bias (`grid = 59,280`)
Microkernels launch `grid = 59,280 = lcm(76, 78, 80)` blocks (256 threads/block):
* `76 SMs` -> `780` exact waves/SM (`0` remainder)
* `78 SMs` -> `760` exact waves/SM (`0` remainder)
* `80 SMs` -> `741` exact waves/SM (`0` remainder)

### 2. Microkernels & Controls (`bench.py`)
`bench.py` is 100% stdlib Python (`ctypes` bindings to `libcuda.so.1` and `libnvidia-ml.so.1`; passes `ruff` and `basedpyright` cleanly) that JIT-compiles a native `sm_XX` CUDA/cuBLAS shared library into `bench/.cache/` (gitignored):

| Kernel | Measurement | Purpose |
|---|---|---|
| `k_sm_census_verify` | PTX `%smid` / `%nsmid` + bit-exact FP32/INT32 | Proves every SM ID `0..N-1` actually executes work cleanly with zero mismatches |
| `fp32_fma` | 8 independent `__fmaf_rn` chains (16 FLOPs/iter) | Measures raw CUDA core FP32 throughput scaling with SM count |
| `int32_mad` | 8 independent INT32 multiply-add chains (16 ops/iter) | Measures raw INT32 datapath scaling with SM count |
| `smem_bw` | Volatile PTX `ld.shared.v4.u32` (32 B/iter) | Prevents `ptxas` hoisting; measures per-SM SRAM bandwidth scaling |
| `vram_bw` | 128-bit `uint4` 256 MiB copy + full verify | Memory-controller control (invariant to SM & SS unlock) |
| `cublas_fp16_acc32` | `8192^3` `CUDA_R_16F` / `CUBLAS_COMPUTE_32F` | Primary SS unlock + SM scaling workload |
| `cublas_bf16_acc32` | `8192^3` `CUDA_R_16BF` / `CUBLAS_COMPUTE_32F` | Primary SS unlock + SM scaling workload |
| `cublas_tf32_acc32` | `8192^3` `CUDA_R_32F` / `CUBLAS_COMPUTE_32F_FAST_TF32` | TF32 Tensor SS unlock + SM scaling workload |
| `cublas_fp16_acc16_ref` | `8192^3` `CUDA_R_16F` / `CUBLAS_COMPUTE_16F` | Uncapped Tensor control (`acc32 / acc16 ≈ 0.5x` locked, `≈ 1.0x` unlocked) |

---

## Reproducing the 4-Stage Run (2 Boots)

`gpu_unlock.ko` supports live runtime toggling of `/sys/module/gpu_unlock/parameters/ss_unlock` (`Y` / `N`) when `FEAT_PLM` is open, so all 4 stages require only **2 boots**.

### Boot 1 — 76 SMs (`gpu_unlock.targets=all gpu_unlock.sm_unlock=0`)

```bash
./bench/run_bench.sh --state 00-stock
./bench/run_bench.sh --state 02-fp16-unlock
```

### Boot 2 — 78 SMs (`gpu_unlock.targets=all`)

```bash
./bench/run_bench.sh --state 01-sm-unlock
./bench/run_bench.sh --state 03-all-unlock
python3 ./bench/bench.py --matrix
```

### Useful Flags

```bash
# Instant SM query, PTX %smid scan, boot log & Xid check (no GEMMs):
python3 ./bench/bench.py --diag-only

# Flat sub-VREL clock lock (eliminates 15 MHz thermal stepping across runs):
./bench/run_bench.sh --state 03-all-unlock --gfx-clock 2850

# Temporarily stop lactd.service if it interferes with nvidia-smi clock locks:
./bench/run_bench.sh --state 03-all-unlock --pause-lact

# Pairwise comparison between any two stages:
python3 ./bench/bench.py --compare --tag-a 02-fp16-unlock --tag-b 03-all-unlock
```
