Quickest 2-Boot Path for All 4 States

After installing the rebuilt package (sudo pacman -U packaging/arch/gpu-unlock-*.pkg.tar.zst && sudo mkinitcpio -P):
- Boot 1 (gpu_unlock.targets=all gpu_unlock.sm_unlock=0 — 76 SMs):
  - ./bench/run_bench.sh --state stock
  - ./bench/run_bench.sh --state fp16-only

- Boot 2 (gpu_unlock.targets=all — 78/80 SMs if RECONF-cut TPCs exist):
  - ./bench/run_bench.sh --state sm-only
  - ./bench/run_bench.sh --state fp16+sm
  - python3 ./bench/bench.py --matrix
