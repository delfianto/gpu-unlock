#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
# Repeatable RTX 4080 benchmark runner for the 4 numbered stages:
#   00-stock        (no FP16/BF16 SS unlock, no SM unlock)      -> bench/00-stock.csv
#   01-sm-unlock    (SM unlock only, stock 1/2-rate FP16/BF16)  -> bench/01-sm-unlock.csv
#   02-fp16-unlock  (FP16/BF16 SS unlock only, stock 76 SMs)    -> bench/02-fp16-unlock.csv
#   03-all-unlock   (FP16/BF16 SS unlock + SM unlock combined)  -> bench/03-all-unlock.csv
#
# Sets persistence mode, maximum power limit (400 W on Gigabyte RTX 4080),
# locks graphics and memory clocks to maximum (or an explicit MHz bin),
# runs bench.py as the unprivileged user, and restores all settings on exit.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_PY="${SCRIPT_DIR}/bench.py"

DEVICE=0
STATE=""
CANON_STAGE=""
TAG=""
GFX_CLOCK="max"
MEM_CLOCK="max"
POWER_LIMIT="max"
REPEATS=10
WARMUP=3
GEMM_N=8192
COOL_WAIT_S=3
PAUSE_LACT=0
CSV_PATH=""

usage() {
    cat <<'EOF'
Usage: ./bench/run_bench.sh --state <00-stock|01-sm-unlock|02-fp16-unlock|03-all-unlock> [options]

Required (one of):
  --state <stage>       Stage selector (writes bench/<stage>.csv by default):
                          00 | stock     | 00-stock        -> bench/00-stock.csv
                          01 | sm-only   | 01-sm-unlock    -> bench/01-sm-unlock.csv
                          02 | fp16-only | 02-fp16-unlock  -> bench/02-fp16-unlock.csv
                          03 | all       | 03-all-unlock   -> bench/03-all-unlock.csv
  --tag <label>         Custom CSV run tag (writes bench/<label>.csv unless --csv set)

Repeatable hardware condition options:
  --device, -d <idx>    NVIDIA GPU index (default: 0)
  --gfx-clock <max|MHz> Lock graphics clock to VBIOS/OC maximum or exact MHz
                        (default: max; tip: use e.g. 2850 for 0 MHz thermal drift)
  --mem-clock <max|MHz> Lock memory clock to maximum or exact MHz (default: max)
  --power-limit <max|W> Set power limit to VBIOS maximum (400W) or W (default: max)
  --pause-lact          Temporarily stop lactd.service during the run and
                        restart it afterward so it cannot override nvidia-smi locks
  --cool-wait <sec>     Seconds to settle after locking clocks/PL (default: 3)

Benchmark options:
  --repeats, -r <N>     Timed repeats per kernel (default: 10)
  --warmup, -w <N>      Warmup runs per kernel (default: 3)
  --gemm-n <N>          cuBLAS square GEMM size (default: 8192)
  --csv <path>          Explicit output CSV path (default: bench/<stage>.csv)
  --help, -h            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --state)       STATE="$2"; shift 2 ;;
        --tag|-t)      TAG="$2"; shift 2 ;;
        --device|-d)   DEVICE="$2"; shift 2 ;;
        --gfx-clock)   GFX_CLOCK="$2"; shift 2 ;;
        --mem-clock)   MEM_CLOCK="$2"; shift 2 ;;
        --power-limit) POWER_LIMIT="$2"; shift 2 ;;
        --pause-lact)  PAUSE_LACT=1; shift ;;
        --cool-wait)   COOL_WAIT_S="$2"; shift 2 ;;
        --repeats|-r)  REPEATS="$2"; shift 2 ;;
        --warmup|-w)   WARMUP="$2"; shift 2 ;;
        --gemm-n)      GEMM_N="$2"; shift 2 ;;
        --csv)         CSV_PATH="$2"; shift 2 ;;
        --help|-h)     usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -n "$STATE" ]]; then
    case "$STATE" in
        00|stock|00-stock)
            CANON_STAGE="00-stock" ;;
        01|sm-only|sm-unlock|01-sm-unlock)
            CANON_STAGE="01-sm-unlock" ;;
        02|fp16-only|fp16-unlock|02-fp16-unlock)
            CANON_STAGE="02-fp16-unlock" ;;
        03|all|all-unlock|fp16+sm|03-all-unlock)
            CANON_STAGE="03-all-unlock" ;;
        *)
            echo "error: --state must be one of 00-stock, 01-sm-unlock, 02-fp16-unlock, 03-all-unlock (got '$STATE')" >&2
            exit 2
            ;;
    esac
    [[ -n "$TAG" ]] || TAG="$CANON_STAGE"
    [[ -n "$CSV_PATH" ]] || CSV_PATH="${SCRIPT_DIR}/${CANON_STAGE}.csv"
elif [[ -n "$TAG" ]]; then
    [[ -n "$CSV_PATH" ]] || CSV_PATH="${SCRIPT_DIR}/${TAG}.csv"
else
    echo "error: specify --state <00-stock|01-sm-unlock|02-fp16-unlock|03-all-unlock> (or --tag <label>)" >&2
    usage >&2
    exit 2
fi

if [[ $EUID -eq 0 ]]; then
    SUDO=()
    RUN_USER="${SUDO_USER:-root}"
else
    SUDO=(sudo)
    RUN_USER="$USER"
    sudo -v
fi

run_as_user() {
    if [[ $EUID -eq 0 && "$RUN_USER" != "root" ]]; then
        sudo -u "$RUN_USER" -- "$@"
    else
        "$@"
    fi
}

query_gpu_field() {
    nvidia-smi -i "$DEVICE" --query-gpu="$1" --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]'
}

live_cuda_sms() {
    run_as_user python3 - "$DEVICE" <<'PY'
import ctypes, sys
dev_idx = int(sys.argv[1])
cuda = ctypes.CDLL("libcuda.so.1")
assert cuda.cuInit(0) == 0
dev = ctypes.c_int()
assert cuda.cuDeviceGet(ctypes.byref(dev), dev_idx) == 0
sms = ctypes.c_int()
assert cuda.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev) == 0
print(sms.value)
PY
}

SS_PARAM="/sys/module/gpu_unlock/parameters/ss_unlock"
ORIG_SS=""
SS_CHANGED=0
LACT_STOPPED=0
CLOCKS_LOCKED=0
ORIG_PL="$(query_gpu_field power.limit)"

cleanup() {
    set +e
    if [[ $CLOCKS_LOCKED -eq 1 ]]; then
        "${SUDO[@]}" nvidia-smi -i "$DEVICE" -rgc >/dev/null 2>&1
        "${SUDO[@]}" nvidia-smi -i "$DEVICE" -rmc >/dev/null 2>&1
    fi
    if [[ -n "$ORIG_PL" && "$ORIG_PL" != "[N/A]" ]]; then
        "${SUDO[@]}" nvidia-smi -i "$DEVICE" -pl "$ORIG_PL" >/dev/null 2>&1
    fi
    if [[ $SS_CHANGED -eq 1 && -n "$ORIG_SS" && -f "$SS_PARAM" ]]; then
        printf '%s\n' "$ORIG_SS" | "${SUDO[@]}" tee "$SS_PARAM" >/dev/null 2>&1
    fi
    if [[ $LACT_STOPPED -eq 1 ]]; then
        "${SUDO[@]}" systemctl start lactd.service >/dev/null 2>&1
    fi
    echo "[cleanup] Restored GPU $DEVICE clock policy, power limit (${ORIG_PL} W), and service state."
}
trap cleanup EXIT INT TERM

# 1. Optional LACT daemon pause so periodic daemon ticks don't overwrite nvidia-smi locks.
if [[ $PAUSE_LACT -eq 1 ]] && systemctl is-active --quiet lactd.service; then
    echo "[prep] Stopping lactd.service for the duration of the benchmark..."
    "${SUDO[@]}" systemctl stop lactd.service
    LACT_STOPPED=1
fi

# 2. Configure & verify the requested unlock stage (SS + SM).
LIVE_SMS="$(live_cuda_sms)"
GPU_NAME="$(nvidia-smi -i "$DEVICE" --query-gpu=name --format=csv,noheader | head -n1)"

if [[ -n "$CANON_STAGE" ]]; then
    WANT_SS=""
    case "$CANON_STAGE" in
        00-stock|01-sm-unlock)       WANT_SS="N" ;;
        02-fp16-unlock|03-all-unlock) WANT_SS="Y" ;;
    esac

    if [[ -f "$SS_PARAM" ]]; then
        ORIG_SS="$(tr -d '[:space:]' < "$SS_PARAM")"
        if [[ "$ORIG_SS" != "$WANT_SS" ]]; then
            echo "[state] Toggling live gpu_unlock.ss_unlock: ${ORIG_SS} -> ${WANT_SS} for stage '${CANON_STAGE}'..."
            printf '%s\n' "$WANT_SS" | "${SUDO[@]}" tee "$SS_PARAM" >/dev/null
            SS_CHANGED=1
        fi
    else
        if [[ "$WANT_SS" == "Y" ]]; then
            echo "WARNING: $SS_PARAM not found (gpu_unlock module not loaded or pre-ss_unlock build)." >&2
        fi
    fi

    # Guard against accidentally running an SM-unlocked stage on a stock-SM boot (or vice versa) on RTX 4080.
    if [[ "$GPU_NAME" == *"4080"* && "$GPU_NAME" != *"SUPER"* ]]; then
        if [[ ( "$CANON_STAGE" == "00-stock" || "$CANON_STAGE" == "02-fp16-unlock" ) && "$LIVE_SMS" -gt 76 ]]; then
            echo "ERROR: Stage '$CANON_STAGE' expects stock 76 SMs, but GPU $DEVICE currently has ${LIVE_SMS} SMs active!" >&2
            echo "       Boot with 'gpu_unlock.sm_unlock=0' (or without gpu_unlock.targets) to benchmark '$CANON_STAGE'." >&2
            exit 1
        fi
        if [[ ( "$CANON_STAGE" == "01-sm-unlock" || "$CANON_STAGE" == "03-all-unlock" ) && "$LIVE_SMS" -le 76 ]]; then
            echo "ERROR: Stage '$CANON_STAGE' expects >76 unlocked SMs, but GPU $DEVICE currently reports ${LIVE_SMS} SMs!" >&2
            echo "       Remove 'gpu_unlock.sm_unlock=0' from kernel cmdline and reboot to benchmark '$CANON_STAGE'." >&2
            exit 1
        fi
    fi
fi

# 3. Resolve maximum power limit and maximum clocks.
MAX_PL="$(query_gpu_field power.max_limit)"
MAX_GFX="$(query_gpu_field clocks.max.graphics)"
MAX_MEM="$(query_gpu_field clocks.max.memory)"

TARGET_PL="$( [[ "$POWER_LIMIT" == "max" ]] && echo "$MAX_PL" || echo "$POWER_LIMIT" )"
TARGET_GFX="$( [[ "$GFX_CLOCK" == "max" ]] && echo "$MAX_GFX" || echo "$GFX_CLOCK" )"
TARGET_MEM="$( [[ "$MEM_CLOCK" == "max" ]] && echo "$MAX_MEM" || echo "$MEM_CLOCK" )"

echo "[lock] Configuring GPU $DEVICE ($GPU_NAME | ${LIVE_SMS} SMs) -> ${CSV_PATH}:"
echo "       Persistence Mode : ON"
echo "       Power Limit      : ${TARGET_PL} W (VBIOS max: ${MAX_PL} W)"
echo "       Graphics Clock   : locked ${TARGET_GFX},${TARGET_GFX} MHz (table max: ${MAX_GFX} MHz)"
echo "       Memory Clock     : locked ${TARGET_MEM},${TARGET_MEM} MHz (table max: ${MAX_MEM} MHz)"

"${SUDO[@]}" nvidia-smi -i "$DEVICE" -pm 1 >/dev/null
"${SUDO[@]}" nvidia-smi -i "$DEVICE" -pl "$TARGET_PL" >/dev/null
"${SUDO[@]}" nvidia-smi -i "$DEVICE" -lgc "${TARGET_GFX},${TARGET_GFX}" >/dev/null
CLOCKS_LOCKED=1
if ! "${SUDO[@]}" nvidia-smi -i "$DEVICE" -lmc "${TARGET_MEM},${TARGET_MEM}" >/dev/null 2>&1; then
    echo "       (note: -lmc not supported on this SKU/driver; P0 lock via -lgc keeps memory at max P0 rate)"
fi

if [[ "$COOL_WAIT_S" -gt 0 ]]; then
    sleep "$COOL_WAIT_S"
fi

SETTLED="$(nvidia-smi -i "$DEVICE" --query-gpu=pstate,clocks.current.graphics,clocks.current.memory,power.limit,temperature.gpu --format=csv,noheader)"
echo "[lock] Settled state    : ${SETTLED}"
echo

# 4. Execute benchmark as the regular user, writing a clean stage CSV file.
run_as_user python3 "$BENCH_PY" \
    --device "$DEVICE" \
    --tag "$TAG" \
    --repeats "$REPEATS" \
    --warmup "$WARMUP" \
    --gemm-n "$GEMM_N" \
    --csv "$CSV_PATH" \
    --overwrite
