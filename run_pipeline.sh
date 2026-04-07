#!/bin/bash
# ============================================================
#  run_pipeline.sh — CARLA 0.9.15 Clean-Start + YOLOv8 Collect
#  User   : P128179029 | GPU: CUDA_VISIBLE_DEVICES=7
#  Conda  : carla_37   | TM port: 9123
# ============================================================
set -euo pipefail

CARLA_DIR="$HOME/carla-simulator"
LOG="$CARLA_DIR/carla_server.log"
CONDA_ACTIVATE="source /SASTRA-NEW-CLUSTER/apps/anaconda3/bin/activate carla_37"

export CUDA_VISIBLE_DEVICES=7

# Vulkan loader from conda (libvulkan.so.1 not installed system-wide on this DGX)
CONDA_LIB="/nfsshare/users/P128179029/.conda/envs/carla_37/lib"
export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
# Vulkan ICD config — use NVIDIA's ICD
export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"
# Xvfb binary installed into a separate conda env to avoid Python 3.7 OpenSSL conflict
XVFB_BIN="/nfsshare/users/P128179029/.conda/envs/xvfb_env/bin/Xvfb"

# ── Colour helpers ────────────────────────────────────────────
RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GRN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YLW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# ════════════════════════════════════════════════════════════
# STEP 1 — System Cleanup
# ════════════════════════════════════════════════════════════
info "=== STEP 1: System Cleanup ==="

# Kill any lingering CarlaUE4 or related Python collector processes
CARLA_PIDS=$(pgrep -u "$USER" -f "CarlaUE4" 2>/dev/null || true)
PYTHON_PIDS=$(pgrep -u "$USER" -f "master_collector" 2>/dev/null || true)

if [ -n "$CARLA_PIDS" ]; then
    warn "Killing existing CarlaUE4 PIDs: $CARLA_PIDS"
    echo "$CARLA_PIDS" | xargs kill -9 2>/dev/null || true
else
    info "No existing CarlaUE4 processes found."
fi

if [ -n "$PYTHON_PIDS" ]; then
    warn "Killing existing collector PIDs: $PYTHON_PIDS"
    echo "$PYTHON_PIDS" | xargs kill -9 2>/dev/null || true
fi

# Free ports 2000, 2001, 8000
for PORT in 2000 2001 8000; do
    PORT_PIDS=$(lsof -ti tcp:"$PORT" 2>/dev/null || true)
    if [ -n "$PORT_PIDS" ]; then
        warn "Port $PORT in use by PID(s): $PORT_PIDS — killing."
        echo "$PORT_PIDS" | xargs kill -9 2>/dev/null || true
    else
        info "Port $PORT is free."
    fi
done

sleep 2
info "Cleanup complete."

# ════════════════════════════════════════════════════════════
# STEP 2 — Start CARLA Server (headless, vulkan first)
# ════════════════════════════════════════════════════════════
start_xvfb() {
    # Pick an unused display number
    VDISP=":89"
    # Kill any previous Xvfb on that display
    pkill -u "$USER" -f "Xvfb ${VDISP}" 2>/dev/null || true
    sleep 1
    info "Starting Xvfb virtual display on ${VDISP} ..."
    "$XVFB_BIN" "${VDISP}" -screen 0 1280x720x24 -ac -nolisten tcp &
    XVFB_PID=$!
    sleep 3
    if ps -p "$XVFB_PID" > /dev/null 2>&1; then
        export DISPLAY="${VDISP}"
        info "Xvfb started (PID=$XVFB_PID, DISPLAY=$DISPLAY)"
    else
        warn "Xvfb failed to start — falling back to SDL offscreen"
        export DISPLAY=""
        export SDL_VIDEODRIVER=offscreen
    fi
}

start_carla() {
    local FLAGS="$1"
    info "Starting CARLA with flags: $FLAGS"
    > "$LOG"   # truncate log
    cd "$CARLA_DIR"
    CUDA_VISIBLE_DEVICES=7 \
    DISPLAY="${DISPLAY:-}" \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
    VK_ICD_FILENAMES="${VK_ICD_FILENAMES}" \
    nohup ./CarlaUE4.sh $FLAGS \
        -carla-port=2000 \
        -quality-level=Low \
        > "$LOG" 2>&1 &
    CARLA_PID=$!
    echo "$CARLA_PID" > "$CARLA_DIR/.carla.pid"
    info "CARLA started  (PID=$CARLA_PID). Waiting for boot ..."
}

# ════════════════════════════════════════════════════════════
# STEP 3 — Connection Handshake (60-second timeout)
# ════════════════════════════════════════════════════════════
wait_for_carla() {
    eval "$CONDA_ACTIVATE"
    info "Probing CARLA client connection (timeout=60s) ..."
    python - <<'PYEOF'
import sys, time, os
sys.path.insert(0, os.path.join(os.path.expanduser("~"), "carla-simulator",
    "PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"))
import carla
deadline = time.time() + 120
last_err = ""
while time.time() < deadline:
    try:
        c = carla.Client("localhost", 2000)
        c.set_timeout(10.0)
        w = c.get_world()
        print("[HANDSHAKE] Map: " + w.get_map().name)
        sys.exit(0)
    except Exception as e:
        last_err = str(e)
        time.sleep(3)
print("[HANDSHAKE] FAILED after 60s: " + last_err)
sys.exit(1)
PYEOF
}

# ════════════════════════════════════════════════════════════
# STEP 2+3 with crash-recovery
# ════════════════════════════════════════════════════════════
ATTEMPT=0
# libvulkan.so.1 is provided via conda carla_37 env (not installed system-wide)
# Xvfb provides the virtual display required by UE4 OpenGL (GLX) context
CARLA_FLAGS="-opengl -RenderOffScreen -nosound"

# Start virtual display first
start_xvfb

start_carla "$CARLA_FLAGS"
info "Waiting 90s for UE4 shader compilation ..."
sleep 90

if ! wait_for_carla; then
    warn "First boot attempt failed — checking for core dump ..."
    if grep -qi "core dump\|segfault\|crashed\|LowLevelFatalError" "$LOG" 2>/dev/null; then
        warn "Core dump / Fatal Error detected."
    else
        warn "Handshake timeout."
    fi
    cat "$LOG" | tail -20

    # Kill the failed instance
    [ -f "$CARLA_DIR/.carla.pid" ] && kill -9 "$(cat "$CARLA_DIR/.carla.pid")" 2>/dev/null || true
    pkill -u "$USER" -f "CarlaUE4" 2>/dev/null || true
    sleep 5

    # Second attempt: same flags, just retry (sometimes first boot is slow)
    ATTEMPT=1
    warn "Retrying CARLA startup (attempt 2) ..."
    start_carla "$CARLA_FLAGS"
    sleep 90

    if ! wait_for_carla; then
        error "CARLA failed on both attempts."
        error "Aborting — please inspect $LOG and grant permission to continue."
        cat "$LOG" | tail -30
        exit 2
    fi
fi

info "=== CARLA server is UP ==="

# ════════════════════════════════════════════════════════════
# STEP 4 — Run master_collector.py (500 frames)
# ════════════════════════════════════════════════════════════
info "=== STEP 4: Running master_collector.py (500 frames) ==="
eval "$CONDA_ACTIVATE"
cd "$CARLA_DIR"
python master_collector.py
COLLECT_EXIT=$?

# ════════════════════════════════════════════════════════════
# STEP 5 — Shutdown CARLA cleanly
# ════════════════════════════════════════════════════════════
info "=== STEP 5: Shutting down CARLA server ==="
if [ -f "$CARLA_DIR/.carla.pid" ]; then
    CPID=$(cat "$CARLA_DIR/.carla.pid")
    kill -TERM "$CPID" 2>/dev/null || true
    sleep 3
    kill -9   "$CPID" 2>/dev/null || true
    rm -f "$CARLA_DIR/.carla.pid"
    info "CARLA (PID=$CPID) shut down."
fi
# Belt-and-suspenders: kill any leftover CarlaUE4 and Xvfb
pkill -u "$USER" -f "CarlaUE4" 2>/dev/null || true
pkill -u "$USER" -f "Xvfb :89" 2>/dev/null || true
info "Xvfb virtual display stopped."

# ════════════════════════════════════════════════════════════
# STEP 6 — Final Report
# ════════════════════════════════════════════════════════════
IMG_COUNT=$(ls "$CARLA_DIR/images/"*.png 2>/dev/null | wc -l || echo 0)

echo ""
echo "============================================================"
echo "  PIPELINE COMPLETE"
echo "============================================================"
echo "  Collector exit code : $COLLECT_EXIT"
echo "  Total images saved  : $IMG_COUNT"
echo "  Images dir          : $CARLA_DIR/images/"
echo "  Labels dir          : $CARLA_DIR/labels/"
echo "  CARLA server        : STOPPED (GPU freed)"
echo "  Server flags used   : $CARLA_FLAGS"
echo ""
echo "  To verify first 5 labels:"
echo "    head -n 5 $CARLA_DIR/labels/frame_0000*.txt"
echo "============================================================"

exit $COLLECT_EXIT
