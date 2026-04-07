# CARLA 0.9.15 — DGX Node1 Setup Notes for Claude

## Environment

| Item | Value |
|------|-------|
| Server | `dgx-node1` (shared HPC node) |
| Head node | `sastra-master-node` (where Claude runs via NFS) |
| User | `P128179029` |
| Home / Project | `/nfsshare/users/P128179029/carla-simulator/` |
| GPU | `CUDA_VISIBLE_DEVICES=7` (NVIDIA H200, clean — no MIG) |
| Conda env | `carla_37` (Python 3.7) |
| Activate | `source /SASTRA-NEW-CLUSTER/apps/anaconda3/bin/activate carla_37` |
| CARLA egg | `PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg` |

## IMPORTANT: Claude runs on sastra-master-node, NOT dgx-node1

All bash commands Claude runs execute on the NFS head node (`sastra-master-node`).
There are NO GPUs there — only `/dev/nvidiactl`.

**To run anything on the actual GPU node, always use:**
```bash
ssh -o BatchMode=yes dgx-node1 "..."
```
Or send commands to the user's tmux session on dgx-node1:
```bash
ssh -o BatchMode=yes dgx-node1 "tmux send-keys -t 'carla_extract:window' 'command' Enter"
```

## User's tmux session on dgx-node1

- Session name: `carla_extract` (already exists, usually attached)
- Create new windows here for new tasks:
  ```bash
  ssh -o BatchMode=yes dgx-node1 "tmux new-window -t carla_extract -n my_task"
  ssh -o BatchMode=yes dgx-node1 "tmux send-keys -t 'carla_extract:my_task' 'command' Enter"
  ```

## Working CARLA Launch Configuration

### Prerequisites (both must be done before starting CARLA)

**1. libvulkan.so.1** — not installed system-wide, provided via conda:
```bash
# Already installed in carla_37 — just set LD_LIBRARY_PATH:
export LD_LIBRARY_PATH="/nfsshare/users/P128179029/.conda/envs/carla_37/lib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"
```

**2. Xvfb virtual display** — UE4 4.26 requires GLX (X11 OpenGL), SDL offscreen alone is NOT enough.
Xvfb binary is in a separate conda env (`xvfb_env`) due to Python 3.7 OpenSSL conflict with carla_37:
```bash
/nfsshare/users/P128179029/.conda/envs/xvfb_env/bin/Xvfb :89 -screen 0 1280x720x24 -ac -nolisten tcp &
export DISPLAY=:89
```
The xkbcomp warnings ("Could not resolve keysym XF86...") are **harmless**.
The "GLX missing" warning with `-RenderOffScreen` is also **harmless**.

### Full CARLA Start Command
```bash
export CUDA_VISIBLE_DEVICES=7
export DISPLAY=:89
export LD_LIBRARY_PATH="/nfsshare/users/P128179029/.conda/envs/carla_37/lib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"

cd ~/carla-simulator
nohup ./CarlaUE4.sh -opengl -RenderOffScreen -nosound -carla-port=2000 -quality-level=Low \
  > carla_server.log 2>&1 &
```

Wait **90 seconds** for UE4 shader compilation before attempting to connect.

### Flags that FAIL (never use these)
| Flag | Why it fails |
|------|-------------|
| `-nullrhi` | Kills the RenderThread — camera sensors stop working, GameThread times out |
| `-vulkan` (without LD_LIBRARY_PATH set) | libvulkan.so.1 not found at system paths, binary exits immediately |
| `SDL_VIDEODRIVER=offscreen` alone | UE4 4.26 needs real GLX display, not SDL offscreen |

### Connection Handshake (Python)
```python
import sys, time
sys.path.insert(0, "/nfsshare/users/P128179029/carla-simulator/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg")
import carla
client = carla.Client("localhost", 2000)
client.set_timeout(120.0)   # 120s — UE4 is slow to boot
world = client.get_world()
print("Map:", world.get_map().name)  # Should print Town10HD_Opt or similar
```

## Traffic Manager

Use port `9123` (NOT 8000) to avoid bind conflicts with the CARLA HTTP server:
```python
tm = client.get_trafficmanager(9123)
tm.set_synchronous_mode(True)
actor.set_autopilot(True, 9123)
```

## Synchronous Mode — Important Constraint

`fixed_delta_seconds` must satisfy:
```
fixed_delta_seconds <= max_substep_delta_time * max_substeps
                    <= 0.01 * 10 = 0.1 seconds
```
Use `fixed_delta_seconds = 0.05` (not 0.5 — that causes a 30-attempt failure warning and sync mode won't apply).

## Data Collection Scripts

| Script | Purpose |
|--------|---------|
| `run_pipeline.sh` | Full orchestration: cleanup → Xvfb → CARLA boot → collect → shutdown |
| `master_collector.py` | YOLOv8 dataset collector: spawns 20 vehicles, sync mode, 3D→2D bbox projection |

### Run the pipeline
```bash
# From dgx-node1 (inside tmux):
cd ~/carla-simulator && bash run_pipeline.sh 2>&1 | tee pipeline_run.log
```

### Output locations
```
~/carla-simulator/images/frame_XXXXX.png   # 640x480 RGB
~/carla-simulator/labels/frame_XXXXX.txt   # YOLO format: class cx cy w h (normalized)
```

### Verify labels
```bash
head -n 5 ~/carla-simulator/labels/frame_0000*.txt
```

## Port Reference

| Port | Service |
|------|---------|
| 2000 | CARLA RPC (client connection) |
| 2001 | CARLA streaming |
| 8000 | CARLA HTTP / sensor stream — avoid for TM |
| 9123 | Traffic Manager (custom, avoids bind errors) |

## Crash Recovery

The `run_pipeline.sh` script handles:
1. Ghost process cleanup (kills CarlaUE4, frees ports 2000/2001/8000)
2. First attempt: `-opengl -RenderOffScreen -nosound`
3. If timeout/crash: retries once
4. If both fail: stops and prints last 30 lines of `carla_server.log`

## GPU Check on dgx-node1
```bash
ssh -o BatchMode=yes dgx-node1 "/usr/bin/nvidia-smi -L"
# GPU 7: NVIDIA H200 (UUID: GPU-f2c0596f-...) — clean, no MIG
```
