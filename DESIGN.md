# NoxML — Standalone Machine Learning & Gameplay AI Module Design

> **Location:** `E:\dev\Modules\NoxML`  
> **Language:** C++20 core library (`NoxML::NoxML`) + optional C ABI (`NoxML_C.h`) + Python training package (`python/noxml`)  
> **Design Goal:** Full feature parity with **Unity ML-Agents + Sentis**, **Unreal Engine 5.5/5.6 Learning Agents + NNE**, and **Godot RL Agents**, packaged as a zero-engine-coupling standalone library that plugs cleanly into **Noxiouse** (`NoxCore` / `NoxScriptCore` / `NoxEditor` / `NoxRuntime`).

---

## 1. Feature Parity Matrix (Audit vs. Unity, UE5, Godot)

Every major capability across the three reference ecosystems is mapped below so nothing is missed:

| Capability | Unity ML-Agents + Sentis | UE5 Learning Agents + NNE | Godot RL Agents | **NoxML** |
| :--- | :---: | :---: | :---: | :---: |
| **Vector Observations** (scalars, normalized, one-hot) | Yes | Yes | Yes | **Yes** |
| **Structured Schemas** (Struct, Fixed Array, Set/Attention, Exclusive/Inclusive Union, Optional) | Partial (`BufferSensor`) | Yes (5.5 Schema) | No | **Yes** (Full schema tree + hash) |
| **Variable-Length Entity Observations** (`BufferSensor` / `SetObservation`) | Yes | Yes | No | **Yes** |
| **Spatial Sensors** (Ray2D/3D, Grid2D/3D, Visual/Camera CNN tensor) | Yes | Via Interactor | Yes | **Yes** (engine-agnostic hooks) |
| **Observation Stacking** (`stackSize = K` ring buffer) | Yes | Manual | Optional | **Yes** (built-in) |
| **Running Observation Normalization** (baked into exported model) | Yes | Yes | Wrapper | **Yes** (Welford RMS + baked) |
| **Continuous, Discrete, Multi-Discrete & Mixed Actions** | Yes | Yes | Yes | **Yes** |
| **Exclusive Union / Hierarchical Actions** | No | Yes | No | **Yes** |
| **Action Masking** (per-step illegal discrete action mask) | Yes | Yes | Yes | **Yes** |
| **Decision Period / Action Repeat + Staggered Decisions** | Yes (`DecisionRequester`) | Manual | Yes (`action_repeat`) | **Yes** |
| **Recurrent Memory (GRU / LSTM)** per-agent hidden state | Yes (LSTM) | Yes (GRU) | Via SB3/SF | **Yes** (GRU & LSTM) |
| **Terminated vs. Truncated Episodes** (proper value bootstrapping) | Yes (`EpisodeInterrupted`) | Yes | Yes | **Yes** (Gymnasium standard) |
| **Imitation Learning Recorder** (binary demo recording) | Yes (`.demo`) | Yes (`Recorder`) | Community | **Yes** (`.nrec` + optional zstd) |
| **Algorithms: PPO, SAC, Recurrent PPO, BC, GAIL, BC→RL** | Yes | PPO + BC | Via SB3/SF/RLlib | **Yes** (built-in + SB3/CleanRL/SF) |
| **Multi-Agent: Parameter Sharing, Self-Play (Elo), MA-POCA (Team Credit)** | Yes | Partial | Multi-agent | **Yes** |
| **Curriculum Learning & Domain Randomization** | Yes | Manual | Via wrapper | **Yes** |
| **Side Channels & Custom Metrics** (TensorBoard / W&B) | Yes | Limited | Limited | **Yes** |
| **IPC Transport: Shared Memory (fast local) + TCP (distributed)** | gRPC/Socket | SharedMem + Socket | TCP Socket | **Yes** (both!) |
| **Runtime Inference: Zero-Dep C++ SIMD CPU + ONNX Runtime (CPU/DML/CUDA/CoreML)** | Sentis (Burst/GPU) | NNE (ORT/DML) | ORT / `ncnn` | **Yes** (Built-in SIMD + ORT + future NoxRHI GPU) |
| **Live Weight Hot-Reload & Model Schema Validation** | Partial | Yes | Manual | **Yes** |
| **Per-Agent Modes: Inference / Training / Heuristic / Record** | Yes | Yes | Yes | **Yes** |

---

## 2. High-Level Architecture

NoxML separates **runtime inference** (shipped inside games, tiny & fast, zero Python) from **training orchestration** (dev-only, talks to Python/PyTorch over Shared Memory or TCP):

```
┌───────────────────────────────────────────────────────────────────────────┐
│                     GAME / ENGINE (Noxiouse or Standalone)                │
│  ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────────────┐  │
│  │ Sensors / Obs   │─▶│  NoxML::Manager  │─▶│ Actuators / Action Apply │  │
│  │ (Ray/Grid/Vec/  │  │  • AgentRegistry │  │ (Continuous / Discrete / │  │
│  │  Buffer/Visual) │  │  • Schema + Hash │  │  Masked / Union)         │  │
│  └─────────────────┘  │  • DecisionSched │  └──────────────────────────┘  │
│                       │  • Memory (GRU)  │                                │
│                       └────┬────┬────┬───┘                                │
│                            │    │    │                                    │
│        ┌───────────────────┘    │    └────────────────────┐               │
│        ▼                        ▼                         ▼               │
│ ┌──────────────┐      ┌──────────────────┐      ┌──────────────────┐      │
│ │ Inference    │      │ Demo Recorder    │      │ Training Bridge  │      │
│ │ Engine       │      │ (.nrec writer &  │      │ (SharedMem / TCP │      │
│ │ • NativeSIMD │      │  reader, zstd)   │      │  + SideChannels) │      │
│ │ • ONNX RT    │      └──────────────────┘      └────────┬─────────┘      │
│ │ • (NoxRHI)   │                                         │                │
│ └──────────────┘                                         │ Binary IPC     │
└──────────────────────────────────────────────────────────┼────────────────┘
                                                           ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                     PYTHON TRAINING SUITE (python/noxml)                  │
│  • Gymnasium & PettingZoo standard Env adapters (SB3, CleanRL, SF, RLlib) │
│  • Built-in PyTorch Trainers: PPO, Recurrent-PPO, SAC, BC, GAIL,          │
│    Self-Play (Elo pool), MA-POCA (central critic), Curriculum Scheduler   │
│  • Exporters: .onnx (standard) and .nml (zero-dep flat binary for SIMD)   │
└───────────────────────────────────────────────────────────────────────────┘
```

### Module Independence Rules (Matching `E:\dev\Modules\*`)
- **Zero dependency** on `NoxCore`, `NoxRHI`, `NoxUI`, `SDL3`, `Jolt`, `Box2D`, or `EnTT`.
- **C++20 static library** (`NoxML::Core`, `NoxML::NoxML`) with optional **C ABI** (`include/NoxML/NoxML_C.h`) for C# (`NoxScriptCore` / Coral) or other languages.
- **Optional dependencies controlled by CMake options:**
  - `NOXML_ENABLE_ONNX` (`OFF` by default until user enables ONNX Runtime; built-in `NativeSIMD` backend works with zero external libs!).
  - `NOXML_ENABLE_TRAINING_BRIDGE` (`ON` in Editor/Dev, `OFF` in `NOX_DIST` shipping builds so training IPC code is stripped out!).
  - `NOXML_ENABLE_ZSTD` (optional compression for `.nrec` recordings).
  - `NOXML_BUILD_EXAMPLES` / `NOXML_BUILD_TESTS` (matching `NoxTasks`, `NoxNet`, `NoxMcp`).

---

## 3. Repository & Directory Layout (`E:\dev\Modules\NoxML`)

```
NoxML/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── DESIGN.md
├── THIRD_PARTY_NOTICES.md
├── .github/workflows/ci.yml
├── include/NoxML/
│   ├── NoxML.h                    # Umbrella header
│   ├── NoxML_C.h                  # Stable C ABI for C# / Coral / FFI
│   ├── Types.h                    # Tensor, TensorView, Shape, DType, AgentId, BehaviorId
│   ├── Schema.h                   # Structured Observation & Action Schema builder + 64-bit SchemaHash
│   ├── Sensor.h                   # ISensor, VectorSensor, RaySensorDesc, GridSensor, BufferSensor, VisualSensor
│   ├── Actuator.h                 # IActuator, Continuous, Discrete, MultiDiscrete, ExclusiveUnion, ActionMask
│   ├── Agent.h                    # AgentConfig, ControlMode, EpisodeEndReason (Terminated/Truncated), MemoryState
│   ├── Behavior.h                 # BehaviorSpec (schema + policy + decision period + team/group)
│   ├── Environment.h              # EnvironmentManager, DecisionRequester, SideChannel, CurriculumParams
│   ├── Recorder.h                 # DemoRecorder & DemoReader (.nrec binary format)
│   ├── Inference.h                # IInferenceBackend, ModelAsset (.nml / .onnx), BatchedEvaluator
│   └── TrainingBridge.h           # ITransport (SharedMemory / TcpSocket), SyncClient
├── src/
│   ├── Schema.cpp
│   ├── Sensor.cpp
│   ├── Actuator.cpp
│   ├── Environment.cpp
│   ├── Recorder.cpp
│   ├── Inference/
│   │   ├── NativeSimdBackend.cpp  # Zero-dep AVX2/NEON MLP + GRU + LSTM + Attention evaluator (.nml)
│   │   ├── OnnxRuntimeBackend.cpp # Optional ONNX Runtime (CPU / DirectML / CUDA / CoreML)
│   │   └── ModelLoader.cpp        # Schema hash verification + hot-reload watcher hook
│   ├── Bridge/
│   │   ├── Protocol.h             # Packed binary message protocol (Handshake, Step, Reset, SideChannel)
│   │   ├── SharedMemTransport.cpp # Win32 CreateFileMapping / POSIX shm_open + low-latency event sync
│   │   ├── TcpTransport.cpp       # Cross-platform loopback / LAN TCP socket transport
│   │   └── TrainingBridge.cpp
│   └── CInterface.cpp
├── python/
│   ├── pyproject.toml
│   └── noxml/
│       ├── __init__.py
│       ├── bridge.py              # SharedMem + TCP client matching Protocol.h
│       ├── gym_env.py             # Gymnasium VecEnv & PettingZoo ParallelEnv wrappers
│       ├── config.py              # YAML training config loader
│       ├── algorithms/
│       │   ├── ppo.py             # PPO + Recurrent PPO (GRU/LSTM) + Action Masking
│       │   ├── sac.py             # Soft Actor-Critic (continuous control)
│       │   ├── bc.py              # Behavioral Cloning (reads .nrec)
│       │   ├── gail.py            # Generative Adversarial Imitation Learning
│       │   ├── mapoca.py          # Multi-Agent Posthumous Credit Assignment (central critic)
│       │   └── selfplay.py        # Opponent snapshot pool + Elo matchmaking
│       ├── curriculum.py          # Threshold-based parameter scheduler + domain randomization
│       ├── exporter.py            # Export PyTorch policy → .onnx and .nml (with baked ObsNorm!)
│       └── cli.py                 # `noxml-train config.yaml`
├── examples/
│   ├── CartPole/                  # Classic 100-line C++ headless validation example (trains in ~15s)
│   ├── ArenaChase/                # Multi-agent 2D pursuit/evasion with RaySensor + ActionMask + SelfPlay
│   └── ImitationDemo/             # Record heuristic → BC warm-start → PPO fine-tune
└── tests/
    ├── SchemaTests.cpp            # Schema hashing, flattening, union/set padding, mask validation
    ├── InferenceTests.cpp         # NativeSIMD vs reference math (MLP, GRU, LSTM, Attention, ObsNorm)
    ├── RecorderTests.cpp          # .nrec round-trip write/read + episode boundaries
    └── BridgeTests.cpp            # Loopback SharedMem & TCP protocol stress tests
```

---

## 4. Deep-Dive Into Core Subsystems

### 4.1 Structured Observation & Action Schema (`Schema.h`)
Combines UE5 Learning Agents' composability with Unity's flat tensor efficiency:
- Every `BehaviorSpec` builds an **ObservationSchema** and **ActionSchema** at startup and computes a deterministic **64-bit `SchemaHash`** (FNV-1a over node types, shapes, and order).
- **Observation Nodes:**
  - `Float(count, scale)` / `Vec2` / `Vec3` / `Rotation` / `OneHot(numClasses)`
  - `FixedArray(count, childSchema)`
  - `VariableSet(maxElements, childSchema)` *(Unity `BufferSensor` + UE5 `SetObservation` — outputs `[maxElements, featDim]` + validity mask for attention pooling)*
  - `ExclusiveUnion(branches[])` *(selected branch + one-hot selector)*
  - `Grid2D(w, h, channels)` / `Grid3D(w, h, d, channels)` / `Image(w, h, channels, uint8|fp16)`
  - `Stack(frames, childSchema)` *(automatic ring-buffer stacking)*
- **Action Nodes:**
  - `Continuous(count, min, max)`
  - `Discrete(numChoices)` / `MultiDiscrete(branchSizes[])`
  - `ExclusiveUnion(branches[])` *(high-level choice + sub-action)*
- **Safety Guarantee:** When loading a `.nml` or `.onnx` model, `ModelLoader` checks `model.schemaHash == behavior.schemaHash` (or tensor shapes for external ONNX). Mismatches fail loudly with a clear diagnostic instead of feeding scrambled floats to the network.

### 4.2 Decision Scheduling & Recurrent Memory (`Environment.h`, `Agent.h`)
- **Decision Period (`decisionPeriod = N`):** Agent only evaluates policy every `N` physics ticks (e.g. every 4–5 ticks at 60 Hz → 12–15 Hz decisions), repeating the cached action in between.
- **Staggered Phases:** Automatically offsets `agent.tickOffset = agentIndex % decisionPeriod` so 200 agents split inference evenly across frames (zero frame-time spikes).
- **Recurrent Memory (`MemoryState`):**
  - If the policy uses a GRU or LSTM, `AgentManager` allocates a flat contiguous memory buffer (`[numAgents, numLayers, hiddenSize]` for GRU; ×2 for LSTM `(h, c)`).
  - Automatically zeroes an agent's slice on `ResetAgent()` and batches memory in/out during `EvaluateBatch()`.
- **Episode Lifecycle:**
  - `EndEpisode(agentId, EpisodeEndReason::Terminated)` → true terminal state (goal/death).
  - `EndEpisode(agentId, EpisodeEndReason::Truncated)` → hit `maxSteps` limit (PPO bootstraps value from critic instead of treating timeout as death!).
  - `EndGroupEpisode(groupId, ...)` + `AddGroupReward(groupId, reward)` → for team/MA-POCA training.

### 4.3 Dual Runtime Inference Engine (`Inference.h`)
1. **`NativeSimdBackend` (`.nml` format — built-in, zero external dependencies):**
   - Compact flat binary header: magic `"NXML"`, version, `schemaHash`, optional baked `RunningMeanStd` (mean + invStd), network graph (Linear, LayerNorm, ReLU/SiLU/Tanh/GELU, GRU, LSTM, MultiHeadAttention for `VariableSet`, Conv2D for `Grid`/`Visual`).
   - Uses **AVX2/FMA** on x64 and **NEON** on ARM64 with scalar fallback.
   - Evaluates a typical 2-layer 256-wide MLP for 64 agents in **< 0.1 ms** on CPU with zero dynamic allocations per frame.
   - Ships cleanly everywhere (Windows, Linux, macOS, Android, iOS) with zero extra DLLs.
2. **`OnnxRuntimeBackend` (`.onnx` format — optional via `NOXML_ENABLE_ONNX=ON`):**
   - Loads any standard `.onnx` exported by PyTorch, Unity ML-Agents, Stable-Baselines3, or CleanRL.
   - Supports CPU, DirectML (Windows), CUDA, and CoreML (macOS/iOS).
3. **Future `NoxRHI` Compute Backend:**
   - Because `IInferenceBackend` operates on flat contiguous `TensorView` batches, adding a GPU compute backend via `NoxRHI` later requires zero changes to agents, sensors, or games.

### 4.4 Binary IPC Training Bridge (`Bridge/`)
- **Why both Shared Memory and TCP?**
  - **Shared Memory (`SharedMemTransport`):** Near-zero serialization overhead when Python and `NoxRuntime --headless` run on the same machine (ideal for high-FPS physics or visual/image observations).
  - **TCP (`TcpTransport`):** Works across WSL2, Docker containers, or a remote Linux GPU training rig connected to a Windows desktop running `NoxEditor`.
- **Protocol Flow (Batched per Step):**
  1. `Handshake`: C++ sends `BehaviorSpec` schemas, agent counts, and protocol version; Python replies with training config + initial curriculum parameters + random seed.
  2. `Step`: C++ gathers all agents needing a decision this tick into contiguous arrays (`obs`, `actionMasks`, `rewards`, `groupRewards`, `terminated`, `truncated`), sends one batched packet, and receives batched `actions` (+ optional `SideChannel` messages like updated curriculum params).
  3. `Reset`: Python requests environment reset with a new `seed` and updated `CurriculumParams`.

### 4.5 Demonstration Recorder (`.nrec`) & Imitation Learning
- Binary chunked file format:
  - `Header` (magic `"NREC"`, `schemaHash`, `BehaviorSpec`, creation timestamp)
  - `EpisodeChunk[]` (each episode stores `stepCount`, `totalReward`, `terminated/truncated`, packed `obs[]`, `actions[]`, `masks[]`, `rewards[]`; optionally `zstd`-compressed).
- Enables three workflows:
  1. **Record human play** in `NoxEditor` (PIE mode) → train **Behavioral Cloning (BC)** in minutes.
  2. **GAIL** → discriminator rewards agent for behaving like human demos even in unseen states.
  3. **BC → PPO Fine-Tuning** → load BC weights as PPO's starting policy, then optimize with RL rewards!

---

## 5. How NoxML Plugs Into Noxiouse Engine Later

Following the exact pattern of `NoxCore/vendors/{NoxTasks,NoxNet,NoxAudio,NoxMcp}`:

1. **CMake (`E:\dev\noxiouse\CMakeLists.txt`):**
   ```cmake
   option(NOX_WITH_ML "Enable NoxML neural-network gameplay AI module" ON)
   if(NOX_WITH_ML)
       set(NOXML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
       set(NOXML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
       set(NOXML_ENABLE_TRAINING_BRIDGE $<NOT:$<BOOL:${NOX_DIST}>> CACHE BOOL "" FORCE)
       add_subdirectory(NoxCore/vendors/NoxML)
   endif()
   ```
2. **`NoxCore` Integration (thin glue layer `NoxCore/src/NoxCore/ML/`):**
   - **ECS Components (`Components.h`):** `MLAgentComponent` (behavior asset ref, `.nml`/`.onnx` model ref, control mode, decision period, team ID), `MLRaySensorComponent`, `MLGridSensorComponent`.
   - **Physics Hooks:** Wire `RayPerception3D` to `Physics3DScene` (Jolt) and `RayPerception2D` to Box2D; run batched sensor gathering + inference inside `SystemGraph` on `JobSystem` (`NoxTasks`) workers!
   - **Asset Pipeline:** Register `.nml` / `.onnx` (model assets) and `.nrec` (recording assets) in `AssetRegistry.nxr` + `VirtualFileSystem` (packed into `Content.npak` on `File > Package Game`) with live hot-reload.
3. **`NoxScriptCore` (C# API):**
   - Thin C# wrapper over `NoxML_C.h`:
     ```csharp
     public abstract class MLAgent : ScriptComponent {
         public virtual void CollectObservations(ObservationWriter obs) { }
         public virtual void WriteActionMask(ActionMaskWriter mask) { }
         public virtual void OnActionReceived(ActionReader actions) { }
         public virtual void Heuristic(ActionWriter actions) { }
         public void AddReward(float reward);
         public void EndEpisode(bool truncated = false);
     }
     ```
4. **`NoxRuntime` Headless Training Mode:**
   - Launch `NoxRuntime.exe --project MyGame.nproj --headless --ml-train --ml-port 5005 --time-scale 20` using `NRI_GRAPHICS_API_NONE` — Python spawns `N` parallel headless workers automatically!
5. **`NoxEditor` Tooling:**
   - **Viewport Debug Gizmos:** Draw ray sensor fans (green/red hits) and grid sensor cells for selected agents.
   - **ML Panel (`NoxUI`):** Start/Stop Demo Recording, switch agents between `Inference / Heuristic / Training / Record`, live reward & episode-length sparkline graphs, and one-click `Train (Python)` launcher.

---

## 6. Recommended Implementation Milestones

| Phase | Scope | Verification |
| :--- | :--- | :--- |
| **M1: Core + NativeSIMD Inference** | `Types`, `Schema` + hash, `Sensor`/`Actuator` abstractions, `NativeSimdBackend` (`.nml` MLP + GRU + ObsNorm), `CMakeLists.txt`, unit tests | `NoxMLTest` passes numerical parity against PyTorch reference outputs |
| **M2: IPC Bridge + Python Gymnasium** | `SharedMemTransport`, `TcpTransport`, `Protocol.h`, `python/noxml` Gymnasium `VecEnv` + `CartPole` C++ example | `CartPole` trains to max score (500) in < 20s via `noxml-train` PPO, exports `.nml`, runs standalone inference |
| **M3: Full RL & Imitation Suite** | `Recorder` (`.nrec`), `ActionMask`, `VariableSet`/Attention, `DecisionRequester`, `SideChannel`/Curriculum, `SAC`, `BC`, `GAIL`, `MA-POCA`, `Self-Play` + `ArenaChase` & `ImitationDemo` examples | All 3 examples train, export `.nml`/`.onnx`, and pass automated CI smoke tests |
| **M4: ONNX Runtime + C ABI** | Optional `OnnxRuntimeBackend`, `NoxML_C.h` C ABI, hot-reload hook | Load externally exported `.onnx` model from C & C++ |
| **M5: Noxiouse Integration** | `NoxCore/ML/` ECS components, Jolt/Box2D sensor glue, `NoxScriptCore` C# `MLAgent`, `NoxRuntime --headless --ml-train`, `NoxEditor` debug gizmos & ML panel | Train an enemy/racer in a Noxiouse project and run it in packaged `NoxRuntime` |
