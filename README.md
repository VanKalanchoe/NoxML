# NoxML

[![CI](https://github.com/VanKalanchoe/NoxML/actions/workflows/ci.yml/badge.svg)](https://github.com/VanKalanchoe/NoxML/actions/workflows/ci.yml)

A standalone C++20 machine learning, reinforcement learning, imitation learning, and neural-network inference library — designed for **Noxiouse** and reusable in any C++20 engine.

`NoxML` has **zero** required third-party C++ dependencies (no `NoxCore`, `NoxRHI`, `NoxUI`, `SDL3`, `Jolt`, or `EnTT` coupling) and ships with both a C++20 API and a C ABI (`NoxML_C.h`) for C# / scripting / foreign-language bindings.

- **Full architecture & specification:** see [DESIGN.md](DESIGN.md).

---

## Key Features

1. **Zero-Dependency Native SIMD Inference (`.nml`):**
   - Built-in AVX2/FMA C++20 inference backend (`NativeSimdBackend`) supporting `Linear`, `LayerNorm`, `ReLU`, `Tanh`, `SiLU`, `GELU`, `Sigmoid`, `GRU`, `LSTM`, `MultiHeadAttention`, `Conv2D`, and baked `RunningObsNorm`.
   - Optional ONNX Runtime backend (`OnnxRuntimeBackend`, gated by `NOXML_ENABLE_ONNX=ON`).
2. **Structured Schemas & Sensors:**
   - Strongly typed observation & action schemas (`Schema.h`) with 64-bit schema hashing to prevent mismatched policy loads.
   - `ObservationStack` (frame stacking), `BufferSensor` (variable-length entity sets), `RayPerceptionEncoder`, `ActionBuffer`, and `ActionMaskWriter`.
3. **Multi-Agent Environment & Training Bridge:**
   - `EnvironmentManager` with staggered `decisionPeriod`, team groups (cooperative/competitive rewards), curriculum parameters, and automatic episode truncation.
   - Binary framed IPC over TCP (`TcpTransport`) and Win32 Shared Memory (`SharedMemTransport`).
4. **Imitation Learning Recorder (`.nrec`):**
   - `DemoRecorder` / `DemoReader` for recording human or scripted gameplay demonstrations directly from the engine.
5. **Python Training Suite (`python/noxml`):**
   - `bridge.py` (TCP + Win32 Shared Memory + multi-process headless launcher), `exporter.py` (`.nml` & `.onnx`), `curriculum.py`, `recorder.py`.
   - Wrappers for **Gymnasium** (`NoxMLGymEnv`), **Stable-Baselines3** (`NoxMLSB3VecEnv`), **Ray RLlib** (`NoxMLRLlibEnv`), **CleanRL** (`NoxMLCleanRLVecEnv`), **Sample Factory** (`NoxMLSampleFactoryEnv`), and **PettingZoo** (`NoxMLPettingZooEnv`).
   - Standalone PyTorch trainers: **PPO** (MLP, GRU, LSTM via `--recurrent none|gru|lstm`), **SAC**, **Behavioral Cloning (BC)**, **GAIL**, **Self-Play** (Elo pool), and **MA-POCA**.

---

## Quick Start

### C++ Build & Tests
```bat
cmake -S . -B build -A x64 -DNOXML_BUILD_EXAMPLES=ON -DNOXML_BUILD_TESTS=ON
cmake --build build --config Release --parallel
build\Release\NoxMLTest.exe
```

### Python Training Environment
```bat
scripts\setup_python.bat
```
Creates an isolated `.venv` in `python\.venv`, installs `noxml[train]` (`numpy`, `torch`, `gymnasium`), and verifies imports before exiting.

Run PPO against a live engine or headless `CartPole` / `NoxRuntime` bridge:
```bat
python\.venv\Scripts\noxml-ppo.exe --port 5005 --export policy.nml
```

---

## CMake Options

| Option | Default | Description |
|---|---|---|
| `NOXML_BUILD_EXAMPLES` | `ON` | Build standalone `CartPole` example |
| `NOXML_BUILD_TESTS` | `ON` | Build standalone `NoxMLTest` unit test suite |
| `NOXML_ENABLE_ONNX` | `OFF` | Enable optional ONNX Runtime inference backend |
| `NOXML_ENABLE_TRAINING_BRIDGE` | `ON` | Enable TCP / Shared Memory IPC training bridge (disable for shipping builds) |
| `NOXML_ENABLE_AVX2` | `ON` | Enable AVX2/FMA SIMD acceleration on x86_64 |

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
