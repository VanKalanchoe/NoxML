# NoxML

Standalone C++20 machine learning, reinforcement learning, imitation learning, and neural-network inference library — designed for **Noxiouse** and reusable in any C++20 engine.

- **Architecture & full feature specification:** see [DESIGN.md](DESIGN.md).
- **Feature parity targets:** Unity ML-Agents + Sentis, Unreal Engine 5.5/5.6 Learning Agents + NNE, and Godot RL Agents.
- **Zero engine coupling:** no dependency on `NoxCore`, `NoxRHI`, `NoxUI`, `SDL3`, or `Jolt` — integrates via clean C++20 / C ABI (`NoxML_C.h`) interfaces.
