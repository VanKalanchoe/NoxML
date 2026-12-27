# Third-Party Notices — NoxML

NoxML itself is licensed under the **MIT License** (see [LICENSE](LICENSE)).

The core C++20 library (`NoxML`), native SIMD inference backend (`.nml`), IPC training bridge (`TcpTransport` / `SharedMemTransport`), `.nrec` demo recorder, and C ABI (`NoxML_C.h`) have **zero required third-party C++ dependencies** (standard C++20 STL + platform sockets/shared-memory APIs only).

When optional backends or Python training tools are enabled, the following third-party packages may be used:

---

### Optional C++ Backend
- **ONNX Runtime** (optional, gated by `NOXML_ENABLE_ONNX=ON`) — MIT License  
  Copyright (c) Microsoft Corporation.  
  https://github.com/microsoft/onnxruntime

### Optional Python Training Suite (`python/`)
- **NumPy** — BSD-3-Clause License (https://numpy.org/)
- **PyTorch** (`[train]` extra) — BSD-3-Clause License (https://pytorch.org/)
- **Gymnasium** (`[train]` extra) — MIT License (https://gymnasium.farama.org/)
- **Stable-Baselines3** (optional wrapper) — MIT License (https://github.com/DLR-RM/stable-baselines3)
- **PettingZoo** (optional wrapper) — MIT License (https://pettingzoo.farama.org/)

---

## MIT License Text
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
