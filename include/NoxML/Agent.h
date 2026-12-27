#pragma once

#include "Types.h"

#include <cstdint>
#include <vector>

namespace NoxML
{
    enum class ControlMode : uint8_t
    {
        Inference = 0, // Local neural network evaluation (.nml / .onnx)
        Training  = 1, // Driven by external Python trainer via IPC
        Heuristic = 2, // Driven by human input or scripted fallback
        Record    = 3, // Driven by Heuristic while recording .nrec demonstrations
    };

    enum class EpisodeEndReason : uint8_t
    {
        None       = 0,
        Terminated = 1, // True terminal state (death / goal -> value bootstrap = 0)
        Truncated  = 2, // Hit maxSteps time limit (PPO bootstraps value from critic)
    };

    enum class MemoryType : uint8_t
    {
        None = 0,
        GRU  = 1,
        LSTM = 2,
    };

    struct MemoryState
    {
        MemoryType type     = MemoryType::None;
        uint32_t numLayers  = 0;
        uint32_t hiddenSize = 0;
        // GRU: numLayers * hiddenSize floats; LSTM: 2 * numLayers * hiddenSize floats ([h..., c...]).
        std::vector<float> data;

        void Configure(MemoryType t, uint32_t layers, uint32_t hidden)
        {
            type       = t;
            numLayers  = layers;
            hiddenSize = hidden;
            const size_t multiplier = (type == MemoryType::LSTM) ? 2u : (type == MemoryType::GRU ? 1u : 0u);
            data.assign(static_cast<size_t>(numLayers) * hiddenSize * multiplier, 0.0f);
        }

        void Reset() noexcept
        {
            std::fill(data.begin(), data.end(), 0.0f);
        }

        size_t StateFloatCount() const noexcept { return data.size(); }
    };

    struct AgentConfig
    {
        BehaviorId behaviorId   = 0;
        GroupId groupId         = kInvalidGroupId;
        ControlMode controlMode = ControlMode::Inference;
        uint32_t decisionPeriod = 1; // Request decision every N steps (1 = every step)
        uint32_t maxSteps       = 0; // 0 = unlimited; > 0 auto-truncates at maxSteps
    };
}
