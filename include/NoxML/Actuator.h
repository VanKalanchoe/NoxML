#pragma once

#include "Types.h"
#include "Schema.h"

#include <cstdint>
#include <vector>

namespace NoxML
{
    // Holds one agent's continuous + discrete actions and per-step discrete action masks.
    struct ActionBuffer
    {
        std::vector<float> continuous;
        std::vector<int32_t> discrete;
        // Flat boolean mask (1 = allowed, 0 = masked out) across all discrete branches concatenated.
        std::vector<uint8_t> discreteMask;
        std::vector<uint32_t> discreteBranchSizes;

        void Configure(const ActionSchema& schema);
        void ClearActions() noexcept;
        void ResetMasksAllowAll() noexcept;
    };

    class ActionMaskWriter
    {
    public:
        explicit ActionMaskWriter(ActionBuffer& buffer) noexcept : m_buffer(&buffer) {}

        void SetActionEnabled(uint32_t branch, uint32_t actionIndex, bool enabled) noexcept;
        void DisableAllExcept(uint32_t branch, uint32_t actionIndex) noexcept;

    private:
        ActionBuffer* m_buffer = nullptr;
    };

    class ActionReader
    {
    public:
        explicit ActionReader(const ActionBuffer& buffer) noexcept : m_buffer(&buffer) {}

        float ReadContinuous(uint32_t index) const noexcept;
        int32_t ReadDiscrete(uint32_t branch) const noexcept;
        uint32_t ContinuousCount() const noexcept { return static_cast<uint32_t>(m_buffer->continuous.size()); }
        uint32_t DiscreteCount() const noexcept { return static_cast<uint32_t>(m_buffer->discrete.size()); }

    private:
        const ActionBuffer* m_buffer = nullptr;
    };

    class ActionWriter
    {
    public:
        explicit ActionWriter(ActionBuffer& buffer) noexcept : m_buffer(&buffer) {}

        void WriteContinuous(uint32_t index, float value) noexcept;
        void WriteDiscrete(uint32_t branch, int32_t choice) noexcept;

    private:
        ActionBuffer* m_buffer = nullptr;
    };
}
