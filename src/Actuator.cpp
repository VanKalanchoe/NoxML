#include "NoxML/Actuator.h"

#include <algorithm>

namespace NoxML
{
    void ActionBuffer::Configure(const ActionSchema& schema)
    {
        continuous.assign(schema.ContinuousCount(), 0.0f);
        discreteBranchSizes = schema.DiscreteBranchSizes();
        discrete.assign(discreteBranchSizes.size(), 0);
        uint32_t totalMask = 0;
        for (uint32_t s : discreteBranchSizes)
            totalMask += s;
        discreteMask.assign(totalMask, 1u);
    }

    void ActionBuffer::ClearActions() noexcept
    {
        std::fill(continuous.begin(), continuous.end(), 0.0f);
        std::fill(discrete.begin(), discrete.end(), 0);
    }

    void ActionBuffer::ResetMasksAllowAll() noexcept
    {
        std::fill(discreteMask.begin(), discreteMask.end(), uint8_t{ 1 });
    }

    void ActionMaskWriter::SetActionEnabled(uint32_t branch, uint32_t actionIndex, bool enabled) noexcept
    {
        if (!m_buffer || branch >= m_buffer->discreteBranchSizes.size())
            return;
        if (actionIndex >= m_buffer->discreteBranchSizes[branch])
            return;
        size_t offset = 0;
        for (uint32_t b = 0; b < branch; ++b)
            offset += m_buffer->discreteBranchSizes[b];
        m_buffer->discreteMask[offset + actionIndex] = enabled ? 1u : 0u;
    }

    void ActionMaskWriter::DisableAllExcept(uint32_t branch, uint32_t actionIndex) noexcept
    {
        if (!m_buffer || branch >= m_buffer->discreteBranchSizes.size())
            return;
        const uint32_t branchSize = m_buffer->discreteBranchSizes[branch];
        if (actionIndex >= branchSize)
            return;
        size_t offset = 0;
        for (uint32_t b = 0; b < branch; ++b)
            offset += m_buffer->discreteBranchSizes[b];
        for (uint32_t i = 0; i < branchSize; ++i)
            m_buffer->discreteMask[offset + i] = (i == actionIndex) ? 1u : 0u;
    }

    float ActionReader::ReadContinuous(uint32_t index) const noexcept
    {
        if (!m_buffer || index >= m_buffer->continuous.size())
            return 0.0f;
        return m_buffer->continuous[index];
    }

    int32_t ActionReader::ReadDiscrete(uint32_t branch) const noexcept
    {
        if (!m_buffer || branch >= m_buffer->discrete.size())
            return 0;
        return m_buffer->discrete[branch];
    }

    void ActionWriter::WriteContinuous(uint32_t index, float value) noexcept
    {
        if (!m_buffer || index >= m_buffer->continuous.size())
            return;
        m_buffer->continuous[index] = value;
    }

    void ActionWriter::WriteDiscrete(uint32_t branch, int32_t choice) noexcept
    {
        if (!m_buffer || branch >= m_buffer->discrete.size())
            return;
        const uint32_t size = m_buffer->discreteBranchSizes[branch];
        if (size == 0)
            return;
        m_buffer->discrete[branch] = std::clamp(choice, 0, static_cast<int32_t>(size - 1));
    }
}
