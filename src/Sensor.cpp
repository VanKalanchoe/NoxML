#include "NoxML/Sensor.h"

#include <algorithm>
#include <cstring>

namespace NoxML
{
    ObservationWriter::ObservationWriter(float* dst, uint32_t capacity) noexcept
        : m_dst(dst), m_capacity(capacity)
    {
    }

    void ObservationWriter::WriteFloat(float v, float scale) noexcept
    {
        if (m_cursor < m_capacity)
        {
            m_dst[m_cursor++] = v * scale;
        }
        else
        {
            m_overflowed = true;
        }
    }

    void ObservationWriter::WriteVec2(float x, float y, float scale) noexcept
    {
        WriteFloat(x, scale);
        WriteFloat(y, scale);
    }

    void ObservationWriter::WriteVec3(float x, float y, float z, float scale) noexcept
    {
        WriteFloat(x, scale);
        WriteFloat(y, scale);
        WriteFloat(z, scale);
    }

    void ObservationWriter::WriteOneHot(uint32_t index, uint32_t numClasses) noexcept
    {
        for (uint32_t i = 0; i < numClasses; ++i)
            WriteFloat(i == index ? 1.0f : 0.0f);
    }

    void ObservationWriter::WriteSpan(std::span<const float> values, float scale) noexcept
    {
        for (float v : values)
            WriteFloat(v, scale);
    }

    void ObservationWriter::WriteZeros(uint32_t count) noexcept
    {
        for (uint32_t i = 0; i < count; ++i)
            WriteFloat(0.0f);
    }

    ObservationStack::ObservationStack(uint32_t frameFloats, uint32_t stackFrames)
    {
        Configure(frameFloats, stackFrames);
    }

    void ObservationStack::Configure(uint32_t frameFloats, uint32_t stackFrames)
    {
        m_frameFloats = frameFloats;
        m_stackFrames = std::max(1u, stackFrames);
        m_buffer.assign(static_cast<size_t>(m_frameFloats) * m_stackFrames, 0.0f);
        m_initialized = false;
    }

    void ObservationStack::Reset() noexcept
    {
        std::fill(m_buffer.begin(), m_buffer.end(), 0.0f);
        m_initialized = false;
    }

    void ObservationStack::Push(std::span<const float> frame) noexcept
    {
        if (m_frameFloats == 0 || frame.size() < m_frameFloats)
            return;

        if (!m_initialized || m_stackFrames == 1)
        {
            for (uint32_t s = 0; s < m_stackFrames; ++s)
            {
                std::memcpy(m_buffer.data() + static_cast<size_t>(s) * m_frameFloats,
                            frame.data(),
                            static_cast<size_t>(m_frameFloats) * sizeof(float));
            }
            m_initialized = true;
            return;
        }

        // Shift older frames left by 1 slot and write the newest frame at the end.
        const size_t shiftFloats = static_cast<size_t>(m_stackFrames - 1) * m_frameFloats;
        std::memmove(m_buffer.data(), m_buffer.data() + m_frameFloats, shiftFloats * sizeof(float));
        std::memcpy(m_buffer.data() + shiftFloats, frame.data(), static_cast<size_t>(m_frameFloats) * sizeof(float));
    }

    BufferSensor::BufferSensor(uint32_t maxElements, uint32_t elementFloats)
    {
        Configure(maxElements, elementFloats);
    }

    void BufferSensor::Configure(uint32_t maxElements, uint32_t elementFloats)
    {
        m_maxElements   = maxElements;
        m_elementFloats = elementFloats;
        m_elements.assign(static_cast<size_t>(m_maxElements) * m_elementFloats, 0.0f);
        m_validMask.assign(m_maxElements, 0.0f);
        m_count = 0;
    }

    void BufferSensor::Clear() noexcept
    {
        std::fill(m_elements.begin(), m_elements.end(), 0.0f);
        std::fill(m_validMask.begin(), m_validMask.end(), 0.0f);
        m_count = 0;
    }

    bool BufferSensor::Append(std::span<const float> element) noexcept
    {
        if (m_count >= m_maxElements || element.size() < m_elementFloats)
            return false;

        std::memcpy(m_elements.data() + static_cast<size_t>(m_count) * m_elementFloats,
                    element.data(),
                    static_cast<size_t>(m_elementFloats) * sizeof(float));
        m_validMask[m_count] = 1.0f;
        ++m_count;
        return true;
    }

    void BufferSensor::WriteTo(ObservationWriter& writer) const noexcept
    {
        writer.WriteSpan(m_elements);
        writer.WriteSpan(m_validMask);
    }

    void RayPerceptionEncoder::Encode(std::span<const RayHit> hits, uint32_t numTags, ObservationWriter& writer) noexcept
    {
        for (const RayHit& ray : hits)
        {
            writer.WriteFloat(ray.hit ? 1.0f : 0.0f);
            writer.WriteFloat(ray.hit ? std::clamp(ray.normalizedDist, 0.0f, 1.0f) : 1.0f);
            if (ray.hit)
                writer.WriteOneHot(ray.tagIndex, numTags);
            else
                writer.WriteZeros(numTags);
        }
    }
}
