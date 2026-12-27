#pragma once

#include "Types.h"
#include "Schema.h"

#include <cstdint>
#include <string>
#include <vector>

namespace NoxML
{
    // Safe, sequential writer for filling an agent's flat observation buffer.
    class ObservationWriter
    {
    public:
        ObservationWriter(float* dst, uint32_t capacity) noexcept;

        void WriteFloat(float v, float scale = 1.0f) noexcept;
        void WriteVec2(float x, float y, float scale = 1.0f) noexcept;
        void WriteVec3(float x, float y, float z, float scale = 1.0f) noexcept;
        void WriteOneHot(uint32_t index, uint32_t numClasses) noexcept;
        void WriteSpan(std::span<const float> values, float scale = 1.0f) noexcept;
        void WriteZeros(uint32_t count) noexcept;

        uint32_t Written() const noexcept { return m_cursor; }
        uint32_t Capacity() const noexcept { return m_capacity; }
        bool Overflowed() const noexcept { return m_overflowed; }

    private:
        float* m_dst        = nullptr;
        uint32_t m_capacity = 0;
        uint32_t m_cursor   = 0;
        bool m_overflowed   = false;
    };

    // Ring buffer that stacks the last `stackFrames` observations of `frameFloats` each.
    class ObservationStack
    {
    public:
        ObservationStack() = default;
        ObservationStack(uint32_t frameFloats, uint32_t stackFrames);

        void Configure(uint32_t frameFloats, uint32_t stackFrames);
        void Reset() noexcept;
        // Pushes a new frame (oldest frame is evicted); on first push after Reset, replicates across all slots.
        void Push(std::span<const float> frame) noexcept;

        uint32_t FrameFloats() const noexcept { return m_frameFloats; }
        uint32_t StackFrames() const noexcept { return m_stackFrames; }
        uint32_t TotalFloats() const noexcept { return m_frameFloats * m_stackFrames; }
        TensorView View() const noexcept { return { m_buffer.data(), m_buffer.size() }; }

    private:
        uint32_t m_frameFloats = 0;
        uint32_t m_stackFrames = 1;
        bool m_initialized     = false;
        std::vector<float> m_buffer;
    };

    // Variable-length entity observation buffer (Unity BufferSensor / UE5 SetObservation).
    // Stores up to `maxElements` entities of `elementFloats` each plus a trailing `maxElements` validity mask (1.0 / 0.0).
    class BufferSensor
    {
    public:
        BufferSensor() = default;
        BufferSensor(uint32_t maxElements, uint32_t elementFloats);

        void Configure(uint32_t maxElements, uint32_t elementFloats);
        void Clear() noexcept;
        bool Append(std::span<const float> element) noexcept;
        void WriteTo(ObservationWriter& writer) const noexcept;

        uint32_t Count() const noexcept { return m_count; }
        uint32_t MaxElements() const noexcept { return m_maxElements; }
        uint32_t ElementFloats() const noexcept { return m_elementFloats; }
        uint32_t TotalFloats() const noexcept { return m_maxElements * (m_elementFloats + 1); }

    private:
        uint32_t m_maxElements   = 0;
        uint32_t m_elementFloats = 0;
        uint32_t m_count         = 0;
        std::vector<float> m_elements;
        std::vector<float> m_validMask;
    };

    // Engine-agnostic raycast hit result (fed by Jolt / Box2D / custom physics).
    struct RayHit
    {
        bool hit               = false;
        float normalizedDist   = 1.0f; // [0, 1] fraction of maxDistance
        uint32_t tagIndex      = 0;    // [0, numTags - 1]
    };

    // Encodes a fan/sphere of ray hits into `[hitFlag, normalizedDist, oneHot(tag)]` per ray.
    class RayPerceptionEncoder
    {
    public:
        static uint32_t FloatsPerRay(uint32_t numTags) noexcept { return 2u + numTags; }
        static uint32_t TotalFloats(uint32_t numRays, uint32_t numTags) noexcept { return numRays * FloatsPerRay(numTags); }
        static void Encode(std::span<const RayHit> hits, uint32_t numTags, ObservationWriter& writer) noexcept;
    };

    class ISensor
    {
    public:
        virtual ~ISensor() = default;
        virtual std::string_view Name() const noexcept = 0;
        virtual ObsNode DescribeSchema() const = 0;
        virtual void Collect(ObservationWriter& writer) = 0;
        virtual void Reset() {}
    };
}
