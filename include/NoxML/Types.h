#pragma once

#include <cstdint>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace NoxML
{
    using AgentId    = uint32_t;
    using GroupId    = uint32_t;
    using BehaviorId = uint32_t;
    using SchemaHash = uint64_t;

    constexpr AgentId    kInvalidAgentId    = ~0u;
    constexpr GroupId    kInvalidGroupId    = ~0u;
    constexpr BehaviorId kInvalidBehaviorId = ~0u;

    enum class DType : uint8_t
    {
        Float32 = 0,
        Float16 = 1,
        Int32   = 2,
        UInt8   = 3,
    };

    enum class LogLevel : uint8_t
    {
        Info  = 0,
        Warn  = 1,
        Error = 2,
    };

    using LogCallback = void (*)(LogLevel level, std::string_view message, void* userData);

    struct TensorShape
    {
        std::vector<uint32_t> dims;

        uint64_t ElementCount() const noexcept
        {
            if (dims.empty())
                return 0;
            uint64_t count = 1;
            for (uint32_t d : dims)
                count *= d;
            return count;
        }

        bool operator==(const TensorShape& other) const noexcept = default;
    };

    struct TensorView
    {
        const float* data = nullptr;
        size_t count      = 0;

        constexpr TensorView() = default;
        constexpr TensorView(const float* ptr, size_t n) : data(ptr), count(n) {}
        constexpr TensorView(std::span<const float> s) : data(s.data()), count(s.size()) {}

        constexpr const float& operator[](size_t i) const noexcept { return data[i]; }
        constexpr bool Empty() const noexcept { return data == nullptr || count == 0; }
        constexpr std::span<const float> Span() const noexcept { return { data, count }; }
    };

    struct MutableTensorView
    {
        float* data  = nullptr;
        size_t count = 0;

        constexpr MutableTensorView() = default;
        constexpr MutableTensorView(float* ptr, size_t n) : data(ptr), count(n) {}
        constexpr MutableTensorView(std::span<float> s) : data(s.data()), count(s.size()) {}

        constexpr float& operator[](size_t i) const noexcept { return data[i]; }
        constexpr bool Empty() const noexcept { return data == nullptr || count == 0; }
        constexpr std::span<float> Span() const noexcept { return { data, count }; }
        constexpr operator TensorView() const noexcept { return { data, count }; }
    };

    struct Result
    {
        bool ok = true;
        std::string error;

        static Result Ok() { return { true, {} }; }
        static Result Fail(std::string msg) { return { false, std::move(msg) }; }

        explicit operator bool() const noexcept { return ok; }
    };
}
