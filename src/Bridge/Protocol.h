#pragma once

#include <cstdint>

namespace NoxML::Protocol
{
    constexpr uint32_t kProtocolMagic   = 0x504D584Eu; // "NXMP"
    constexpr uint32_t kProtocolVersion = 1u;

    enum class MsgType : uint8_t
    {
        HandshakeReq = 1, // C++ -> Python: behaviors, obs/act dims, schema hashes, agent count
        HandshakeAck = 2, // Python -> C++: initial seed, curriculum params
        StepData     = 3, // C++ -> Python: batched obs, masks, rewards, groupRewards, terminated, truncated, metrics
        StepActions  = 4, // Python -> C++: batched continuous/discrete actions, reset flags, seed, updated curriculum params
        Shutdown     = 5, // Either side: clean stop
    };
}
