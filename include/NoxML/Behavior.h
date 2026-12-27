#pragma once

#include "Types.h"
#include "Schema.h"
#include "Agent.h"
#include "Inference.h"

#include <memory>
#include <string>

namespace NoxML
{
    struct BehaviorSpec
    {
        std::string name;
        ObservationSchema observations;
        ActionSchema actions;
        MemoryType memoryType     = MemoryType::None;
        uint32_t memoryLayers     = 0;
        uint32_t memoryHiddenSize = 0;
        uint32_t stackFrames      = 1; // 1 = no stacking; >1 automatically stacks observations per agent

        // Optional inference backend attached for agents in ControlMode::Inference
        std::shared_ptr<IInferenceBackend> inferenceBackend;

        SchemaHash ComputeHash() const noexcept
        {
            return CombineSchemaHashes(observations.ComputeHash(), actions.ComputeHash());
        }

        uint32_t ObservationFloatCount() const noexcept
        {
            return observations.TotalFloatCount() * (stackFrames > 0 ? stackFrames : 1u);
        }
    };
}
