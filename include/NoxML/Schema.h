#pragma once

#include "Types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace NoxML
{
    // -------------------------------------------------------------------------
    // Observation Schema (UE5 Learning Agents + Unity ML-Agents + Godot RL)
    // -------------------------------------------------------------------------
    enum class ObsNodeKind : uint8_t
    {
        Float          = 0, // N scalar floats (optionally scaled)
        Vec2           = 1,
        Vec3           = 2,
        Rotation       = 3, // quaternion (4) or sin/cos heading (2) -> stored as count floats
        OneHot         = 4, // numClasses floats (0 or 1)
        FixedArray     = 5, // count * child
        VariableSet    = 6, // up to maxElements * child + maxElements validity mask floats (BufferSensor / Attention)
        ExclusiveUnion = 7, // max(branchSizes) + numBranches one-hot selector
        Grid2D         = 8, // width * height * channels
        Grid3D         = 9, // width * height * depth * channels
        Image          = 10, // width * height * channels (visual CNN sensor)
        Stack          = 11, // stackFrames * child
    };

    struct ObsNode
    {
        std::string name;
        ObsNodeKind kind   = ObsNodeKind::Float;
        uint32_t count     = 1; // Float count, OneHot classes, FixedArray len, VariableSet maxElements, Stack frames
        uint32_t width     = 0; // Grid / Image
        uint32_t height    = 0;
        uint32_t depth     = 0; // Grid3D
        uint32_t channels  = 0; // Grid / Image
        float scale        = 1.0f;
        std::vector<ObsNode> children; // FixedArray/VariableSet/Stack: 1 child; ExclusiveUnion: N branches

        uint32_t FlatFloatCount() const noexcept;
    };

    class ObservationSchema
    {
    public:
        ObservationSchema& AddFloat(std::string name, uint32_t count = 1, float scale = 1.0f);
        ObservationSchema& AddVec2(std::string name, float scale = 1.0f);
        ObservationSchema& AddVec3(std::string name, float scale = 1.0f);
        ObservationSchema& AddRotation(std::string name, uint32_t components = 4);
        ObservationSchema& AddOneHot(std::string name, uint32_t numClasses);
        ObservationSchema& AddFixedArray(std::string name, uint32_t count, ObsNode element);
        ObservationSchema& AddVariableSet(std::string name, uint32_t maxElements, ObsNode element);
        ObservationSchema& AddExclusiveUnion(std::string name, std::vector<ObsNode> branches);
        ObservationSchema& AddGrid2D(std::string name, uint32_t width, uint32_t height, uint32_t channels);
        ObservationSchema& AddGrid3D(std::string name, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels);
        ObservationSchema& AddImage(std::string name, uint32_t width, uint32_t height, uint32_t channels);
        ObservationSchema& AddStacked(std::string name, uint32_t stackFrames, ObsNode child);

        const std::vector<ObsNode>& Nodes() const noexcept { return m_nodes; }
        uint32_t TotalFloatCount() const noexcept;
        SchemaHash ComputeHash() const noexcept;

    private:
        std::vector<ObsNode> m_nodes;
    };

    // -------------------------------------------------------------------------
    // Action Schema (Continuous, Discrete, MultiDiscrete, Mixed, ExclusiveUnion)
    // -------------------------------------------------------------------------
    enum class ActionNodeKind : uint8_t
    {
        Continuous     = 0, // count floats in [minVal, maxVal]
        Discrete       = 1, // 1 int choice in [0, numChoices - 1]
        ExclusiveUnion = 2, // 1 branch choice + branch-specific sub-actions
    };

    struct ActionNode
    {
        std::string name;
        ActionNodeKind kind = ActionNodeKind::Continuous;
        uint32_t count      = 1;     // Continuous count or Discrete numChoices
        float minValue      = -1.0f; // Continuous clamp min
        float maxValue      = 1.0f;  // Continuous clamp max
        std::vector<ActionNode> branches; // ExclusiveUnion sub-actions
    };

    class ActionSchema
    {
    public:
        ActionSchema& AddContinuous(std::string name, uint32_t count = 1, float minValue = -1.0f, float maxValue = 1.0f);
        ActionSchema& AddDiscrete(std::string name, uint32_t numChoices);
        ActionSchema& AddExclusiveUnion(std::string name, std::vector<ActionNode> branches);

        const std::vector<ActionNode>& Nodes() const noexcept { return m_nodes; }
        uint32_t ContinuousCount() const noexcept;
        uint32_t DiscreteBranchCount() const noexcept;
        std::vector<uint32_t> DiscreteBranchSizes() const;
        uint32_t TotalActionMaskSize() const noexcept;
        SchemaHash ComputeHash() const noexcept;

    private:
        std::vector<ActionNode> m_nodes;
    };

    // Combines observation + action schema hashes into one behavior signature.
    SchemaHash CombineSchemaHashes(SchemaHash obsHash, SchemaHash actionHash) noexcept;
}
