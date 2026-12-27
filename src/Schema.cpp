#include "NoxML/Schema.h"

#include <algorithm>

namespace NoxML
{
    namespace
    {
        constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ull;
        constexpr uint64_t kFnvPrime       = 1099511628211ull;

        void HashBytes(uint64_t& h, const void* data, size_t size) noexcept
        {
            const auto* bytes = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < size; ++i)
            {
                h ^= bytes[i];
                h *= kFnvPrime;
            }
        }

        template <typename T>
        void HashPod(uint64_t& h, const T& value) noexcept
        {
            HashBytes(h, &value, sizeof(T));
        }

        void HashObsNode(uint64_t& h, const ObsNode& node) noexcept
        {
            HashPod(h, static_cast<uint8_t>(node.kind));
            HashPod(h, node.count);
            HashPod(h, node.width);
            HashPod(h, node.height);
            HashPod(h, node.depth);
            HashPod(h, node.channels);
            const uint32_t childCount = static_cast<uint32_t>(node.children.size());
            HashPod(h, childCount);
            for (const ObsNode& child : node.children)
                HashObsNode(h, child);
        }

        void HashActionNode(uint64_t& h, const ActionNode& node) noexcept
        {
            HashPod(h, static_cast<uint8_t>(node.kind));
            HashPod(h, node.count);
            const uint32_t branchCount = static_cast<uint32_t>(node.branches.size());
            HashPod(h, branchCount);
            for (const ActionNode& branch : node.branches)
                HashActionNode(h, branch);
        }

        uint32_t CountContinuousNode(const ActionNode& node) noexcept
        {
            switch (node.kind)
            {
            case ActionNodeKind::Continuous:
                return node.count;
            case ActionNodeKind::Discrete:
                return 0;
            case ActionNodeKind::ExclusiveUnion:
            {
                uint32_t maxCont = 0;
                for (const ActionNode& b : node.branches)
                    maxCont = std::max(maxCont, CountContinuousNode(b));
                return maxCont;
            }
            }
            return 0;
        }

        void CollectDiscreteBranches(const ActionNode& node, std::vector<uint32_t>& outSizes)
        {
            switch (node.kind)
            {
            case ActionNodeKind::Continuous:
                break;
            case ActionNodeKind::Discrete:
                outSizes.push_back(node.count);
                break;
            case ActionNodeKind::ExclusiveUnion:
                outSizes.push_back(static_cast<uint32_t>(node.branches.size()));
                for (const ActionNode& b : node.branches)
                    CollectDiscreteBranches(b, outSizes);
                break;
            }
        }
    }

    uint32_t ObsNode::FlatFloatCount() const noexcept
    {
        switch (kind)
        {
        case ObsNodeKind::Float:
            return count;
        case ObsNodeKind::Vec2:
            return 2;
        case ObsNodeKind::Vec3:
            return 3;
        case ObsNodeKind::Rotation:
            return count;
        case ObsNodeKind::OneHot:
            return count;
        case ObsNodeKind::FixedArray:
            return children.empty() ? 0 : count * children[0].FlatFloatCount();
        case ObsNodeKind::VariableSet:
            // maxElements * elementFloats + maxElements validity mask floats
            return children.empty() ? 0 : count * (children[0].FlatFloatCount() + 1u);
        case ObsNodeKind::ExclusiveUnion:
        {
            uint32_t maxBranch = 0;
            for (const ObsNode& b : children)
                maxBranch = std::max(maxBranch, b.FlatFloatCount());
            return maxBranch + static_cast<uint32_t>(children.size());
        }
        case ObsNodeKind::Grid2D:
            return width * height * channels;
        case ObsNodeKind::Grid3D:
            return width * height * depth * channels;
        case ObsNodeKind::Image:
            return width * height * channels;
        case ObsNodeKind::Stack:
            return children.empty() ? 0 : count * children[0].FlatFloatCount();
        }
        return 0;
    }

    ObservationSchema& ObservationSchema::AddFloat(std::string name, uint32_t count, float scale)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::Float;
        n.count = count;
        n.scale = scale;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddVec2(std::string name, float scale)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::Vec2;
        n.count = 2;
        n.scale = scale;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddVec3(std::string name, float scale)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::Vec3;
        n.count = 3;
        n.scale = scale;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddRotation(std::string name, uint32_t components)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::Rotation;
        n.count = components;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddOneHot(std::string name, uint32_t numClasses)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::OneHot;
        n.count = numClasses;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddFixedArray(std::string name, uint32_t count, ObsNode element)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::FixedArray;
        n.count = count;
        n.children.push_back(std::move(element));
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddVariableSet(std::string name, uint32_t maxElements, ObsNode element)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::VariableSet;
        n.count = maxElements;
        n.children.push_back(std::move(element));
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddExclusiveUnion(std::string name, std::vector<ObsNode> branches)
    {
        ObsNode n;
        n.name     = std::move(name);
        n.kind     = ObsNodeKind::ExclusiveUnion;
        n.count    = static_cast<uint32_t>(branches.size());
        n.children = std::move(branches);
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddGrid2D(std::string name, uint32_t width, uint32_t height, uint32_t channels)
    {
        ObsNode n;
        n.name     = std::move(name);
        n.kind     = ObsNodeKind::Grid2D;
        n.width    = width;
        n.height   = height;
        n.channels = channels;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddGrid3D(std::string name, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels)
    {
        ObsNode n;
        n.name     = std::move(name);
        n.kind     = ObsNodeKind::Grid3D;
        n.width    = width;
        n.height   = height;
        n.depth    = depth;
        n.channels = channels;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddImage(std::string name, uint32_t width, uint32_t height, uint32_t channels)
    {
        ObsNode n;
        n.name     = std::move(name);
        n.kind     = ObsNodeKind::Image;
        n.width    = width;
        n.height   = height;
        n.channels = channels;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ObservationSchema& ObservationSchema::AddStacked(std::string name, uint32_t stackFrames, ObsNode child)
    {
        ObsNode n;
        n.name  = std::move(name);
        n.kind  = ObsNodeKind::Stack;
        n.count = std::max(1u, stackFrames);
        n.children.push_back(std::move(child));
        m_nodes.push_back(std::move(n));
        return *this;
    }

    uint32_t ObservationSchema::TotalFloatCount() const noexcept
    {
        uint32_t total = 0;
        for (const ObsNode& n : m_nodes)
            total += n.FlatFloatCount();
        return total;
    }

    SchemaHash ObservationSchema::ComputeHash() const noexcept
    {
        uint64_t h = kFnvOffsetBasis;
        const uint32_t nodeCount = static_cast<uint32_t>(m_nodes.size());
        HashPod(h, nodeCount);
        for (const ObsNode& n : m_nodes)
            HashObsNode(h, n);
        return h;
    }

    ActionSchema& ActionSchema::AddContinuous(std::string name, uint32_t count, float minValue, float maxValue)
    {
        ActionNode n;
        n.name     = std::move(name);
        n.kind     = ActionNodeKind::Continuous;
        n.count    = count;
        n.minValue = minValue;
        n.maxValue = maxValue;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ActionSchema& ActionSchema::AddDiscrete(std::string name, uint32_t numChoices)
    {
        ActionNode n;
        n.name  = std::move(name);
        n.kind  = ActionNodeKind::Discrete;
        n.count = numChoices;
        m_nodes.push_back(std::move(n));
        return *this;
    }

    ActionSchema& ActionSchema::AddExclusiveUnion(std::string name, std::vector<ActionNode> branches)
    {
        ActionNode n;
        n.name     = std::move(name);
        n.kind     = ActionNodeKind::ExclusiveUnion;
        n.count    = static_cast<uint32_t>(branches.size());
        n.branches = std::move(branches);
        m_nodes.push_back(std::move(n));
        return *this;
    }

    uint32_t ActionSchema::ContinuousCount() const noexcept
    {
        uint32_t total = 0;
        for (const ActionNode& n : m_nodes)
            total += CountContinuousNode(n);
        return total;
    }

    uint32_t ActionSchema::DiscreteBranchCount() const noexcept
    {
        return static_cast<uint32_t>(DiscreteBranchSizes().size());
    }

    std::vector<uint32_t> ActionSchema::DiscreteBranchSizes() const
    {
        std::vector<uint32_t> sizes;
        for (const ActionNode& n : m_nodes)
            CollectDiscreteBranches(n, sizes);
        return sizes;
    }

    uint32_t ActionSchema::TotalActionMaskSize() const noexcept
    {
        uint32_t total = 0;
        for (uint32_t s : DiscreteBranchSizes())
            total += s;
        return total;
    }

    SchemaHash ActionSchema::ComputeHash() const noexcept
    {
        uint64_t h = kFnvOffsetBasis;
        const uint32_t nodeCount = static_cast<uint32_t>(m_nodes.size());
        HashPod(h, nodeCount);
        for (const ActionNode& n : m_nodes)
            HashActionNode(h, n);
        return h;
    }

    SchemaHash CombineSchemaHashes(SchemaHash obsHash, SchemaHash actionHash) noexcept
    {
        uint64_t h = kFnvOffsetBasis;
        HashPod(h, obsHash);
        HashPod(h, actionHash);
        return h;
    }
}
