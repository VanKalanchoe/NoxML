#pragma once

#include "Types.h"
#include "Agent.h"
#include "Behavior.h"
#include "Sensor.h"
#include "Actuator.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace NoxML
{
    class TrainingBridge;

    // Two-way environment parameters (Curriculum Learning / Domain Randomization) and metric logging.
    class CurriculumParams
    {
    public:
        void SetFloat(const std::string& name, float value);
        float GetFloat(const std::string& name, float defaultValue = 0.0f) const;
        bool Has(const std::string& name) const;
        const std::unordered_map<std::string, float>& All() const noexcept { return m_params; }

        void LogMetric(const std::string& name, float value);
        std::unordered_map<std::string, float> ConsumeMetrics();

    private:
        std::unordered_map<std::string, float> m_params;
        std::unordered_map<std::string, float> m_pendingMetrics;
    };

    using HeuristicCallback = std::function<void(AgentId agentId, TensorView obs, ActionWriter& actions)>;
    using ResetCallback     = std::function<void(AgentId agentId, uint64_t seed)>;

    // Central manager for behaviors, agents, teams/groups, decision staggering, recurrent memory, and batched stepping.
    class EnvironmentManager
    {
    public:
        EnvironmentManager() = default;

        BehaviorId RegisterBehavior(BehaviorSpec spec);
        const BehaviorSpec* GetBehavior(BehaviorId id) const noexcept;
        void SetBehaviorBackend(BehaviorId id, std::shared_ptr<IInferenceBackend> backend);

        GroupId CreateGroup(BehaviorId behaviorId);
        void AddGroupReward(GroupId groupId, float reward) noexcept;
        void EndGroupEpisode(GroupId groupId, EpisodeEndReason reason = EpisodeEndReason::Terminated) noexcept;

        AgentId RegisterAgent(const AgentConfig& config);
        void UnregisterAgent(AgentId agentId);
        void SetControlMode(AgentId agentId, ControlMode mode) noexcept;
        void SetHeuristicCallback(BehaviorId behaviorId, HeuristicCallback cb);
        void SetResetCallback(ResetCallback cb);

        // Per-step agent interaction
        ObservationWriter BeginObservation(AgentId agentId) noexcept;
        void EndObservation(AgentId agentId) noexcept;
        ActionMaskWriter GetActionMaskWriter(AgentId agentId) noexcept;
        ActionReader GetActionReader(AgentId agentId) const noexcept;
        ActionWriter GetActionWriter(AgentId agentId) noexcept;

        void AddReward(AgentId agentId, float reward) noexcept;
        void SetReward(AgentId agentId, float reward) noexcept;
        void EndEpisode(AgentId agentId, EpisodeEndReason reason = EpisodeEndReason::Terminated) noexcept;
        void ResetAgent(AgentId agentId, uint64_t seed = 0) noexcept;

        bool NeedsDecisionThisStep(AgentId agentId) const noexcept;
        uint32_t AgentStepCount(AgentId agentId) const noexcept;
        EpisodeEndReason LastEndReason(AgentId agentId) const noexcept;

        // Advances one simulation tick:
        // - Runs batched local inference for ControlMode::Inference agents whose decision tick arrived
        // - Exchanges observations/rewards/dones <-> actions with Python for ControlMode::Training agents
        // - Calls HeuristicCallback for ControlMode::Heuristic / Record agents
        Result Step(TrainingBridge* bridge = nullptr);

        CurriculumParams& Params() noexcept { return m_params; }
        const CurriculumParams& Params() const noexcept { return m_params; }
        uint64_t GlobalStep() const noexcept { return m_globalStep; }
        const std::vector<BehaviorSpec>& Behaviors() const noexcept { return m_behaviors; }
        uint32_t ActiveAgentCount() const noexcept;

        // Internal accessors for TrainingBridge
        struct AgentSlot
        {
            bool active                  = false;
            AgentConfig config{};
            uint32_t tickOffset          = 0;
            uint32_t stepCount           = 0;
            float reward                 = 0.0f;
            float groupReward            = 0.0f;
            EpisodeEndReason endReason   = EpisodeEndReason::None;
            std::vector<float> rawObs;
            ObservationStack obsStack;
            ActionBuffer actions;
            MemoryState memory;
        };

        const std::vector<AgentSlot>& Agents() const noexcept { return m_agents; }
        std::vector<AgentSlot>& Agents() noexcept { return m_agents; }

    private:
        Result RunBatchedInference(BehaviorId behaviorId, const std::vector<AgentId>& agentIds);

        std::vector<BehaviorSpec> m_behaviors;
        std::vector<HeuristicCallback> m_heuristics;
        ResetCallback m_resetCallback;
        std::vector<AgentSlot> m_agents;
        std::vector<BehaviorId> m_groupBehaviors;
        CurriculumParams m_params;
        uint64_t m_globalStep = 0;

        // Reusable per-step batch scratch buffers
        std::vector<float> m_batchObs;
        std::vector<float> m_batchMem;
        std::vector<uint8_t> m_batchMask;
        std::vector<float> m_batchCont;
        std::vector<int32_t> m_batchDisc;
    };
}
