#include "NoxML/Environment.h"
#include "NoxML/TrainingBridge.h"

#include <algorithm>
#include <cstring>

namespace NoxML
{
    void CurriculumParams::SetFloat(const std::string& name, float value)
    {
        m_params[name] = value;
    }

    float CurriculumParams::GetFloat(const std::string& name, float defaultValue) const
    {
        auto it = m_params.find(name);
        return it != m_params.end() ? it->second : defaultValue;
    }

    bool CurriculumParams::Has(const std::string& name) const
    {
        return m_params.find(name) != m_params.end();
    }

    void CurriculumParams::LogMetric(const std::string& name, float value)
    {
        m_pendingMetrics[name] = value;
    }

    std::unordered_map<std::string, float> CurriculumParams::ConsumeMetrics()
    {
        std::unordered_map<std::string, float> out;
        out.swap(m_pendingMetrics);
        return out;
    }

    BehaviorId EnvironmentManager::RegisterBehavior(BehaviorSpec spec)
    {
        if (spec.stackFrames == 0)
            spec.stackFrames = 1;
        const BehaviorId id = static_cast<BehaviorId>(m_behaviors.size());
        m_behaviors.push_back(std::move(spec));
        m_heuristics.emplace_back();
        return id;
    }

    const BehaviorSpec* EnvironmentManager::GetBehavior(BehaviorId id) const noexcept
    {
        return id < m_behaviors.size() ? &m_behaviors[id] : nullptr;
    }

    void EnvironmentManager::SetBehaviorBackend(BehaviorId id, std::shared_ptr<IInferenceBackend> backend)
    {
        if (id < m_behaviors.size())
            m_behaviors[id].inferenceBackend = std::move(backend);
    }

    GroupId EnvironmentManager::CreateGroup(BehaviorId behaviorId)
    {
        const GroupId id = static_cast<GroupId>(m_groupBehaviors.size());
        m_groupBehaviors.push_back(behaviorId);
        return id;
    }

    void EnvironmentManager::AddGroupReward(GroupId groupId, float reward) noexcept
    {
        if (groupId == kInvalidGroupId)
            return;
        for (AgentSlot& slot : m_agents)
        {
            if (slot.active && slot.config.groupId == groupId)
                slot.groupReward += reward;
        }
    }

    void EnvironmentManager::EndGroupEpisode(GroupId groupId, EpisodeEndReason reason) noexcept
    {
        if (groupId == kInvalidGroupId)
            return;
        for (AgentSlot& slot : m_agents)
        {
            if (slot.active && slot.config.groupId == groupId)
                slot.endReason = reason;
        }
    }

    AgentId EnvironmentManager::RegisterAgent(const AgentConfig& config)
    {
        if (config.behaviorId >= m_behaviors.size())
            return kInvalidAgentId;

        const BehaviorSpec& beh = m_behaviors[config.behaviorId];
        AgentId id = kInvalidAgentId;
        for (size_t i = 0; i < m_agents.size(); ++i)
        {
            if (!m_agents[i].active)
            {
                id = static_cast<AgentId>(i);
                break;
            }
        }
        if (id == kInvalidAgentId)
        {
            id = static_cast<AgentId>(m_agents.size());
            m_agents.emplace_back();
        }

        AgentSlot& slot = m_agents[id];
        slot.active      = true;
        slot.config      = config;
        if (slot.config.decisionPeriod == 0)
            slot.config.decisionPeriod = 1;
        slot.tickOffset  = id % slot.config.decisionPeriod; // Staggered decision phase
        slot.stepCount   = 0;
        slot.reward      = 0.0f;
        slot.groupReward = 0.0f;
        slot.endReason   = EpisodeEndReason::None;

        const uint32_t frameObs = beh.observations.TotalFloatCount();
        slot.rawObs.assign(frameObs, 0.0f);
        slot.obsStack.Configure(frameObs, beh.stackFrames);
        slot.actions.Configure(beh.actions);
        slot.memory.Configure(beh.memoryType, beh.memoryLayers, beh.memoryHiddenSize);
        return id;
    }

    void EnvironmentManager::UnregisterAgent(AgentId agentId)
    {
        if (agentId < m_agents.size())
            m_agents[agentId].active = false;
    }

    void EnvironmentManager::SetControlMode(AgentId agentId, ControlMode mode) noexcept
    {
        if (agentId < m_agents.size() && m_agents[agentId].active)
            m_agents[agentId].config.controlMode = mode;
    }

    void EnvironmentManager::SetHeuristicCallback(BehaviorId behaviorId, HeuristicCallback cb)
    {
        if (behaviorId < m_heuristics.size())
            m_heuristics[behaviorId] = std::move(cb);
    }

    void EnvironmentManager::SetResetCallback(ResetCallback cb)
    {
        m_resetCallback = std::move(cb);
    }

    ObservationWriter EnvironmentManager::BeginObservation(AgentId agentId) noexcept
    {
        if (agentId >= m_agents.size() || !m_agents[agentId].active)
            return { nullptr, 0 };
        AgentSlot& slot = m_agents[agentId];
        return { slot.rawObs.data(), static_cast<uint32_t>(slot.rawObs.size()) };
    }

    void EnvironmentManager::EndObservation(AgentId agentId) noexcept
    {
        if (agentId >= m_agents.size() || !m_agents[agentId].active)
            return;
        AgentSlot& slot = m_agents[agentId];
        slot.obsStack.Push(slot.rawObs);
    }

    ActionMaskWriter EnvironmentManager::GetActionMaskWriter(AgentId agentId) noexcept
    {
        return ActionMaskWriter(m_agents[agentId].actions);
    }

    ActionReader EnvironmentManager::GetActionReader(AgentId agentId) const noexcept
    {
        return ActionReader(m_agents[agentId].actions);
    }

    ActionWriter EnvironmentManager::GetActionWriter(AgentId agentId) noexcept
    {
        return ActionWriter(m_agents[agentId].actions);
    }

    void EnvironmentManager::AddReward(AgentId agentId, float reward) noexcept
    {
        if (agentId < m_agents.size() && m_agents[agentId].active)
            m_agents[agentId].reward += reward;
    }

    void EnvironmentManager::SetReward(AgentId agentId, float reward) noexcept
    {
        if (agentId < m_agents.size() && m_agents[agentId].active)
            m_agents[agentId].reward = reward;
    }

    void EnvironmentManager::EndEpisode(AgentId agentId, EpisodeEndReason reason) noexcept
    {
        if (agentId < m_agents.size() && m_agents[agentId].active)
            m_agents[agentId].endReason = reason;
    }

    void EnvironmentManager::ResetAgent(AgentId agentId, uint64_t seed) noexcept
    {
        if (agentId >= m_agents.size() || !m_agents[agentId].active)
            return;
        AgentSlot& slot  = m_agents[agentId];
        slot.stepCount   = 0;
        slot.reward      = 0.0f;
        slot.groupReward = 0.0f;
        slot.endReason   = EpisodeEndReason::None;
        std::fill(slot.rawObs.begin(), slot.rawObs.end(), 0.0f);
        slot.obsStack.Reset();
        slot.actions.ClearActions();
        slot.actions.ResetMasksAllowAll();
        slot.memory.Reset();
        if (m_resetCallback)
            m_resetCallback(agentId, seed);
    }

    bool EnvironmentManager::NeedsDecisionThisStep(AgentId agentId) const noexcept
    {
        if (agentId >= m_agents.size() || !m_agents[agentId].active)
            return false;
        const AgentSlot& slot = m_agents[agentId];
        if (slot.endReason != EpisodeEndReason::None)
            return true;
        return ((m_globalStep + slot.tickOffset) % slot.config.decisionPeriod) == 0;
    }

    uint32_t EnvironmentManager::AgentStepCount(AgentId agentId) const noexcept
    {
        return (agentId < m_agents.size() && m_agents[agentId].active) ? m_agents[agentId].stepCount : 0u;
    }

    EpisodeEndReason EnvironmentManager::LastEndReason(AgentId agentId) const noexcept
    {
        return (agentId < m_agents.size() && m_agents[agentId].active) ? m_agents[agentId].endReason : EpisodeEndReason::None;
    }

    uint32_t EnvironmentManager::ActiveAgentCount() const noexcept
    {
        uint32_t count = 0;
        for (const AgentSlot& s : m_agents)
            if (s.active)
                ++count;
        return count;
    }

    Result EnvironmentManager::Step(TrainingBridge* bridge)
    {
        // Auto-truncate agents that reached maxSteps
        for (AgentSlot& slot : m_agents)
        {
            if (!slot.active)
                continue;
            if (slot.endReason == EpisodeEndReason::None &&
                slot.config.maxSteps > 0 &&
                slot.stepCount >= slot.config.maxSteps)
            {
                slot.endReason = EpisodeEndReason::Truncated;
            }
        }

        // Partition agents needing a decision this step by mode & behavior
        std::vector<std::vector<AgentId>> inferByBehavior(m_behaviors.size());
        std::vector<AgentId> trainingAgents;

        for (AgentId id = 0; id < static_cast<AgentId>(m_agents.size()); ++id)
        {
            AgentSlot& slot = m_agents[id];
            if (!slot.active || !NeedsDecisionThisStep(id))
                continue;

            switch (slot.config.controlMode)
            {
            case ControlMode::Inference:
                inferByBehavior[slot.config.behaviorId].push_back(id);
                break;
            case ControlMode::Training:
                trainingAgents.push_back(id);
                break;
            case ControlMode::Heuristic:
            case ControlMode::Record:
            {
                const HeuristicCallback& cb = m_heuristics[slot.config.behaviorId];
                if (cb)
                {
                    ActionWriter writer(slot.actions);
                    cb(id, slot.obsStack.View(), writer);
                }
                break;
            }
            }
        }

        // 1. Batched local inference per behavior
        for (BehaviorId bid = 0; bid < static_cast<BehaviorId>(m_behaviors.size()); ++bid)
        {
            if (!inferByBehavior[bid].empty())
            {
                if (Result res = RunBatchedInference(bid, inferByBehavior[bid]); !res)
                    return res;
            }
        }

        // 2. Batched IPC exchange for Training agents
        if (!trainingAgents.empty())
        {
            if (!bridge || !bridge->IsConnected())
                return Result::Fail("EnvironmentManager::Step: agents in Training mode require a connected TrainingBridge");
            if (Result res = bridge->ExchangeStep(*this, trainingAgents); !res)
                return res;
        }

        // 3. Advance step counts and reset completed agents (for local Inference/Heuristic; Training bridge handles resets if requested)
        for (AgentId id = 0; id < static_cast<AgentId>(m_agents.size()); ++id)
        {
            AgentSlot& slot = m_agents[id];
            if (!slot.active)
                continue;
            if (slot.endReason != EpisodeEndReason::None)
            {
                if (slot.config.controlMode != ControlMode::Training)
                    ResetAgent(id, m_globalStep + id);
                else
                {
                    // Reset reward/endReason after training bridge has already sent them to Python
                    slot.reward      = 0.0f;
                    slot.groupReward = 0.0f;
                    slot.endReason   = EpisodeEndReason::None;
                }
            }
            else
            {
                ++slot.stepCount;
                slot.reward      = 0.0f;
                slot.groupReward = 0.0f;
            }
            slot.actions.ResetMasksAllowAll();
        }

        ++m_globalStep;
        return Result::Ok();
    }

    Result EnvironmentManager::RunBatchedInference(BehaviorId behaviorId, const std::vector<AgentId>& agentIds)
    {
        const BehaviorSpec& beh = m_behaviors[behaviorId];
        if (!beh.inferenceBackend)
            return Result::Fail("EnvironmentManager: no inferenceBackend attached to behavior '" + beh.name + "'");

        const uint32_t batch   = static_cast<uint32_t>(agentIds.size());
        const uint32_t obsDim  = beh.ObservationFloatCount();
        const uint32_t memDim  = beh.inferenceBackend->Spec().MemoryFloatsPerAgent();
        const uint32_t contDim = beh.actions.ContinuousCount();
        const uint32_t discCnt = beh.actions.DiscreteBranchCount();
        const uint32_t maskDim = beh.actions.TotalActionMaskSize();

        m_batchObs.resize(static_cast<size_t>(batch) * obsDim);
        m_batchMem.resize(static_cast<size_t>(batch) * memDim);
        m_batchMask.resize(static_cast<size_t>(batch) * maskDim);
        m_batchCont.resize(static_cast<size_t>(batch) * contDim);
        m_batchDisc.resize(static_cast<size_t>(batch) * discCnt);

        for (uint32_t i = 0; i < batch; ++i)
        {
            const AgentSlot& slot = m_agents[agentIds[i]];
            std::memcpy(m_batchObs.data() + static_cast<size_t>(i) * obsDim,
                        slot.obsStack.View().data,
                        static_cast<size_t>(obsDim) * sizeof(float));
            if (memDim > 0)
            {
                std::memcpy(m_batchMem.data() + static_cast<size_t>(i) * memDim,
                            slot.memory.data.data(),
                            static_cast<size_t>(memDim) * sizeof(float));
            }
            if (maskDim > 0)
            {
                std::memcpy(m_batchMask.data() + static_cast<size_t>(i) * maskDim,
                            slot.actions.discreteMask.data(),
                            maskDim);
            }
        }

        EvalBatchRequest req{};
        req.batchSize     = batch;
        req.observations  = m_batchObs.data();
        req.memoryState   = memDim > 0 ? m_batchMem.data() : nullptr;
        req.actionMask    = maskDim > 0 ? m_batchMask.data() : nullptr;
        req.outContinuous = contDim > 0 ? m_batchCont.data() : nullptr;
        req.outDiscrete   = discCnt > 0 ? m_batchDisc.data() : nullptr;

        if (Result res = beh.inferenceBackend->EvaluateBatch(req); !res)
            return res;

        for (uint32_t i = 0; i < batch; ++i)
        {
            AgentSlot& slot = m_agents[agentIds[i]];
            if (memDim > 0)
            {
                std::memcpy(slot.memory.data.data(),
                            m_batchMem.data() + static_cast<size_t>(i) * memDim,
                            static_cast<size_t>(memDim) * sizeof(float));
            }
            if (contDim > 0)
            {
                std::memcpy(slot.actions.continuous.data(),
                            m_batchCont.data() + static_cast<size_t>(i) * contDim,
                            static_cast<size_t>(contDim) * sizeof(float));
            }
            if (discCnt > 0)
            {
                std::memcpy(slot.actions.discrete.data(),
                            m_batchDisc.data() + static_cast<size_t>(i) * discCnt,
                            static_cast<size_t>(discCnt) * sizeof(int32_t));
            }
        }

        return Result::Ok();
    }
}
