#include "NoxML/NoxML_C.h"
#include "NoxML/NoxML.h"

#include <memory>
#include <string>

struct NoxMLEnvImpl
{
    NoxML::EnvironmentManager env;
};

struct NoxMLModelImpl
{
    std::shared_ptr<NoxML::NativeSimdBackend> backend;
};

struct NoxMLBridgeImpl
{
    std::unique_ptr<NoxML::TrainingBridge> bridge;
};

struct NoxMLRecorderImpl
{
    NoxML::DemoRecorder recorder;
};

namespace
{
    thread_local std::string g_lastError;

    int32_t SetErr(const NoxML::Result& r)
    {
        if (r.ok)
        {
            g_lastError.clear();
            return 1;
        }
        g_lastError = r.error;
        return 0;
    }
}

extern "C"
{
    NoxMLEnv noxmlCreateEnv(void)
    {
        return new NoxMLEnvImpl();
    }

    void noxmlDestroyEnv(NoxMLEnv env)
    {
        delete env;
    }

    uint32_t noxmlRegisterBehavior(NoxMLEnv env, const NoxMLBehaviorDesc* desc)
    {
        if (!env || !desc)
            return NoxML::kInvalidBehaviorId;
        NoxML::BehaviorSpec spec;
        spec.name        = desc->name ? desc->name : "Behavior";
        spec.stackFrames = desc->stackFrames > 0 ? desc->stackFrames : 1u;
        if (desc->obsFloatCount > 0)
            spec.observations.AddFloat("obs", desc->obsFloatCount);
        if (desc->continuousActionCount > 0)
            spec.actions.AddContinuous("continuous", desc->continuousActionCount);
        if (desc->discreteBranchSizes && desc->discreteBranchCount > 0)
        {
            for (uint32_t i = 0; i < desc->discreteBranchCount; ++i)
                spec.actions.AddDiscrete("discrete_" + std::to_string(i), desc->discreteBranchSizes[i]);
        }
        return env->env.RegisterBehavior(std::move(spec));
    }

    uint64_t noxmlGetBehaviorSchemaHash(NoxMLEnv env, uint32_t behaviorId)
    {
        if (!env) return 0;
        const auto* b = env->env.GetBehavior(behaviorId);
        return b ? b->ComputeHash() : 0;
    }

    uint32_t noxmlCreateGroup(NoxMLEnv env, uint32_t behaviorId)
    {
        return env ? env->env.CreateGroup(behaviorId) : NoxML::kInvalidGroupId;
    }

    void noxmlAddGroupReward(NoxMLEnv env, uint32_t groupId, float reward)
    {
        if (env) env->env.AddGroupReward(groupId, reward);
    }

    void noxmlEndGroupEpisode(NoxMLEnv env, uint32_t groupId, NoxMLEpisodeEndReason reason)
    {
        if (env) env->env.EndGroupEpisode(groupId, static_cast<NoxML::EpisodeEndReason>(reason));
    }

    uint32_t noxmlRegisterAgent(NoxMLEnv env, const NoxMLAgentDesc* desc)
    {
        if (!env || !desc)
            return NoxML::kInvalidAgentId;
        NoxML::AgentConfig cfg{};
        cfg.behaviorId     = desc->behaviorId;
        cfg.groupId        = desc->groupId;
        cfg.controlMode    = static_cast<NoxML::ControlMode>(desc->mode);
        cfg.decisionPeriod = desc->decisionPeriod > 0 ? desc->decisionPeriod : 1u;
        cfg.maxSteps       = desc->maxSteps;
        return env->env.RegisterAgent(cfg);
    }

    void noxmlUnregisterAgent(NoxMLEnv env, uint32_t agentId)
    {
        if (env) env->env.UnregisterAgent(agentId);
    }

    void noxmlSetAgentControlMode(NoxMLEnv env, uint32_t agentId, NoxMLControlMode mode)
    {
        if (env) env->env.SetControlMode(agentId, static_cast<NoxML::ControlMode>(mode));
    }

    int32_t noxmlSetAgentObservation(NoxMLEnv env, uint32_t agentId, const float* values, uint32_t count)
    {
        if (!env || !values) return 0;
        auto w = env->env.BeginObservation(agentId);
        w.WriteSpan({ values, count });
        env->env.EndObservation(agentId);
        return w.Overflowed() ? 0 : 1;
    }

    void noxmlSetActionMask(NoxMLEnv env, uint32_t agentId, uint32_t branch, uint32_t actionIndex, int32_t enabled)
    {
        if (env) env->env.GetActionMaskWriter(agentId).SetActionEnabled(branch, actionIndex, enabled != 0);
    }

    void noxmlAddReward(NoxMLEnv env, uint32_t agentId, float reward)
    {
        if (env) env->env.AddReward(agentId, reward);
    }

    void noxmlEndEpisode(NoxMLEnv env, uint32_t agentId, NoxMLEpisodeEndReason reason)
    {
        if (env) env->env.EndEpisode(agentId, static_cast<NoxML::EpisodeEndReason>(reason));
    }

    void noxmlResetAgent(NoxMLEnv env, uint32_t agentId, uint64_t seed)
    {
        if (env) env->env.ResetAgent(agentId, seed);
    }

    float noxmlReadContinuousAction(NoxMLEnv env, uint32_t agentId, uint32_t index)
    {
        return env ? env->env.GetActionReader(agentId).ReadContinuous(index) : 0.0f;
    }

    int32_t noxmlReadDiscreteAction(NoxMLEnv env, uint32_t agentId, uint32_t branch)
    {
        return env ? env->env.GetActionReader(agentId).ReadDiscrete(branch) : 0;
    }

    void noxmlWriteContinuousAction(NoxMLEnv env, uint32_t agentId, uint32_t index, float value)
    {
        if (env) env->env.GetActionWriter(agentId).WriteContinuous(index, value);
    }

    void noxmlWriteDiscreteAction(NoxMLEnv env, uint32_t agentId, uint32_t branch, int32_t choice)
    {
        if (env) env->env.GetActionWriter(agentId).WriteDiscrete(branch, choice);
    }

    void noxmlSetCurriculumParam(NoxMLEnv env, const char* name, float value)
    {
        if (env && name) env->env.Params().SetFloat(name, value);
    }

    float noxmlGetCurriculumParam(NoxMLEnv env, const char* name, float defaultValue)
    {
        return (env && name) ? env->env.Params().GetFloat(name, defaultValue) : defaultValue;
    }

    void noxmlLogMetric(NoxMLEnv env, const char* name, float value)
    {
        if (env && name) env->env.Params().LogMetric(name, value);
    }

    int32_t noxmlStep(NoxMLEnv env, NoxMLBridge bridge)
    {
        if (!env) return 0;
        return SetErr(env->env.Step(bridge ? bridge->bridge.get() : nullptr));
    }

    NoxMLModel noxmlLoadModelFile(const char* path, uint64_t expectedSchemaHash)
    {
        if (!path) return nullptr;
        NoxML::ModelSpec spec;
        if (!SetErr(NoxML::NativeSimdBackend::LoadFromFile(path, spec, expectedSchemaHash)))
            return nullptr;
        auto* m = new NoxMLModelImpl();
        m->backend = std::make_shared<NoxML::NativeSimdBackend>(std::move(spec));
        return m;
    }

    void noxmlDestroyModel(NoxMLModel model)
    {
        delete model;
    }

    int32_t noxmlAttachModelToBehavior(NoxMLEnv env, uint32_t behaviorId, NoxMLModel model)
    {
        if (!env || !model) return 0;
        env->env.SetBehaviorBackend(behaviorId, model->backend);
        return 1;
    }

    NoxMLBridge noxmlCreateTcpServerBridge(const char* host, uint16_t port)
    {
#if defined(NOXML_HAS_TRAINING_BRIDGE) && NOXML_HAS_TRAINING_BRIDGE
        auto tcp = std::make_unique<NoxML::TcpTransport>();
        if (!SetErr(tcp->ListenAndAccept(host ? host : "127.0.0.1", port)))
            return nullptr;
        auto* b = new NoxMLBridgeImpl();
        b->bridge = std::make_unique<NoxML::TrainingBridge>(std::move(tcp));
        return b;
#else
        (void)host; (void)port;
        g_lastError = "NoxML built with NOXML_ENABLE_TRAINING_BRIDGE=OFF";
        return nullptr;
#endif
    }

    NoxMLBridge noxmlCreateSharedMemHostBridge(const char* name, uint32_t bufferBytes)
    {
#if defined(NOXML_HAS_TRAINING_BRIDGE) && NOXML_HAS_TRAINING_BRIDGE
        auto shm = std::make_unique<NoxML::SharedMemTransport>();
        if (!SetErr(shm->CreateHost(name ? name : "default", bufferBytes ? bufferBytes : 4u * 1024u * 1024u)))
            return nullptr;
        auto* b = new NoxMLBridgeImpl();
        b->bridge = std::make_unique<NoxML::TrainingBridge>(std::move(shm));
        return b;
#else
        (void)name; (void)bufferBytes;
        g_lastError = "NoxML built with NOXML_ENABLE_TRAINING_BRIDGE=OFF";
        return nullptr;
#endif
    }

    void noxmlDestroyBridge(NoxMLBridge bridge)
    {
        delete bridge;
    }

    NoxMLRecorder noxmlCreateRecorder(NoxMLEnv env, uint32_t behaviorId)
    {
        if (!env) return nullptr;
        const auto* beh = env->env.GetBehavior(behaviorId);
        if (!beh) return nullptr;
        auto* r = new NoxMLRecorderImpl();
        r->recorder.BeginRecording(*beh);
        return r;
    }

    void noxmlDestroyRecorder(NoxMLRecorder recorder)
    {
        delete recorder;
    }

    void noxmlRecorderPushAgentStep(NoxMLRecorder recorder, NoxMLEnv env, uint32_t agentId, float reward, NoxMLEpisodeEndReason endReason)
    {
        if (!recorder || !env) return;
        const auto& agents = env->env.Agents();
        if (agentId >= agents.size() || !agents[agentId].active) return;
        const auto& slot = agents[agentId];
        recorder->recorder.RecordStep(
            slot.obsStack.View().Span(),
            slot.actions.continuous,
            slot.actions.discrete,
            slot.actions.discreteMask,
            reward,
            static_cast<NoxML::EpisodeEndReason>(endReason));
    }

    int32_t noxmlRecorderSaveFile(NoxMLRecorder recorder, const char* path)
    {
        if (!recorder || !path) return 0;
        recorder->recorder.FinishEpisode();
        return SetErr(recorder->recorder.SaveToFile(path));
    }

    const char* noxmlGetLastError(void)
    {
        return g_lastError.c_str();
    }
}
