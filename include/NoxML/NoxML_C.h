#pragma once

// Stable C ABI for NoxML (used by NoxScriptCore C# / Coral and external FFI bindings).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NoxMLEnvImpl*      NoxMLEnv;
typedef struct NoxMLModelImpl*    NoxMLModel;
typedef struct NoxMLBridgeImpl*   NoxMLBridge;
typedef struct NoxMLRecorderImpl* NoxMLRecorder;

typedef enum NoxMLControlMode
{
    NOXML_MODE_INFERENCE = 0,
    NOXML_MODE_TRAINING  = 1,
    NOXML_MODE_HEURISTIC = 2,
    NOXML_MODE_RECORD    = 3
} NoxMLControlMode;

typedef enum NoxMLEpisodeEndReason
{
    NOXML_END_NONE       = 0,
    NOXML_END_TERMINATED = 1,
    NOXML_END_TRUNCATED  = 2
} NoxMLEpisodeEndReason;

typedef struct NoxMLBehaviorDesc
{
    const char* name;
    uint32_t obsFloatCount;
    uint32_t continuousActionCount;
    const uint32_t* discreteBranchSizes;
    uint32_t discreteBranchCount;
    uint32_t stackFrames;
    uint64_t customSchemaHash; // 0 = auto-compute from flat dims
} NoxMLBehaviorDesc;

typedef struct NoxMLAgentDesc
{
    uint32_t behaviorId;
    uint32_t groupId;        // ~0u for no group
    NoxMLControlMode mode;
    uint32_t decisionPeriod; // >= 1
    uint32_t maxSteps;       // 0 = unlimited
} NoxMLAgentDesc;

// Environment lifecycle
NoxMLEnv noxmlCreateEnv(void);
void     noxmlDestroyEnv(NoxMLEnv env);

uint32_t noxmlRegisterBehavior(NoxMLEnv env, const NoxMLBehaviorDesc* desc);
uint64_t noxmlGetBehaviorSchemaHash(NoxMLEnv env, uint32_t behaviorId);
uint32_t noxmlCreateGroup(NoxMLEnv env, uint32_t behaviorId);
void     noxmlAddGroupReward(NoxMLEnv env, uint32_t groupId, float reward);
void     noxmlEndGroupEpisode(NoxMLEnv env, uint32_t groupId, NoxMLEpisodeEndReason reason);

uint32_t noxmlRegisterAgent(NoxMLEnv env, const NoxMLAgentDesc* desc);
void     noxmlUnregisterAgent(NoxMLEnv env, uint32_t agentId);
void     noxmlSetAgentControlMode(NoxMLEnv env, uint32_t agentId, NoxMLControlMode mode);

// Observations, Masks, Rewards, Actions
int32_t  noxmlSetAgentObservation(NoxMLEnv env, uint32_t agentId, const float* values, uint32_t count);
void     noxmlSetActionMask(NoxMLEnv env, uint32_t agentId, uint32_t branch, uint32_t actionIndex, int32_t enabled);
void     noxmlAddReward(NoxMLEnv env, uint32_t agentId, float reward);
void     noxmlEndEpisode(NoxMLEnv env, uint32_t agentId, NoxMLEpisodeEndReason reason);
void     noxmlResetAgent(NoxMLEnv env, uint32_t agentId, uint64_t seed);

float    noxmlReadContinuousAction(NoxMLEnv env, uint32_t agentId, uint32_t index);
int32_t  noxmlReadDiscreteAction(NoxMLEnv env, uint32_t agentId, uint32_t branch);
void     noxmlWriteContinuousAction(NoxMLEnv env, uint32_t agentId, uint32_t index, float value);
void     noxmlWriteDiscreteAction(NoxMLEnv env, uint32_t agentId, uint32_t branch, int32_t choice);

// Curriculum & Metrics
void     noxmlSetCurriculumParam(NoxMLEnv env, const char* name, float value);
float    noxmlGetCurriculumParam(NoxMLEnv env, const char* name, float defaultValue);
void     noxmlLogMetric(NoxMLEnv env, const char* name, float value);

// Step (pass bridge = NULL for pure local inference / heuristic)
int32_t  noxmlStep(NoxMLEnv env, NoxMLBridge bridge);

// Native .nml Model Loading & Attachment
NoxMLModel noxmlLoadModelFile(const char* path, uint64_t expectedSchemaHash);
void       noxmlDestroyModel(NoxMLModel model);
int32_t    noxmlAttachModelToBehavior(NoxMLEnv env, uint32_t behaviorId, NoxMLModel model);

// IPC Training Bridge
NoxMLBridge noxmlCreateTcpServerBridge(const char* host, uint16_t port);
NoxMLBridge noxmlCreateSharedMemHostBridge(const char* name, uint32_t bufferBytes);
void        noxmlDestroyBridge(NoxMLBridge bridge);

// Demonstration Recorder (.nrec)
NoxMLRecorder noxmlCreateRecorder(NoxMLEnv env, uint32_t behaviorId);
void          noxmlDestroyRecorder(NoxMLRecorder recorder);
void          noxmlRecorderPushAgentStep(NoxMLRecorder recorder, NoxMLEnv env, uint32_t agentId, float reward, NoxMLEpisodeEndReason endReason);
int32_t       noxmlRecorderSaveFile(NoxMLRecorder recorder, const char* path);

// Last error string (thread-local)
const char*   noxmlGetLastError(void);

#ifdef __cplusplus
}
#endif
