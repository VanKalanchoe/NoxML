#pragma once

#include "Types.h"
#include "Agent.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace NoxML
{
    // -------------------------------------------------------------------------
    // Native .nml Binary Network Format (Zero-Dependency SIMD Inference)
    // -------------------------------------------------------------------------
    constexpr uint32_t kNmlMagic   = 0x4C4D584Eu; // "NXML"
    constexpr uint32_t kNmlVersion = 1u;

    enum class ActivationType : uint8_t
    {
        None    = 0,
        ReLU    = 1,
        Tanh    = 2,
        SiLU    = 3,
        GELU    = 4,
        Sigmoid = 5,
    };

    enum class LayerKind : uint8_t
    {
        Linear             = 0, // y = x * W^T + b  (W: [outDim, inDim], b: [outDim])
        LayerNorm          = 1, // y = ((x - mean) / sqrt(var + eps)) * gamma + beta
        Activation         = 2, // elementwise activation
        GRU                = 3, // PyTorch-compatible GRU cell (gates: r, z, n)
        LSTM               = 4, // PyTorch-compatible LSTM cell (gates: i, f, g, o)
        MultiHeadAttention = 5, // Self-attention + masked mean pooling over VariableSet [S, D] -> [D]
        Conv2D             = 6, // NCHW 2D convolution for Grid2D / VisualSensor CNNs
    };

    struct LayerDesc
    {
        LayerKind kind            = LayerKind::Linear;
        ActivationType activation = ActivationType::None;
        uint32_t inDim            = 0;     // Linear/GRU/LSTM inDim, or Conv2D inChannels
        uint32_t outDim           = 0;     // Linear/GRU/LSTM outDim, or Conv2D outChannels
        uint32_t numHeads         = 1;     // MultiHeadAttention numHeads, or Conv2D kernelSize
        uint32_t maxSeqLen        = 0;     // MultiHeadAttention maxSeqLen, or Conv2D stride (low16) | pad (high16)
        uint32_t inHeight         = 0;     // Conv2D input height
        uint32_t inWidth          = 0;     // Conv2D input width
        float epsilon             = 1e-5f; // LayerNorm
        std::vector<float> weights;        // Packed weights (layout documented per LayerKind)
        std::vector<float> bias;           // Optional bias / beta
    };

    struct RunningObsNorm
    {
        bool enabled = false;
        float clip   = 5.0f;
        std::vector<float> mean;   // [inputDim]
        std::vector<float> invStd; // [inputDim] = 1 / sqrt(var + eps)
    };

    struct ModelSpec
    {
        SchemaHash schemaHash          = 0;
        uint32_t inputDim              = 0;
        uint32_t continuousOutputDim   = 0;
        std::vector<uint32_t> discreteBranchSizes; // total logits = sum(discreteBranchSizes)
        MemoryType memoryType          = MemoryType::None;
        uint32_t memoryLayers          = 0;
        uint32_t memoryHiddenSize      = 0;
        RunningObsNorm obsNorm;
        std::vector<LayerDesc> layers;

        uint32_t TotalOutputDim() const noexcept;
        uint32_t MemoryFloatsPerAgent() const noexcept;
    };

    // Batched evaluation inputs/outputs (contiguous [batchSize, dim] layout).
    struct EvalBatchRequest
    {
        uint32_t batchSize        = 0;
        const float* observations = nullptr; // [batchSize * inputDim]
        float* memoryState        = nullptr; // [batchSize * memoryFloatsPerAgent] (read + updated in place, optional)
        const uint8_t* actionMask = nullptr; // [batchSize * totalDiscreteLogits] (optional; 1=valid, 0=masked)
        float* outContinuous      = nullptr; // [batchSize * continuousOutputDim]
        int32_t* outDiscrete      = nullptr; // [batchSize * discreteBranchCount] (argmax after masking)
        float* outRawOutputs      = nullptr; // [batchSize * totalOutputDim] (optional raw network output)
    };

    class IInferenceBackend
    {
    public:
        virtual ~IInferenceBackend() = default;
        virtual std::string_view BackendName() const noexcept = 0;
        virtual const ModelSpec& Spec() const noexcept = 0;
        virtual Result EvaluateBatch(const EvalBatchRequest& request) = 0;
    };

    // Zero-dependency C++20 SIMD (AVX2/FMA + scalar fallback) evaluator for .nml models.
    class NativeSimdBackend final : public IInferenceBackend
    {
    public:
        explicit NativeSimdBackend(ModelSpec spec);

        std::string_view BackendName() const noexcept override { return "NativeSIMD"; }
        const ModelSpec& Spec() const noexcept override { return m_spec; }
        Result EvaluateBatch(const EvalBatchRequest& request) override;

        static Result SaveToBytes(const ModelSpec& spec, std::vector<uint8_t>& outBytes);
        static Result LoadFromBytes(std::span<const uint8_t> bytes, ModelSpec& outSpec, SchemaHash expectedHash = 0);
        static Result SaveToFile(const ModelSpec& spec, const std::filesystem::path& path);
        static Result LoadFromFile(const std::filesystem::path& path, ModelSpec& outSpec, SchemaHash expectedHash = 0);

    private:
        ModelSpec m_spec;
        // Reusable scratch buffers to keep EvaluateBatch allocation-free after warm-up.
        std::vector<float> m_bufA;
        std::vector<float> m_bufB;
        std::vector<float> m_gateScratch;
    };
}
