#pragma once

#include "Inference.h"

#include <filesystem>
#include <memory>

namespace NoxML
{
    enum class OnnxProvider : uint8_t
    {
        CPU      = 0,
        DirectML = 1,
        CUDA     = 2,
        CoreML   = 3,
    };

    // Optional ONNX Runtime backend (enabled with -DNOXML_ENABLE_ONNX=ON).
    // When built with NOXML_ENABLE_ONNX=OFF, LoadFromFile returns a clean error explaining how to enable it.
    class OnnxRuntimeBackend final : public IInferenceBackend
    {
    public:
        ~OnnxRuntimeBackend() override;

        static Result LoadFromFile(const std::filesystem::path& path,
                                   ModelSpec spec,
                                   OnnxProvider provider,
                                   std::shared_ptr<OnnxRuntimeBackend>& outBackend);

        std::string_view BackendName() const noexcept override { return "ONNXRuntime"; }
        const ModelSpec& Spec() const noexcept override { return m_spec; }
        Result EvaluateBatch(const EvalBatchRequest& request) override;

    private:
        explicit OnnxRuntimeBackend(ModelSpec spec);
        ModelSpec m_spec;
        struct Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
