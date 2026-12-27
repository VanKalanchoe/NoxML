#include "NoxML/OnnxBackend.h"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(NOXML_HAS_ONNX) && NOXML_HAS_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace NoxML
{
    struct OnnxRuntimeBackend::Impl
    {
#if defined(NOXML_HAS_ONNX) && NOXML_HAS_ONNX
        Ort::Env env{ ORT_LOGGING_LEVEL_WARNING, "NoxML" };
        Ort::SessionOptions sessionOpts;
        std::unique_ptr<Ort::Session> session;
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<std::string> inputNames;
        std::vector<std::string> outputNames;
        std::vector<const char*> inputNamePtrs;
        std::vector<const char*> outputNamePtrs;
#else
        int unused = 0;
#endif
    };

    OnnxRuntimeBackend::OnnxRuntimeBackend(ModelSpec spec)
        : m_spec(std::move(spec)), m_impl(std::make_unique<Impl>())
    {
    }

    OnnxRuntimeBackend::~OnnxRuntimeBackend() = default;

    Result OnnxRuntimeBackend::LoadFromFile(const std::filesystem::path& path,
                                            ModelSpec spec,
                                            OnnxProvider provider,
                                            std::shared_ptr<OnnxRuntimeBackend>& outBackend)
    {
        outBackend.reset();
#if defined(NOXML_HAS_ONNX) && NOXML_HAS_ONNX
        try
        {
            auto backend = std::shared_ptr<OnnxRuntimeBackend>(new OnnxRuntimeBackend(std::move(spec)));
            auto& opts   = backend->m_impl->sessionOpts;
            opts.SetIntraOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            if (provider == OnnxProvider::CUDA)
            {
#ifdef ORT_CUDA_PROVIDER_AVAILABLE
                OrtCUDAProviderOptions cudaOpts{};
                opts.AppendExecutionProvider_CUDA(cudaOpts);
#endif
            }
            else if (provider == OnnxProvider::DirectML)
            {
#ifdef ORT_DML_PROVIDER_AVAILABLE
                OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
#endif
            }

#ifdef _WIN32
            const std::wstring wpath = path.wstring();
            backend->m_impl->session = std::make_unique<Ort::Session>(backend->m_impl->env, wpath.c_str(), opts);
#else
            const std::string spath = path.string();
            backend->m_impl->session = std::make_unique<Ort::Session>(backend->m_impl->env, spath.c_str(), opts);
#endif
            Ort::AllocatorWithDefaultOptions alloc;
            const size_t nIn  = backend->m_impl->session->GetInputCount();
            const size_t nOut = backend->m_impl->session->GetOutputCount();
            for (size_t i = 0; i < nIn; ++i)
            {
                auto name = backend->m_impl->session->GetInputNameAllocated(i, alloc);
                backend->m_impl->inputNames.emplace_back(name.get());
            }
            for (size_t i = 0; i < nOut; ++i)
            {
                auto name = backend->m_impl->session->GetOutputNameAllocated(i, alloc);
                backend->m_impl->outputNames.emplace_back(name.get());
            }
            for (const auto& s : backend->m_impl->inputNames)
                backend->m_impl->inputNamePtrs.push_back(s.c_str());
            for (const auto& s : backend->m_impl->outputNames)
                backend->m_impl->outputNamePtrs.push_back(s.c_str());

            outBackend = std::move(backend);
            return Result::Ok();
        }
        catch (const std::exception& e)
        {
            return Result::Fail(std::string("OnnxRuntimeBackend::LoadFromFile: ") + e.what());
        }
#else
        (void)path; (void)spec; (void)provider;
        return Result::Fail("OnnxRuntimeBackend: rebuild with -DNOXML_ENABLE_ONNX=ON to enable ONNX Runtime");
#endif
    }

    Result OnnxRuntimeBackend::EvaluateBatch(const EvalBatchRequest& request)
    {
#if defined(NOXML_HAS_ONNX) && NOXML_HAS_ONNX
        if (!m_impl || !m_impl->session)
            return Result::Fail("OnnxRuntimeBackend: session not loaded");
        if (request.batchSize == 0)
            return Result::Ok();
        try
        {
            const int64_t obsShape[2] = { static_cast<int64_t>(request.batchSize), static_cast<int64_t>(m_spec.inputDim) };
            std::vector<Ort::Value> inputs;
            inputs.push_back(Ort::Value::CreateTensor<float>(
                m_impl->memInfo,
                const_cast<float*>(request.observations),
                static_cast<size_t>(request.batchSize) * m_spec.inputDim,
                obsShape, 2));

            const uint32_t memDim = m_spec.MemoryFloatsPerAgent();
            if (memDim > 0 && request.memoryState && m_impl->inputNamePtrs.size() > 1)
            {
                const int64_t memShape[2] = { static_cast<int64_t>(request.batchSize), static_cast<int64_t>(memDim) };
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    m_impl->memInfo,
                    request.memoryState,
                    static_cast<size_t>(request.batchSize) * memDim,
                    memShape, 2));
            }

            auto outputs = m_impl->session->Run(
                Ort::RunOptions{ nullptr },
                m_impl->inputNamePtrs.data(), inputs.data(), inputs.size(),
                m_impl->outputNamePtrs.data(), m_impl->outputNamePtrs.size());

            const float* outData = outputs[0].GetTensorData<float>();
            const uint32_t outDim  = m_spec.TotalOutputDim();
            const uint32_t contDim = m_spec.continuousOutputDim;
            const uint32_t discCnt = static_cast<uint32_t>(m_spec.discreteBranchSizes.size());
            uint32_t totalLogits   = 0;
            for (uint32_t s : m_spec.discreteBranchSizes) totalLogits += s;

            for (uint32_t b = 0; b < request.batchSize; ++b)
            {
                const float* row = outData + static_cast<size_t>(b) * outDim;
                if (request.outRawOutputs)
                    std::memcpy(request.outRawOutputs + static_cast<size_t>(b) * outDim, row, static_cast<size_t>(outDim) * sizeof(float));
                if (request.outContinuous && contDim > 0)
                    std::memcpy(request.outContinuous + static_cast<size_t>(b) * contDim, row, static_cast<size_t>(contDim) * sizeof(float));
                if (request.outDiscrete && discCnt > 0)
                {
                    const float* logits = row + contDim;
                    const uint8_t* mask = request.actionMask ? (request.actionMask + static_cast<size_t>(b) * totalLogits) : nullptr;
                    int32_t* dst        = request.outDiscrete + static_cast<size_t>(b) * discCnt;
                    uint32_t off        = 0;
                    for (uint32_t br = 0; br < discCnt; ++br)
                    {
                        const uint32_t sz = m_spec.discreteBranchSizes[br];
                        int32_t bestIdx = 0;
                        float bestVal   = -std::numeric_limits<float>::infinity();
                        for (uint32_t k = 0; k < sz; ++k)
                        {
                            if (mask && mask[off + k] == 0u) continue;
                            if (logits[off + k] > bestVal) { bestVal = logits[off + k]; bestIdx = static_cast<int32_t>(k); }
                        }
                        dst[br] = bestIdx;
                        off += sz;
                    }
                }
            }
            if (memDim > 0 && request.memoryState && outputs.size() > 1)
            {
                const float* nextMem = outputs[1].GetTensorData<float>();
                std::memcpy(request.memoryState, nextMem, static_cast<size_t>(request.batchSize) * memDim * sizeof(float));
            }
            return Result::Ok();
        }
        catch (const std::exception& e)
        {
            return Result::Fail(std::string("OnnxRuntimeBackend::EvaluateBatch: ") + e.what());
        }
#else
        (void)request;
        return Result::Fail("OnnxRuntimeBackend: rebuild with -DNOXML_ENABLE_ONNX=ON");
#endif
    }
}
