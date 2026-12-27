#include "NoxML/Inference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#if defined(NOXML_USE_AVX2) && (defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__)))
#include <immintrin.h>
#define NOXML_AVX2_ACTIVE 1
#else
#define NOXML_AVX2_ACTIVE 0
#endif

namespace NoxML
{
    namespace
    {
        inline float Sigmoid(float x) noexcept
        {
            return 1.0f / (1.0f + std::exp(-x));
        }

        inline float ApplyActivationScalar(ActivationType act, float x) noexcept
        {
            switch (act)
            {
            case ActivationType::None:    return x;
            case ActivationType::ReLU:    return x > 0.0f ? x : 0.0f;
            case ActivationType::Tanh:    return std::tanh(x);
            case ActivationType::SiLU:    return x * Sigmoid(x);
            case ActivationType::GELU:
            {
                // Exact GELU via erf: 0.5 * x * (1 + erf(x / sqrt(2)))
                constexpr float kInvSqrt2 = 0.70710678118654752440f;
                return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
            }
            case ActivationType::Sigmoid: return Sigmoid(x);
            }
            return x;
        }

        inline float DotProduct(const float* a, const float* b, uint32_t n) noexcept
        {
#if NOXML_AVX2_ACTIVE
            __m256 acc = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 8 <= n; i += 8)
            {
                const __m256 va = _mm256_loadu_ps(a + i);
                const __m256 vb = _mm256_loadu_ps(b + i);
                acc = _mm256_fmadd_ps(va, vb, acc);
            }
            // Horizontal sum of 8 floats
            const __m128 lo = _mm256_castps256_ps128(acc);
            const __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 sum128   = _mm_add_ps(lo, hi);
            sum128          = _mm_hadd_ps(sum128, sum128);
            sum128          = _mm_hadd_ps(sum128, sum128);
            float sum       = _mm_cvtss_f32(sum128);
            for (; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
#else
            float sum = 0.0f;
            for (uint32_t i = 0; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
#endif
        }

        // y[outDim] = W[outDim, inDim] * x[inDim] + b[outDim]
        void EvalLinear(const float* x, const float* W, const float* b, float* y, uint32_t inDim, uint32_t outDim) noexcept
        {
            for (uint32_t o = 0; o < outDim; ++o)
            {
                const float dot = DotProduct(W + static_cast<size_t>(o) * inDim, x, inDim);
                y[o] = b ? (dot + b[o]) : dot;
            }
        }

        void EvalLayerNorm(const float* x, const float* gamma, const float* beta, float* y, uint32_t dim, float eps) noexcept
        {
            float mean = 0.0f;
            for (uint32_t i = 0; i < dim; ++i)
                mean += x[i];
            mean /= static_cast<float>(dim);

            float var = 0.0f;
            for (uint32_t i = 0; i < dim; ++i)
            {
                const float d = x[i] - mean;
                var += d * d;
            }
            var /= static_cast<float>(dim);
            const float invStd = 1.0f / std::sqrt(var + eps);

            for (uint32_t i = 0; i < dim; ++i)
            {
                const float norm = (x[i] - mean) * invStd;
                const float g    = gamma ? gamma[i] : 1.0f;
                const float b    = beta ? beta[i] : 0.0f;
                y[i] = norm * g + b;
            }
        }

        // PyTorch-compatible GRU cell:
        //   weights layout: [W_ih (3*H, inDim), W_hh (3*H, H)]
        //   bias layout:    [b_ih (3*H), b_hh (3*H)]
        //   gate order:     r (reset), z (update), n (new)
        void EvalGruCell(const float* x, float* hState, const LayerDesc& layer, float* outY, std::vector<float>& scratch) noexcept
        {
            const uint32_t inDim = layer.inDim;
            const uint32_t H     = layer.outDim;
            scratch.resize(static_cast<size_t>(H) * 6u);
            float* gi = scratch.data();
            float* gh = scratch.data() + static_cast<size_t>(H) * 3u;

            const float* wIh = layer.weights.data();
            const float* wHh = wIh + static_cast<size_t>(3u * H) * inDim;
            const float* bIh = layer.bias.size() >= 6u * H ? layer.bias.data() : nullptr;
            const float* bHh = bIh ? (bIh + 3u * H) : nullptr;

            EvalLinear(x, wIh, bIh, gi, inDim, 3u * H);
            EvalLinear(hState, wHh, bHh, gh, H, 3u * H);

            for (uint32_t i = 0; i < H; ++i)
            {
                const float r = Sigmoid(gi[i] + gh[i]);
                const float z = Sigmoid(gi[H + i] + gh[H + i]);
                const float n = std::tanh(gi[2u * H + i] + r * gh[2u * H + i]);
                const float hNew = (1.0f - z) * n + z * hState[i];
                hState[i] = hNew;
                outY[i]   = hNew;
            }
        }

        // PyTorch-compatible LSTM cell:
        //   weights layout: [W_ih (4*H, inDim), W_hh (4*H, H)]
        //   bias layout:    [b_ih (4*H), b_hh (4*H)]
        //   gate order:     i (input), f (forget), g (cell), o (output)
        void EvalLstmCell(const float* x, float* hState, float* cState, const LayerDesc& layer, float* outY, std::vector<float>& scratch) noexcept
        {
            const uint32_t inDim = layer.inDim;
            const uint32_t H     = layer.outDim;
            scratch.resize(static_cast<size_t>(H) * 8u);
            float* gi = scratch.data();
            float* gh = scratch.data() + static_cast<size_t>(H) * 4u;

            const float* wIh = layer.weights.data();
            const float* wHh = wIh + static_cast<size_t>(4u * H) * inDim;
            const float* bIh = layer.bias.size() >= 8u * H ? layer.bias.data() : nullptr;
            const float* bHh = bIh ? (bIh + 4u * H) : nullptr;

            EvalLinear(x, wIh, bIh, gi, inDim, 4u * H);
            EvalLinear(hState, wHh, bHh, gh, H, 4u * H);

            for (uint32_t i = 0; i < H; ++i)
            {
                const float ig   = Sigmoid(gi[i] + gh[i]);
                const float fg   = Sigmoid(gi[H + i] + gh[H + i]);
                const float gg   = std::tanh(gi[2u * H + i] + gh[2u * H + i]);
                const float og   = Sigmoid(gi[3u * H + i] + gh[3u * H + i]);
                const float cNew = fg * cState[i] + ig * gg;
                const float hNew = og * std::tanh(cNew);
                cState[i] = cNew;
                hState[i] = hNew;
                outY[i]   = hNew;
            }
        }

        // Self-attention + masked mean pooling over VariableSet input:
        //   input layout: [S * D element floats, S validity mask floats (1.0 or 0.0)]
        //   weights layout: [W_q (D, D), W_k (D, D), W_v (D, D), W_o (D, D)]
        //   bias layout:    optional [b_q (D), b_k (D), b_v (D), b_o (D)]
        //   output layout:  [D] pooled representation
        void EvalMultiHeadAttentionPool(const float* x, const LayerDesc& layer, float* outY, std::vector<float>& scratch) noexcept
        {
            const uint32_t S     = layer.maxSeqLen;
            const uint32_t D     = layer.outDim;
            const uint32_t heads = std::max(1u, layer.numHeads);
            const uint32_t dHead = D / heads;
            const float invScale = 1.0f / std::sqrt(static_cast<float>(dHead));

            const float* elems = x;
            const float* mask  = x + static_cast<size_t>(S) * D;

            const size_t matSize = static_cast<size_t>(D) * D;
            const float* wQ = layer.weights.data();
            const float* wK = wQ + matSize;
            const float* wV = wK + matSize;
            const float* wO = wV + matSize;

            const bool hasBias = layer.bias.size() >= 4u * D;
            const float* bQ = hasBias ? layer.bias.data() : nullptr;
            const float* bK = hasBias ? (bQ + D) : nullptr;
            const float* bV = hasBias ? (bK + D) : nullptr;
            const float* bO = hasBias ? (bV + D) : nullptr;

            // Scratch layout: Q[S*D], K[S*D], V[S*D], AttnOut[S*D], Scores[S]
            scratch.resize(static_cast<size_t>(S) * D * 4u + S);
            float* Q      = scratch.data();
            float* K      = Q + static_cast<size_t>(S) * D;
            float* V      = K + static_cast<size_t>(S) * D;
            float* ctx    = V + static_cast<size_t>(S) * D;
            float* scores = ctx + static_cast<size_t>(S) * D;

            for (uint32_t s = 0; s < S; ++s)
            {
                const float* es = elems + static_cast<size_t>(s) * D;
                EvalLinear(es, wQ, bQ, Q + static_cast<size_t>(s) * D, D, D);
                EvalLinear(es, wK, bK, K + static_cast<size_t>(s) * D, D, D);
                EvalLinear(es, wV, bV, V + static_cast<size_t>(s) * D, D, D);
            }

            std::fill(ctx, ctx + static_cast<size_t>(S) * D, 0.0f);

            for (uint32_t h = 0; h < heads; ++h)
            {
                const uint32_t hOff = h * dHead;
                for (uint32_t i = 0; i < S; ++i)
                {
                    if (mask[i] <= 0.5f)
                        continue;
                    const float* qi = Q + static_cast<size_t>(i) * D + hOff;
                    float maxScore  = -std::numeric_limits<float>::infinity();
                    for (uint32_t j = 0; j < S; ++j)
                    {
                        if (mask[j] <= 0.5f)
                        {
                            scores[j] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const float* kj = K + static_cast<size_t>(j) * D + hOff;
                        scores[j]       = DotProduct(qi, kj, dHead) * invScale;
                        maxScore        = std::max(maxScore, scores[j]);
                    }
                    float sumExp = 0.0f;
                    for (uint32_t j = 0; j < S; ++j)
                    {
                        if (mask[j] > 0.5f)
                        {
                            scores[j] = std::exp(scores[j] - maxScore);
                            sumExp += scores[j];
                        }
                        else
                        {
                            scores[j] = 0.0f;
                        }
                    }
                    const float invSum = sumExp > 0.0f ? (1.0f / sumExp) : 0.0f;
                    float* outI = ctx + static_cast<size_t>(i) * D + hOff;
                    for (uint32_t j = 0; j < S; ++j)
                    {
                        const float w = scores[j] * invSum;
                        if (w == 0.0f)
                            continue;
                        const float* vj = V + static_cast<size_t>(j) * D + hOff;
                        for (uint32_t d = 0; d < dHead; ++d)
                            outI[d] += w * vj[d];
                    }
                }
            }

            // Masked mean pool across valid tokens -> output projection W_o
            std::vector<float> pooled(D, 0.0f);
            float validCount = 0.0f;
            for (uint32_t s = 0; s < S; ++s)
            {
                if (mask[s] > 0.5f)
                {
                    const float* cs = ctx + static_cast<size_t>(s) * D;
                    for (uint32_t d = 0; d < D; ++d)
                        pooled[d] += cs[d];
                    validCount += 1.0f;
                }
            }
            if (validCount > 0.0f)
            {
                const float invValid = 1.0f / validCount;
                for (uint32_t d = 0; d < D; ++d)
                    pooled[d] *= invValid;
            }
            EvalLinear(pooled.data(), wO, bO, outY, D, D);
        }

        // NCHW 2D convolution for Grid2D / VisualSensor CNNs:
        //   inDim = inChannels, outDim = outChannels, numHeads = kernelSize,
        //   maxSeqLen = stride | (padding << 16), inHeight / inWidth = spatial input dims
        //   weights layout: [outC, inC, kH, kW], bias: [outC]
        uint32_t EvalConv2D(const float* x, const LayerDesc& layer, float* outY) noexcept
        {
            const uint32_t inC  = layer.inDim;
            const uint32_t outC = layer.outDim;
            const uint32_t k    = std::max(1u, layer.numHeads);
            const uint32_t stride = std::max(1u, layer.maxSeqLen & 0xFFFFu);
            const uint32_t pad    = (layer.maxSeqLen >> 16) & 0xFFFFu;
            const uint32_t inH  = layer.inHeight;
            const uint32_t inW  = layer.inWidth;
            const uint32_t outH = (inH + 2u * pad - k) / stride + 1u;
            const uint32_t outW = (inW + 2u * pad - k) / stride + 1u;

            const float* wBase = layer.weights.data();
            const float* bBase = layer.bias.size() == outC ? layer.bias.data() : nullptr;

            for (uint32_t oc = 0; oc < outC; ++oc)
            {
                const float biasVal = bBase ? bBase[oc] : 0.0f;
                for (uint32_t oy = 0; oy < outH; ++oy)
                {
                    for (uint32_t ox = 0; ox < outW; ++ox)
                    {
                        float sum = biasVal;
                        for (uint32_t ic = 0; ic < inC; ++ic)
                        {
                            const float* xPlane = x + static_cast<size_t>(ic) * inH * inW;
                            const float* kPlane = wBase + (static_cast<size_t>(oc) * inC + ic) * k * k;
                            for (uint32_t ky = 0; ky < k; ++ky)
                            {
                                const int32_t iy = static_cast<int32_t>(oy * stride + ky) - static_cast<int32_t>(pad);
                                if (iy < 0 || iy >= static_cast<int32_t>(inH))
                                    continue;
                                for (uint32_t kx = 0; kx < k; ++kx)
                                {
                                    const int32_t ix = static_cast<int32_t>(ox * stride + kx) - static_cast<int32_t>(pad);
                                    if (ix < 0 || ix >= static_cast<int32_t>(inW))
                                        continue;
                                    sum += xPlane[static_cast<size_t>(iy) * inW + ix] * kPlane[static_cast<size_t>(ky) * k + kx];
                                }
                            }
                        }
                        if (layer.activation != ActivationType::None)
                            sum = ApplyActivationScalar(layer.activation, sum);
                        outY[(static_cast<size_t>(oc) * outH + oy) * outW + ox] = sum;
                    }
                }
            }
            return outC * outH * outW;
        }

        // Binary serialization helpers
        struct ByteWriter
        {
            std::vector<uint8_t>& out;

            template <typename T>
            void WritePod(const T& v)
            {
                const auto* p = reinterpret_cast<const uint8_t*>(&v);
                out.insert(out.end(), p, p + sizeof(T));
            }

            void WriteFloats(const std::vector<float>& vec)
            {
                const uint32_t n = static_cast<uint32_t>(vec.size());
                WritePod(n);
                if (n > 0)
                {
                    const auto* p = reinterpret_cast<const uint8_t*>(vec.data());
                    out.insert(out.end(), p, p + static_cast<size_t>(n) * sizeof(float));
                }
            }
        };

        struct ByteReader
        {
            const uint8_t* ptr = nullptr;
            size_t size        = 0;
            size_t pos         = 0;

            template <typename T>
            bool ReadPod(T& v)
            {
                if (pos + sizeof(T) > size)
                    return false;
                std::memcpy(&v, ptr + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }

            bool ReadFloats(std::vector<float>& vec)
            {
                uint32_t n = 0;
                if (!ReadPod(n))
                    return false;
                const size_t bytes = static_cast<size_t>(n) * sizeof(float);
                if (pos + bytes > size)
                    return false;
                vec.resize(n);
                if (bytes > 0)
                {
                    std::memcpy(vec.data(), ptr + pos, bytes);
                    pos += bytes;
                }
                return true;
            }
        };
    }

    uint32_t ModelSpec::TotalOutputDim() const noexcept
    {
        uint32_t total = continuousOutputDim;
        for (uint32_t b : discreteBranchSizes)
            total += b;
        return total;
    }

    uint32_t ModelSpec::MemoryFloatsPerAgent() const noexcept
    {
        if (memoryType == MemoryType::None || memoryLayers == 0 || memoryHiddenSize == 0)
            return 0;
        const uint32_t mult = (memoryType == MemoryType::LSTM) ? 2u : 1u;
        return memoryLayers * memoryHiddenSize * mult;
    }

    NativeSimdBackend::NativeSimdBackend(ModelSpec spec)
        : m_spec(std::move(spec))
    {
    }

    Result NativeSimdBackend::EvaluateBatch(const EvalBatchRequest& request)
    {
        if (request.batchSize == 0)
            return Result::Ok();
        if (!request.observations)
            return Result::Fail("NativeSimdBackend::EvaluateBatch: observations pointer is null");

        const uint32_t inDim    = m_spec.inputDim;
        const uint32_t outDim   = m_spec.TotalOutputDim();
        const uint32_t memDim   = m_spec.MemoryFloatsPerAgent();
        const uint32_t contDim  = m_spec.continuousOutputDim;
        const uint32_t discCnt  = static_cast<uint32_t>(m_spec.discreteBranchSizes.size());
        uint32_t totalLogits    = 0;
        for (uint32_t s : m_spec.discreteBranchSizes)
            totalLogits += s;

        uint32_t maxDim = std::max(inDim, outDim);
        for (const LayerDesc& l : m_spec.layers)
        {
            if (l.kind == LayerKind::Conv2D)
            {
                const uint32_t k      = std::max(1u, l.numHeads);
                const uint32_t stride = std::max(1u, l.maxSeqLen & 0xFFFFu);
                const uint32_t pad    = (l.maxSeqLen >> 16) & 0xFFFFu;
                const uint32_t outH   = (l.inHeight + 2u * pad - k) / stride + 1u;
                const uint32_t outW   = (l.inWidth + 2u * pad - k) / stride + 1u;
                maxDim = std::max({ maxDim, l.inDim * l.inHeight * l.inWidth, l.outDim * outH * outW });
            }
            else
            {
                maxDim = std::max({ maxDim, l.inDim, l.outDim });
            }
        }

        m_bufA.resize(maxDim);
        m_bufB.resize(maxDim);

        for (uint32_t b = 0; b < request.batchSize; ++b)
        {
            const float* obs = request.observations + static_cast<size_t>(b) * inDim;
            float* cur       = m_bufA.data();
            float* nxt       = m_bufB.data();

            // 1. Copy input & apply baked RunningMeanStd normalization if enabled
            if (m_spec.obsNorm.enabled && m_spec.obsNorm.mean.size() == inDim && m_spec.obsNorm.invStd.size() == inDim)
            {
                const float clip = m_spec.obsNorm.clip;
                for (uint32_t i = 0; i < inDim; ++i)
                {
                    const float v = (obs[i] - m_spec.obsNorm.mean[i]) * m_spec.obsNorm.invStd[i];
                    cur[i] = std::clamp(v, -clip, clip);
                }
            }
            else
            {
                std::memcpy(cur, obs, static_cast<size_t>(inDim) * sizeof(float));
            }

            uint32_t curDim     = inDim;
            uint32_t memLayerId = 0;
            float* agentMem     = (memDim > 0 && request.memoryState) ? (request.memoryState + static_cast<size_t>(b) * memDim) : nullptr;

            // 2. Execute sequential layers
            for (const LayerDesc& layer : m_spec.layers)
            {
                switch (layer.kind)
                {
                case LayerKind::Linear:
                {
                    if (layer.weights.size() < static_cast<size_t>(layer.outDim) * layer.inDim)
                        return Result::Fail("NativeSimdBackend: Linear layer weight size mismatch");
                    const float* biasPtr = layer.bias.size() == layer.outDim ? layer.bias.data() : nullptr;
                    EvalLinear(cur, layer.weights.data(), biasPtr, nxt, layer.inDim, layer.outDim);
                    if (layer.activation != ActivationType::None)
                    {
                        for (uint32_t i = 0; i < layer.outDim; ++i)
                            nxt[i] = ApplyActivationScalar(layer.activation, nxt[i]);
                    }
                    curDim = layer.outDim;
                    std::swap(cur, nxt);
                    break;
                }
                case LayerKind::LayerNorm:
                {
                    const float* gamma = layer.weights.size() == layer.inDim ? layer.weights.data() : nullptr;
                    const float* beta  = layer.bias.size() == layer.inDim ? layer.bias.data() : nullptr;
                    EvalLayerNorm(cur, gamma, beta, nxt, layer.inDim, layer.epsilon);
                    curDim = layer.inDim;
                    std::swap(cur, nxt);
                    break;
                }
                case LayerKind::Activation:
                {
                    for (uint32_t i = 0; i < curDim; ++i)
                        cur[i] = ApplyActivationScalar(layer.activation, cur[i]);
                    break;
                }
                case LayerKind::GRU:
                {
                    if (!agentMem)
                        return Result::Fail("NativeSimdBackend: GRU layer requires non-null memoryState");
                    float* hPtr = agentMem + static_cast<size_t>(memLayerId) * layer.outDim;
                    EvalGruCell(cur, hPtr, layer, nxt, m_gateScratch);
                    ++memLayerId;
                    curDim = layer.outDim;
                    std::swap(cur, nxt);
                    break;
                }
                case LayerKind::LSTM:
                {
                    if (!agentMem)
                        return Result::Fail("NativeSimdBackend: LSTM layer requires non-null memoryState");
                    const size_t layerStride = static_cast<size_t>(m_spec.memoryLayers) * m_spec.memoryHiddenSize;
                    float* hPtr = agentMem + static_cast<size_t>(memLayerId) * layer.outDim;
                    float* cPtr = agentMem + layerStride + static_cast<size_t>(memLayerId) * layer.outDim;
                    EvalLstmCell(cur, hPtr, cPtr, layer, nxt, m_gateScratch);
                    ++memLayerId;
                    curDim = layer.outDim;
                    std::swap(cur, nxt);
                    break;
                }
                case LayerKind::MultiHeadAttention:
                {
                    EvalMultiHeadAttentionPool(cur, layer, nxt, m_gateScratch);
                    curDim = layer.outDim;
                    std::swap(cur, nxt);
                    break;
                }
                case LayerKind::Conv2D:
                {
                    curDim = EvalConv2D(cur, layer, nxt);
                    std::swap(cur, nxt);
                    break;
                }
                }
            }

            // 3. Write outputs
            if (request.outRawOutputs)
            {
                std::memcpy(request.outRawOutputs + static_cast<size_t>(b) * outDim,
                            cur,
                            static_cast<size_t>(outDim) * sizeof(float));
            }
            if (request.outContinuous && contDim > 0)
            {
                std::memcpy(request.outContinuous + static_cast<size_t>(b) * contDim,
                            cur,
                            static_cast<size_t>(contDim) * sizeof(float));
            }
            if (request.outDiscrete && discCnt > 0)
            {
                const float* logitsBase   = cur + contDim;
                const uint8_t* maskBase   = request.actionMask ? (request.actionMask + static_cast<size_t>(b) * totalLogits) : nullptr;
                int32_t* outDisc          = request.outDiscrete + static_cast<size_t>(b) * discCnt;
                uint32_t logitOffset      = 0;
                for (uint32_t br = 0; br < discCnt; ++br)
                {
                    const uint32_t sz = m_spec.discreteBranchSizes[br];
                    int32_t bestIdx   = 0;
                    float bestVal     = -std::numeric_limits<float>::infinity();
                    for (uint32_t k = 0; k < sz; ++k)
                    {
                        if (maskBase && maskBase[logitOffset + k] == 0u)
                            continue;
                        const float v = logitsBase[logitOffset + k];
                        if (v > bestVal)
                        {
                            bestVal = v;
                            bestIdx = static_cast<int32_t>(k);
                        }
                    }
                    outDisc[br] = bestIdx;
                    logitOffset += sz;
                }
            }
        }

        return Result::Ok();
    }

    Result NativeSimdBackend::SaveToBytes(const ModelSpec& spec, std::vector<uint8_t>& outBytes)
    {
        outBytes.clear();
        ByteWriter w{ outBytes };
        w.WritePod(kNmlMagic);
        w.WritePod(kNmlVersion);
        w.WritePod(spec.schemaHash);
        w.WritePod(spec.inputDim);
        w.WritePod(spec.continuousOutputDim);

        const uint32_t discCount = static_cast<uint32_t>(spec.discreteBranchSizes.size());
        w.WritePod(discCount);
        for (uint32_t sz : spec.discreteBranchSizes)
            w.WritePod(sz);

        w.WritePod(static_cast<uint8_t>(spec.memoryType));
        w.WritePod(spec.memoryLayers);
        w.WritePod(spec.memoryHiddenSize);

        const uint8_t normEnabled = spec.obsNorm.enabled ? 1u : 0u;
        w.WritePod(normEnabled);
        w.WritePod(spec.obsNorm.clip);
        w.WriteFloats(spec.obsNorm.mean);
        w.WriteFloats(spec.obsNorm.invStd);

        const uint32_t layerCount = static_cast<uint32_t>(spec.layers.size());
        w.WritePod(layerCount);
        for (const LayerDesc& l : spec.layers)
        {
            w.WritePod(static_cast<uint8_t>(l.kind));
            w.WritePod(static_cast<uint8_t>(l.activation));
            w.WritePod(l.inDim);
            w.WritePod(l.outDim);
            w.WritePod(l.numHeads);
            w.WritePod(l.maxSeqLen);
            w.WritePod(l.inHeight);
            w.WritePod(l.inWidth);
            w.WritePod(l.epsilon);
            w.WriteFloats(l.weights);
            w.WriteFloats(l.bias);
        }

        return Result::Ok();
    }

    Result NativeSimdBackend::LoadFromBytes(std::span<const uint8_t> bytes, ModelSpec& outSpec, SchemaHash expectedHash)
    {
        ByteReader r{ bytes.data(), bytes.size(), 0 };
        uint32_t magic = 0, version = 0;
        if (!r.ReadPod(magic) || !r.ReadPod(version))
            return Result::Fail("NML: truncated header");
        if (magic != kNmlMagic)
            return Result::Fail("NML: invalid file magic");
        if (version != kNmlVersion)
            return Result::Fail("NML: unsupported version " + std::to_string(version));

        ModelSpec spec{};
        if (!r.ReadPod(spec.schemaHash) || !r.ReadPod(spec.inputDim) || !r.ReadPod(spec.continuousOutputDim))
            return Result::Fail("NML: truncated model metadata");

        if (expectedHash != 0 && spec.schemaHash != expectedHash)
            return Result::Fail("NML: schema hash mismatch (observations/actions changed since training)");

        uint32_t discCount = 0;
        if (!r.ReadPod(discCount))
            return Result::Fail("NML: truncated discrete branch count");
        spec.discreteBranchSizes.resize(discCount);
        for (uint32_t i = 0; i < discCount; ++i)
        {
            if (!r.ReadPod(spec.discreteBranchSizes[i]))
                return Result::Fail("NML: truncated discrete branch sizes");
        }

        uint8_t memType = 0;
        if (!r.ReadPod(memType) || !r.ReadPod(spec.memoryLayers) || !r.ReadPod(spec.memoryHiddenSize))
            return Result::Fail("NML: truncated memory spec");
        spec.memoryType = static_cast<MemoryType>(memType);

        uint8_t normEnabled = 0;
        if (!r.ReadPod(normEnabled) || !r.ReadPod(spec.obsNorm.clip) ||
            !r.ReadFloats(spec.obsNorm.mean) || !r.ReadFloats(spec.obsNorm.invStd))
            return Result::Fail("NML: truncated obsNorm");
        spec.obsNorm.enabled = (normEnabled != 0);

        uint32_t layerCount = 0;
        if (!r.ReadPod(layerCount))
            return Result::Fail("NML: truncated layer count");
        spec.layers.resize(layerCount);
        for (uint32_t i = 0; i < layerCount; ++i)
        {
            LayerDesc& l = spec.layers[i];
            uint8_t kind = 0, act = 0;
            if (!r.ReadPod(kind) || !r.ReadPod(act) ||
                !r.ReadPod(l.inDim) || !r.ReadPod(l.outDim) ||
                !r.ReadPod(l.numHeads) || !r.ReadPod(l.maxSeqLen) ||
                !r.ReadPod(l.inHeight) || !r.ReadPod(l.inWidth) ||
                !r.ReadPod(l.epsilon) ||
                !r.ReadFloats(l.weights) || !r.ReadFloats(l.bias))
                return Result::Fail("NML: truncated layer " + std::to_string(i));
            l.kind       = static_cast<LayerKind>(kind);
            l.activation = static_cast<ActivationType>(act);
        }

        outSpec = std::move(spec);
        return Result::Ok();
    }

    Result NativeSimdBackend::SaveToFile(const ModelSpec& spec, const std::filesystem::path& path)
    {
        std::vector<uint8_t> bytes;
        if (Result res = SaveToBytes(spec, bytes); !res)
            return res;
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file)
            return Result::Fail("NML: failed to open file for writing: " + path.string());
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file)
            return Result::Fail("NML: failed writing file: " + path.string());
        return Result::Ok();
    }

    Result NativeSimdBackend::LoadFromFile(const std::filesystem::path& path, ModelSpec& outSpec, SchemaHash expectedHash)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
            return Result::Fail("NML: failed to open file: " + path.string());
        const std::streamsize sz = file.tellg();
        if (sz < 0)
            return Result::Fail("NML: invalid file size");
        file.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (sz > 0 && !file.read(reinterpret_cast<char*>(bytes.data()), sz))
            return Result::Fail("NML: failed reading file: " + path.string());
        return LoadFromBytes(bytes, outSpec, expectedHash);
    }
}
