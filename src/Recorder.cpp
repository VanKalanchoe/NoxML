#include "NoxML/Recorder.h"

#include <cstring>
#include <fstream>

namespace NoxML
{
    namespace
    {
        struct Writer
        {
            std::vector<uint8_t>& out;

            template <typename T>
            void Pod(const T& v)
            {
                const auto* p = reinterpret_cast<const uint8_t*>(&v);
                out.insert(out.end(), p, p + sizeof(T));
            }

            void Bytes(const void* data, size_t n)
            {
                if (n == 0) return;
                const auto* p = static_cast<const uint8_t*>(data);
                out.insert(out.end(), p, p + n);
            }

            void String(const std::string& s)
            {
                const uint32_t n = static_cast<uint32_t>(s.size());
                Pod(n);
                Bytes(s.data(), n);
            }
        };

        struct Reader
        {
            const uint8_t* ptr = nullptr;
            size_t size        = 0;
            size_t pos         = 0;

            template <typename T>
            bool Pod(T& v)
            {
                if (pos + sizeof(T) > size) return false;
                std::memcpy(&v, ptr + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }

            bool Bytes(void* dst, size_t n)
            {
                if (pos + n > size) return false;
                if (n > 0) std::memcpy(dst, ptr + pos, n);
                pos += n;
                return true;
            }

            bool String(std::string& out)
            {
                uint32_t n = 0;
                if (!Pod(n) || pos + n > size) return false;
                out.assign(reinterpret_cast<const char*>(ptr + pos), n);
                pos += n;
                return true;
            }
        };
    }

    void DemoRecorder::BeginRecording(const BehaviorSpec& behavior)
    {
        m_header.behaviorName        = behavior.name;
        m_header.schemaHash          = behavior.ComputeHash();
        m_header.obsDim              = behavior.ObservationFloatCount();
        m_header.continuousDim       = behavior.actions.ContinuousCount();
        m_header.discreteBranchSizes = behavior.actions.DiscreteBranchSizes();
        m_header.totalMaskSize       = behavior.actions.TotalActionMaskSize();
        m_currentEpisode             = {};
        m_episodes.clear();
    }

    void DemoRecorder::RecordStep(std::span<const float> obs,
                                  std::span<const float> continuousActions,
                                  std::span<const int32_t> discreteActions,
                                  std::span<const uint8_t> actionMask,
                                  float reward,
                                  EpisodeEndReason endReason)
    {
        DemoStep step;
        step.obs.assign(obs.begin(), obs.end());
        step.continuousActions.assign(continuousActions.begin(), continuousActions.end());
        step.discreteActions.assign(discreteActions.begin(), discreteActions.end());
        step.actionMask.assign(actionMask.begin(), actionMask.end());
        step.reward    = reward;
        step.endReason = endReason;

        m_currentEpisode.totalReward += reward;
        m_currentEpisode.steps.push_back(std::move(step));

        if (endReason != EpisodeEndReason::None)
            FinishEpisode();
    }

    void DemoRecorder::FinishEpisode()
    {
        if (!m_currentEpisode.steps.empty())
        {
            m_episodes.push_back(std::move(m_currentEpisode));
            m_currentEpisode = {};
        }
    }

    uint32_t DemoRecorder::TotalRecordedSteps() const noexcept
    {
        uint32_t total = static_cast<uint32_t>(m_currentEpisode.steps.size());
        for (const DemoEpisode& ep : m_episodes)
            total += static_cast<uint32_t>(ep.steps.size());
        return total;
    }

    Result DemoRecorder::SaveToBytes(std::vector<uint8_t>& outBytes) const
    {
        outBytes.clear();
        Writer w{ outBytes };
        w.Pod(kNrecMagic);
        w.Pod(kNrecVersion);
        w.String(m_header.behaviorName);
        w.Pod(m_header.schemaHash);
        w.Pod(m_header.obsDim);
        w.Pod(m_header.continuousDim);
        const uint32_t discCount = static_cast<uint32_t>(m_header.discreteBranchSizes.size());
        w.Pod(discCount);
        for (uint32_t sz : m_header.discreteBranchSizes)
            w.Pod(sz);
        w.Pod(m_header.totalMaskSize);

        const uint32_t epCount = static_cast<uint32_t>(m_episodes.size());
        w.Pod(epCount);
        for (const DemoEpisode& ep : m_episodes)
        {
            w.Pod(ep.totalReward);
            const uint32_t stepCount = static_cast<uint32_t>(ep.steps.size());
            w.Pod(stepCount);
            for (const DemoStep& s : ep.steps)
            {
                const uint32_t obsN  = static_cast<uint32_t>(s.obs.size());
                const uint32_t contN = static_cast<uint32_t>(s.continuousActions.size());
                const uint32_t discN = static_cast<uint32_t>(s.discreteActions.size());
                const uint32_t maskN = static_cast<uint32_t>(s.actionMask.size());
                w.Pod(obsN);
                w.Bytes(s.obs.data(), static_cast<size_t>(obsN) * sizeof(float));
                w.Pod(contN);
                w.Bytes(s.continuousActions.data(), static_cast<size_t>(contN) * sizeof(float));
                w.Pod(discN);
                w.Bytes(s.discreteActions.data(), static_cast<size_t>(discN) * sizeof(int32_t));
                w.Pod(maskN);
                w.Bytes(s.actionMask.data(), maskN);
                w.Pod(s.reward);
                w.Pod(static_cast<uint8_t>(s.endReason));
            }
        }
        return Result::Ok();
    }

    Result DemoRecorder::SaveToFile(const std::filesystem::path& path) const
    {
        std::vector<uint8_t> bytes;
        if (Result res = SaveToBytes(bytes); !res)
            return res;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f)
            return Result::Fail("NREC: failed to open file for writing: " + path.string());
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!f)
            return Result::Fail("NREC: failed writing file: " + path.string());
        return Result::Ok();
    }

    Result DemoReader::LoadFromBytes(std::span<const uint8_t> bytes,
                                     DemoHeader& outHeader,
                                     std::vector<DemoEpisode>& outEpisodes,
                                     SchemaHash expectedHash)
    {
        Reader r{ bytes.data(), bytes.size(), 0 };
        uint32_t magic = 0, version = 0;
        if (!r.Pod(magic) || !r.Pod(version))
            return Result::Fail("NREC: truncated header");
        if (magic != kNrecMagic)
            return Result::Fail("NREC: invalid file magic");
        if (version != kNrecVersion)
            return Result::Fail("NREC: unsupported version " + std::to_string(version));

        DemoHeader hdr{};
        if (!r.String(hdr.behaviorName) || !r.Pod(hdr.schemaHash) ||
            !r.Pod(hdr.obsDim) || !r.Pod(hdr.continuousDim))
            return Result::Fail("NREC: truncated header metadata");

        if (expectedHash != 0 && hdr.schemaHash != expectedHash)
            return Result::Fail("NREC: schema hash mismatch");

        uint32_t discCount = 0;
        if (!r.Pod(discCount))
            return Result::Fail("NREC: truncated discrete branch count");
        hdr.discreteBranchSizes.resize(discCount);
        for (uint32_t i = 0; i < discCount; ++i)
        {
            if (!r.Pod(hdr.discreteBranchSizes[i]))
                return Result::Fail("NREC: truncated discrete branch sizes");
        }
        if (!r.Pod(hdr.totalMaskSize))
            return Result::Fail("NREC: truncated mask size");

        uint32_t epCount = 0;
        if (!r.Pod(epCount))
            return Result::Fail("NREC: truncated episode count");

        std::vector<DemoEpisode> episodes(epCount);
        for (uint32_t e = 0; e < epCount; ++e)
        {
            DemoEpisode& ep = episodes[e];
            uint32_t stepCount = 0;
            if (!r.Pod(ep.totalReward) || !r.Pod(stepCount))
                return Result::Fail("NREC: truncated episode header");
            ep.steps.resize(stepCount);
            for (uint32_t s = 0; s < stepCount; ++s)
            {
                DemoStep& step = ep.steps[s];
                uint32_t obsN = 0, contN = 0, discN = 0, maskN = 0;
                uint8_t endR = 0;
                if (!r.Pod(obsN)) return Result::Fail("NREC: truncated obs count");
                step.obs.resize(obsN);
                if (!r.Bytes(step.obs.data(), static_cast<size_t>(obsN) * sizeof(float))) return Result::Fail("NREC: truncated obs");
                if (!r.Pod(contN)) return Result::Fail("NREC: truncated cont count");
                step.continuousActions.resize(contN);
                if (!r.Bytes(step.continuousActions.data(), static_cast<size_t>(contN) * sizeof(float))) return Result::Fail("NREC: truncated cont");
                if (!r.Pod(discN)) return Result::Fail("NREC: truncated disc count");
                step.discreteActions.resize(discN);
                if (!r.Bytes(step.discreteActions.data(), static_cast<size_t>(discN) * sizeof(int32_t))) return Result::Fail("NREC: truncated disc");
                if (!r.Pod(maskN)) return Result::Fail("NREC: truncated mask count");
                step.actionMask.resize(maskN);
                if (!r.Bytes(step.actionMask.data(), maskN)) return Result::Fail("NREC: truncated mask");
                if (!r.Pod(step.reward) || !r.Pod(endR)) return Result::Fail("NREC: truncated reward/endReason");
                step.endReason = static_cast<EpisodeEndReason>(endR);
            }
        }

        outHeader   = std::move(hdr);
        outEpisodes = std::move(episodes);
        return Result::Ok();
    }

    Result DemoReader::LoadFromFile(const std::filesystem::path& path,
                                    DemoHeader& outHeader,
                                    std::vector<DemoEpisode>& outEpisodes,
                                    SchemaHash expectedHash)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
            return Result::Fail("NREC: failed to open file: " + path.string());
        const std::streamsize sz = f.tellg();
        if (sz < 0)
            return Result::Fail("NREC: invalid file size");
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (sz > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), sz))
            return Result::Fail("NREC: failed reading file: " + path.string());
        return LoadFromBytes(bytes, outHeader, outEpisodes, expectedHash);
    }
}
