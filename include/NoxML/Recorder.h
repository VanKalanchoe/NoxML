#pragma once

#include "Types.h"
#include "Agent.h"
#include "Behavior.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace NoxML
{
    constexpr uint32_t kNrecMagic   = 0x4345524Eu; // "NREC"
    constexpr uint32_t kNrecVersion = 1u;

    struct DemoHeader
    {
        std::string behaviorName;
        SchemaHash schemaHash          = 0;
        uint32_t obsDim                = 0;
        uint32_t continuousDim         = 0;
        std::vector<uint32_t> discreteBranchSizes;
        uint32_t totalMaskSize         = 0;
    };

    struct DemoStep
    {
        std::vector<float> obs;
        std::vector<float> continuousActions;
        std::vector<int32_t> discreteActions;
        std::vector<uint8_t> actionMask;
        float reward              = 0.0f;
        EpisodeEndReason endReason = EpisodeEndReason::None;
    };

    struct DemoEpisode
    {
        float totalReward = 0.0f;
        std::vector<DemoStep> steps;
    };

    // Records human or heuristic gameplay demonstrations to binary .nrec files for Behavioral Cloning / GAIL.
    class DemoRecorder
    {
    public:
        DemoRecorder() = default;

        void BeginRecording(const BehaviorSpec& behavior);
        void RecordStep(std::span<const float> obs,
                        std::span<const float> continuousActions,
                        std::span<const int32_t> discreteActions,
                        std::span<const uint8_t> actionMask,
                        float reward,
                        EpisodeEndReason endReason = EpisodeEndReason::None);
        void FinishEpisode();

        Result SaveToBytes(std::vector<uint8_t>& outBytes) const;
        Result SaveToFile(const std::filesystem::path& path) const;

        uint32_t CompletedEpisodeCount() const noexcept { return static_cast<uint32_t>(m_episodes.size()); }
        uint32_t TotalRecordedSteps() const noexcept;
        const DemoHeader& Header() const noexcept { return m_header; }

    private:
        DemoHeader m_header;
        DemoEpisode m_currentEpisode;
        std::vector<DemoEpisode> m_episodes;
    };

    // Loads and validates .nrec demonstration files.
    class DemoReader
    {
    public:
        static Result LoadFromBytes(std::span<const uint8_t> bytes,
                                    DemoHeader& outHeader,
                                    std::vector<DemoEpisode>& outEpisodes,
                                    SchemaHash expectedHash = 0);
        static Result LoadFromFile(const std::filesystem::path& path,
                                   DemoHeader& outHeader,
                                   std::vector<DemoEpisode>& outEpisodes,
                                   SchemaHash expectedHash = 0);
    };
}
