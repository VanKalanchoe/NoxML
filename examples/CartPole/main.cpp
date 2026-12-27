// CartPole -- standalone headless C++20 RL validation example for NoxML.
//
//   Training (TCP):   CartPole.exe --train --port 5005 --agents 16
//   Training (SHM):   CartPole.exe --train --shm cartpole --agents 16
//   Inference (.nml): CartPole.exe --eval cartpole.nml --episodes 20

#include <NoxML/NoxML.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace
{
    struct CartPolePhysics
    {
        float x        = 0.0f;
        float xDot     = 0.0f;
        float theta    = 0.0f;
        float thetaDot = 0.0f;
        uint32_t steps = 0;

        void Reset(uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
            x        = dist(rng);
            xDot     = dist(rng);
            theta    = dist(rng);
            thetaDot = dist(rng);
            steps    = 0;
        }

        // Returns true if pole fell or cart left bounds (terminated).
        bool Step(int32_t action)
        {
            constexpr float kGravity       = 9.8f;
            constexpr float kMassCart      = 1.0f;
            constexpr float kMassPole      = 0.1f;
            constexpr float kTotalMass     = kMassCart + kMassPole;
            constexpr float kLength        = 0.5f;
            constexpr float kPoleMassLen   = kMassPole * kLength;
            constexpr float kForceMag      = 10.0f;
            constexpr float kTau           = 0.02f;
            constexpr float kXThreshold    = 2.4f;
            constexpr float kThetaThresh   = 12.0f * 3.14159265358979323846f / 180.0f;

            const float force     = (action == 1) ? kForceMag : -kForceMag;
            const float cosTheta  = std::cos(theta);
            const float sinTheta  = std::sin(theta);
            const float temp      = (force + kPoleMassLen * thetaDot * thetaDot * sinTheta) / kTotalMass;
            const float thetaAcc  = (kGravity * sinTheta - cosTheta * temp) /
                                    (kLength * (4.0f / 3.0f - kMassPole * cosTheta * cosTheta / kTotalMass));
            const float xAcc      = temp - kPoleMassLen * thetaAcc * cosTheta / kTotalMass;

            x        += kTau * xDot;
            xDot     += kTau * xAcc;
            theta    += kTau * thetaDot;
            thetaDot += kTau * thetaAcc;
            ++steps;

            return std::fabs(x) > kXThreshold || std::fabs(theta) > kThetaThresh;
        }
    };
}

int main(int argc, char** argv)
{
    bool trainMode       = false;
    std::string host     = "127.0.0.1";
    uint16_t port        = 5005;
    std::string shmName;
    std::string evalPath;
    uint32_t numAgents   = 16;
    uint32_t evalEpisodes = 20;

    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "--train"))
            trainMode = true;
        else if (!std::strcmp(argv[i], "--port") && i + 1 < argc)
            port = static_cast<uint16_t>(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--host") && i + 1 < argc)
            host = argv[++i];
        else if (!std::strcmp(argv[i], "--shm") && i + 1 < argc)
            shmName = argv[++i];
        else if (!std::strcmp(argv[i], "--eval") && i + 1 < argc)
            evalPath = argv[++i];
        else if (!std::strcmp(argv[i], "--agents") && i + 1 < argc)
            numAgents = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (!std::strcmp(argv[i], "--episodes") && i + 1 < argc)
            evalEpisodes = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
    }

    NoxML::EnvironmentManager env;

    NoxML::BehaviorSpec beh;
    beh.name = "CartPole";
    beh.observations
        .AddFloat("cart_pos", 1)
        .AddFloat("cart_vel", 1)
        .AddFloat("pole_angle", 1)
        .AddFloat("pole_ang_vel", 1);
    beh.actions.AddDiscrete("push", 2);
    const NoxML::SchemaHash expectedHash = beh.ComputeHash();

    if (!evalPath.empty())
    {
        NoxML::ModelSpec spec;
        if (NoxML::Result res = NoxML::NativeSimdBackend::LoadFromFile(evalPath, spec, expectedHash); !res)
        {
            std::fprintf(stderr, "[CartPole] failed to load '%s': %s\n", evalPath.c_str(), res.error.c_str());
            return 1;
        }
        beh.inferenceBackend = std::make_shared<NoxML::NativeSimdBackend>(std::move(spec));
        numAgents = 1;
    }

    const NoxML::BehaviorId behId = env.RegisterBehavior(std::move(beh));

    std::vector<CartPolePhysics> sims(numAgents);
    std::vector<NoxML::AgentId> agents(numAgents);

    env.SetResetCallback([&](NoxML::AgentId id, uint64_t seed) {
        if (id < sims.size())
            sims[id].Reset(seed + id * 1337ull + 1ull);
    });

    const NoxML::ControlMode mode = trainMode ? NoxML::ControlMode::Training
                                  : (!evalPath.empty() ? NoxML::ControlMode::Inference : NoxML::ControlMode::Heuristic);
    if (mode == NoxML::ControlMode::Heuristic)
    {
        env.SetHeuristicCallback(behId, [](NoxML::AgentId, NoxML::TensorView obs, NoxML::ActionWriter& act) {
            act.WriteDiscrete(0, obs[2] + 0.2f * obs[3] > 0.0f ? 1 : 0);
        });
    }

    for (uint32_t i = 0; i < numAgents; ++i)
    {
        NoxML::AgentConfig cfg{};
        cfg.behaviorId  = behId;
        cfg.controlMode = mode;
        cfg.maxSteps    = 500;
        agents[i]       = env.RegisterAgent(cfg);
        sims[i].Reset(i + 1ull);
    }

    std::unique_ptr<NoxML::TrainingBridge> bridge;
    if (trainMode)
    {
        if (!shmName.empty())
        {
            auto shm = std::make_unique<NoxML::SharedMemTransport>();
            if (NoxML::Result res = shm->CreateHost(shmName); !res)
            {
                std::fprintf(stderr, "[CartPole] %s\n", res.error.c_str());
                return 1;
            }
            std::printf("[CartPole] SharedMem host '%s' ready (%u agents)\n", shmName.c_str(), numAgents);
            bridge = std::make_unique<NoxML::TrainingBridge>(std::move(shm));
        }
        else
        {
            auto tcp = std::make_unique<NoxML::TcpTransport>();
            std::printf("[CartPole] listening on %s:%u (%u agents)...\n", host.c_str(), port, numAgents);
            std::fflush(stdout);
            if (NoxML::Result res = tcp->ListenAndAccept(host, port); !res)
            {
                std::fprintf(stderr, "[CartPole] %s\n", res.error.c_str());
                return 1;
            }
            bridge = std::make_unique<NoxML::TrainingBridge>(std::move(tcp));
        }
    }

    uint32_t completedEpisodes = 0;
    double totalScore          = 0.0;

    for (;;)
    {
        for (uint32_t i = 0; i < numAgents; ++i)
        {
            auto w = env.BeginObservation(agents[i]);
            w.WriteFloat(sims[i].x);
            w.WriteFloat(sims[i].xDot);
            w.WriteFloat(sims[i].theta);
            w.WriteFloat(sims[i].thetaDot);
            env.EndObservation(agents[i]);
        }

        if (NoxML::Result res = env.Step(bridge.get()); !res)
        {
            if (trainMode)
            {
                std::printf("[CartPole] training bridge closed: %s\n", res.error.c_str());
                return 0;
            }
            std::fprintf(stderr, "[CartPole] step error: %s\n", res.error.c_str());
            return 1;
        }

        for (uint32_t i = 0; i < numAgents; ++i)
        {
            const int32_t action = env.GetActionReader(agents[i]).ReadDiscrete(0);
            const bool fell      = sims[i].Step(action);
            env.AddReward(agents[i], 1.0f);
            if (fell)
            {
                env.EndEpisode(agents[i], NoxML::EpisodeEndReason::Terminated);
                if (!trainMode)
                {
                    totalScore += sims[i].steps;
                    ++completedEpisodes;
                }
            }
            else if (sims[i].steps >= 500)
            {
                env.EndEpisode(agents[i], NoxML::EpisodeEndReason::Truncated);
                if (!trainMode)
                {
                    totalScore += sims[i].steps;
                    ++completedEpisodes;
                }
            }
        }

        if (!trainMode && completedEpisodes >= evalEpisodes)
        {
            std::printf("[CartPole] %s mode: %u episodes, mean score = %.1f / 500.0\n",
                        evalPath.empty() ? "heuristic" : "inference",
                        completedEpisodes, totalScore / static_cast<double>(completedEpisodes));
            return 0;
        }
    }
}
