#include "NoxML/TrainingBridge.h"
#include "NoxML/Environment.h"
#include "Protocol.h"

#include <cstring>

namespace NoxML
{
    namespace
    {
        struct Writer
        {
            std::vector<uint8_t>& buf;

            template <typename T>
            void Pod(const T& v)
            {
                const auto* p = reinterpret_cast<const uint8_t*>(&v);
                buf.insert(buf.end(), p, p + sizeof(T));
            }

            void Bytes(const void* data, size_t n)
            {
                if (n == 0)
                    return;
                const auto* p = static_cast<const uint8_t*>(data);
                buf.insert(buf.end(), p, p + n);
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
                if (pos + sizeof(T) > size)
                    return false;
                std::memcpy(&v, ptr + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }

            bool Bytes(void* dst, size_t n)
            {
                if (pos + n > size)
                    return false;
                if (n > 0)
                    std::memcpy(dst, ptr + pos, n);
                pos += n;
                return true;
            }

            bool String(std::string& out)
            {
                uint32_t n = 0;
                if (!Pod(n) || pos + n > size)
                    return false;
                out.assign(reinterpret_cast<const char*>(ptr + pos), n);
                pos += n;
                return true;
            }
        };
    }

    TrainingBridge::TrainingBridge(std::unique_ptr<ITransport> transport)
        : m_transport(std::move(transport))
    {
    }

    void TrainingBridge::Close() noexcept
    {
        if (m_transport)
            m_transport->Close();
        m_handshaked = false;
    }

    Result TrainingBridge::Handshake(EnvironmentManager& env)
    {
        if (!IsConnected())
            return Result::Fail("TrainingBridge::Handshake: transport not connected");

        m_txBuf.clear();
        Writer w{ m_txBuf };
        w.Pod(Protocol::kProtocolMagic);
        w.Pod(Protocol::kProtocolVersion);
        w.Pod(static_cast<uint8_t>(Protocol::MsgType::HandshakeReq));

        const auto& behaviors = env.Behaviors();
        const uint32_t behCount = static_cast<uint32_t>(behaviors.size());
        w.Pod(behCount);
        for (const BehaviorSpec& b : behaviors)
        {
            w.String(b.name);
            w.Pod(b.ComputeHash());
            w.Pod(b.ObservationFloatCount());
            w.Pod(b.actions.ContinuousCount());
            const auto discSizes = b.actions.DiscreteBranchSizes();
            const uint32_t discCount = static_cast<uint32_t>(discSizes.size());
            w.Pod(discCount);
            for (uint32_t sz : discSizes)
                w.Pod(sz);
            w.Pod(static_cast<uint8_t>(b.memoryType));
            w.Pod(b.memoryLayers);
            w.Pod(b.memoryHiddenSize);
        }
        w.Pod(env.ActiveAgentCount());

        if (Result res = m_transport->Send(m_txBuf); !res)
            return res;
        if (Result res = m_transport->Receive(m_rxBuf); !res)
            return res;

        Reader r{ m_rxBuf.data(), m_rxBuf.size(), 0 };
        uint32_t magic = 0, version = 0;
        uint8_t msgType = 0;
        uint64_t seed   = 0;
        uint32_t paramCount = 0;
        if (!r.Pod(magic) || !r.Pod(version) || !r.Pod(msgType) || !r.Pod(seed) || !r.Pod(paramCount))
            return Result::Fail("TrainingBridge::Handshake: malformed HandshakeAck");
        if (magic != Protocol::kProtocolMagic || msgType != static_cast<uint8_t>(Protocol::MsgType::HandshakeAck))
            return Result::Fail("TrainingBridge::Handshake: unexpected header or message type");

        for (uint32_t i = 0; i < paramCount; ++i)
        {
            std::string key;
            float val = 0.0f;
            if (!r.String(key) || !r.Pod(val))
                return Result::Fail("TrainingBridge::Handshake: malformed curriculum param");
            env.Params().SetFloat(key, val);
        }

        m_handshaked = true;
        return Result::Ok();
    }

    Result TrainingBridge::ExchangeStep(EnvironmentManager& env, const std::vector<AgentId>& trainingAgents)
    {
        if (!m_handshaked)
        {
            if (Result res = Handshake(env); !res)
                return res;
        }

        m_txBuf.clear();
        Writer w{ m_txBuf };
        w.Pod(Protocol::kProtocolMagic);
        w.Pod(Protocol::kProtocolVersion);
        w.Pod(static_cast<uint8_t>(Protocol::MsgType::StepData));
        w.Pod(env.GlobalStep());

        const uint32_t count = static_cast<uint32_t>(trainingAgents.size());
        w.Pod(count);

        auto& agents = env.Agents();
        for (AgentId id : trainingAgents)
        {
            const auto& slot = agents[id];
            w.Pod(id);
            w.Pod(slot.config.behaviorId);
            w.Pod(slot.config.groupId);
            w.Pod(slot.reward);
            w.Pod(slot.groupReward);
            w.Pod(static_cast<uint8_t>(slot.endReason));

            const TensorView obs = slot.obsStack.View();
            const uint32_t obsN  = static_cast<uint32_t>(obs.count);
            w.Pod(obsN);
            w.Bytes(obs.data, static_cast<size_t>(obsN) * sizeof(float));

            const uint32_t maskN = static_cast<uint32_t>(slot.actions.discreteMask.size());
            w.Pod(maskN);
            w.Bytes(slot.actions.discreteMask.data(), maskN);
        }

        const auto metrics = env.Params().ConsumeMetrics();
        const uint32_t metricCount = static_cast<uint32_t>(metrics.size());
        w.Pod(metricCount);
        for (const auto& [k, v] : metrics)
        {
            w.String(k);
            w.Pod(v);
        }

        if (Result res = m_transport->Send(m_txBuf); !res)
            return res;
        if (Result res = m_transport->Receive(m_rxBuf); !res)
            return res;

        Reader r{ m_rxBuf.data(), m_rxBuf.size(), 0 };
        uint32_t magic = 0, version = 0;
        uint8_t msgType = 0;
        if (!r.Pod(magic) || !r.Pod(version) || !r.Pod(msgType))
            return Result::Fail("TrainingBridge::ExchangeStep: malformed reply header");
        if (msgType == static_cast<uint8_t>(Protocol::MsgType::Shutdown))
        {
            Close();
            return Result::Fail("TrainingBridge: peer requested shutdown");
        }
        if (magic != Protocol::kProtocolMagic || msgType != static_cast<uint8_t>(Protocol::MsgType::StepActions))
            return Result::Fail("TrainingBridge::ExchangeStep: unexpected message type");

        uint32_t actionCount = 0;
        if (!r.Pod(actionCount))
            return Result::Fail("TrainingBridge::ExchangeStep: missing actionCount");

        for (uint32_t i = 0; i < actionCount; ++i)
        {
            AgentId id       = kInvalidAgentId;
            uint8_t doReset  = 0;
            uint64_t seed    = 0;
            uint32_t contN   = 0;
            uint32_t discN   = 0;
            if (!r.Pod(id) || !r.Pod(doReset) || !r.Pod(seed) || !r.Pod(contN))
                return Result::Fail("TrainingBridge::ExchangeStep: malformed agent action header");

            if (id < agents.size() && agents[id].active)
            {
                auto& slot = agents[id];
                if (doReset != 0)
                    env.ResetAgent(id, seed);
                if (contN == slot.actions.continuous.size())
                {
                    if (!r.Bytes(slot.actions.continuous.data(), static_cast<size_t>(contN) * sizeof(float)))
                        return Result::Fail("TrainingBridge::ExchangeStep: truncated continuous actions");
                }
                else
                {
                    return Result::Fail("TrainingBridge::ExchangeStep: continuous action count mismatch");
                }
                if (!r.Pod(discN) || discN != slot.actions.discrete.size())
                    return Result::Fail("TrainingBridge::ExchangeStep: discrete action count mismatch");
                if (!r.Bytes(slot.actions.discrete.data(), static_cast<size_t>(discN) * sizeof(int32_t)))
                    return Result::Fail("TrainingBridge::ExchangeStep: truncated discrete actions");
            }
            else
            {
                return Result::Fail("TrainingBridge::ExchangeStep: unknown agentId");
            }
        }

        uint32_t paramCount = 0;
        if (!r.Pod(paramCount))
            return Result::Fail("TrainingBridge::ExchangeStep: missing curriculum paramCount");
        for (uint32_t i = 0; i < paramCount; ++i)
        {
            std::string key;
            float val = 0.0f;
            if (!r.String(key) || !r.Pod(val))
                return Result::Fail("TrainingBridge::ExchangeStep: malformed curriculum param");
            env.Params().SetFloat(key, val);
        }

        return Result::Ok();
    }
}
