// The training classes in a build without them (NOXML_ENABLE_TRAINING_BRIDGE=OFF, for games that ship): nothing listens or connects, every
// call says why. So a program that uses them links either way.
#include "NoxML/TrainingBridge.h"

namespace NoxML
{
    namespace
    {
        Result WithoutTraining()
        {
            return Result::Fail("NoxML built with NOXML_ENABLE_TRAINING_BRIDGE=OFF");
        }
    }

    TcpTransport::TcpTransport() = default;
    TcpTransport::~TcpTransport() = default;
    Result TcpTransport::ListenAndAccept(const std::string&, uint16_t) { return WithoutTraining(); }
    Result TcpTransport::StartListening(const std::string&, uint16_t) { return WithoutTraining(); }
    bool TcpTransport::TryAccept() { return false; }
    Result TcpTransport::Connect(const std::string&, uint16_t) { return WithoutTraining(); }
    Result TcpTransport::Send(std::span<const uint8_t>) { return WithoutTraining(); }
    Result TcpTransport::Receive(std::vector<uint8_t>&) { return WithoutTraining(); }
    bool TcpTransport::IsConnected() const noexcept { return false; }
    void TcpTransport::Close() noexcept {}

    SharedMemTransport::~SharedMemTransport() = default;
    Result SharedMemTransport::CreateHost(const std::string&, size_t) { return WithoutTraining(); }
    Result SharedMemTransport::OpenClient(const std::string&, size_t) { return WithoutTraining(); }
    Result SharedMemTransport::Send(std::span<const uint8_t>) { return WithoutTraining(); }
    Result SharedMemTransport::Receive(std::vector<uint8_t>&) { return WithoutTraining(); }
    void SharedMemTransport::Close() noexcept {}

    TrainingBridge::TrainingBridge(std::unique_ptr<ITransport> transport) : m_transport(std::move(transport)) {}
    Result TrainingBridge::Handshake(EnvironmentManager&) { return WithoutTraining(); }
    Result TrainingBridge::ExchangeStep(EnvironmentManager&, const std::vector<AgentId>&) { return WithoutTraining(); }
    void TrainingBridge::Close() noexcept
    {
        if (m_transport)
            m_transport->Close();
    }
}
