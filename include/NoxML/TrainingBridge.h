#pragma once

#include "Types.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace NoxML
{
    class EnvironmentManager;

    class ITransport
    {
    public:
        virtual ~ITransport() = default;
        virtual Result Send(std::span<const uint8_t> payload) = 0;
        virtual Result Receive(std::vector<uint8_t>& outPayload) = 0;
        virtual bool IsConnected() const noexcept = 0;
        virtual void Close() noexcept = 0;
    };

    // Cross-platform TCP transport (length-prefixed binary messages, TCP_NODELAY).
    class TcpTransport final : public ITransport
    {
    public:
        TcpTransport();
        ~TcpTransport() override;

        TcpTransport(const TcpTransport&)            = delete;
        TcpTransport& operator=(const TcpTransport&) = delete;

        // Listen on host:port and accept one incoming connection (blocking; used by headless trainers).
        Result ListenAndAccept(const std::string& host, uint16_t port);
        // Non-blocking listen + poll accept (used by interactive editors so the UI never freezes).
        Result StartListening(const std::string& host, uint16_t port);
        bool TryAccept();
        bool IsListening() const noexcept { return m_listenSocket != -1 && m_socket == -1; }
        // Connect to a listening server at host:port (C++ connects to Python server).
        Result Connect(const std::string& host, uint16_t port);

        Result Send(std::span<const uint8_t> payload) override;
        Result Receive(std::vector<uint8_t>& outPayload) override;
        bool IsConnected() const noexcept override;
        void Close() noexcept override;

    private:
        intptr_t m_socket       = -1;
        intptr_t m_listenSocket = -1;
    };

    // High-speed local Shared Memory transport (Win32 CreateFileMapping + named Events).
    class SharedMemTransport final : public ITransport
    {
    public:
        SharedMemTransport() = default;
        ~SharedMemTransport() override;

        SharedMemTransport(const SharedMemTransport&)            = delete;
        SharedMemTransport& operator=(const SharedMemTransport&) = delete;

        // Host creates the shared memory region (C++ env side); client opens it (Python side or loopback test).
        Result CreateHost(const std::string& name, size_t bufferBytes = 4u * 1024u * 1024u);
        Result OpenClient(const std::string& name, size_t bufferBytes = 4u * 1024u * 1024u);

        Result Send(std::span<const uint8_t> payload) override;
        Result Receive(std::vector<uint8_t>& outPayload) override;
        bool IsConnected() const noexcept override { return m_view != nullptr; }
        void Close() noexcept override;

    private:
        bool m_isHost          = false;
        size_t m_bufferBytes   = 0;
        void* m_mapping        = nullptr;
        void* m_view           = nullptr;
        void* m_evtHostToCli   = nullptr;
        void* m_evtCliToHost   = nullptr;
    };

    // Coordinates Handshake + batched Step/Reset/SideChannel IPC with Python trainers.
    class TrainingBridge
    {
    public:
        explicit TrainingBridge(std::unique_ptr<ITransport> transport);

        Result Handshake(EnvironmentManager& env);
        Result ExchangeStep(EnvironmentManager& env, const std::vector<AgentId>& trainingAgents);
        bool IsConnected() const noexcept { return m_transport && m_transport->IsConnected(); }
        void Close() noexcept;

    private:
        std::unique_ptr<ITransport> m_transport;
        bool m_handshaked = false;
        std::vector<uint8_t> m_txBuf;
        std::vector<uint8_t> m_rxBuf;
    };
}
