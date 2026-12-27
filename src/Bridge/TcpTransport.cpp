#include "NoxML/TrainingBridge.h"

#include <cstring>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace NoxML
{
    namespace
    {
#ifdef _WIN32
        struct WinsockInit
        {
            WinsockInit()
            {
                WSADATA wsa{};
                WSAStartup(MAKEWORD(2, 2), &wsa);
            }
            ~WinsockInit() { WSACleanup(); }
        };
        void EnsureSocketsInit()
        {
            static WinsockInit s_init;
        }
        void CloseNativeSocket(intptr_t& s) noexcept
        {
            if (s != -1)
            {
                closesocket(static_cast<SOCKET>(s));
                s = -1;
            }
        }
#else
        void EnsureSocketsInit() {}
        void CloseNativeSocket(intptr_t& s) noexcept
        {
            if (s != -1)
            {
                close(static_cast<int>(s));
                s = -1;
            }
        }
#endif

        bool SendAll(intptr_t sock, const uint8_t* data, size_t len) noexcept
        {
            size_t sent = 0;
            while (sent < len)
            {
#ifdef _WIN32
                const int n = send(static_cast<SOCKET>(sock), reinterpret_cast<const char*>(data + sent), static_cast<int>(len - sent), 0);
#else
                const ssize_t n = send(static_cast<int>(sock), data + sent, len - sent, 0);
#endif
                if (n <= 0)
                    return false;
                sent += static_cast<size_t>(n);
            }
            return true;
        }

        bool RecvAll(intptr_t sock, uint8_t* data, size_t len) noexcept
        {
            size_t got = 0;
            while (got < len)
            {
#ifdef _WIN32
                const int n = recv(static_cast<SOCKET>(sock), reinterpret_cast<char*>(data + got), static_cast<int>(len - got), 0);
#else
                const ssize_t n = recv(static_cast<int>(sock), data + got, len - got, 0);
#endif
                if (n <= 0)
                    return false;
                got += static_cast<size_t>(n);
            }
            return true;
        }

        void SetNoDelay(intptr_t sock) noexcept
        {
            const int flag = 1;
#ifdef _WIN32
            setsockopt(static_cast<SOCKET>(sock), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&flag), sizeof(flag));
#else
            setsockopt(static_cast<int>(sock), IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
#endif
        }
    }

    TcpTransport::TcpTransport()
    {
        EnsureSocketsInit();
    }

    TcpTransport::~TcpTransport()
    {
        Close();
    }

    Result TcpTransport::StartListening(const std::string& host, uint16_t port)
    {
        Close();
        EnsureSocketsInit();

#ifdef _WIN32
        SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (ls == INVALID_SOCKET)
            return Result::Fail("TcpTransport: socket() failed");
        m_listenSocket = static_cast<intptr_t>(ls);
#else
        int ls = socket(AF_INET, SOCK_STREAM, 0);
        if (ls < 0)
            return Result::Fail("TcpTransport: socket() failed");
        m_listenSocket = static_cast<intptr_t>(ls);
#endif
        const int reuse = 1;
#ifdef _WIN32
        setsockopt(static_cast<SOCKET>(m_listenSocket), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
        setsockopt(static_cast<int>(m_listenSocket), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
        {
            Close();
            return Result::Fail("TcpTransport: invalid host IP '" + host + "'");
        }

        if (bind(
#ifdef _WIN32
                static_cast<SOCKET>(m_listenSocket),
#else
                static_cast<int>(m_listenSocket),
#endif
                reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
        {
            Close();
            return Result::Fail("TcpTransport: bind() failed on port " + std::to_string(port));
        }

        if (listen(
#ifdef _WIN32
                static_cast<SOCKET>(m_listenSocket),
#else
                static_cast<int>(m_listenSocket),
#endif
                1) != 0)
        {
            Close();
            return Result::Fail("TcpTransport: listen() failed");
        }
        return Result::Ok();
    }

    bool TcpTransport::TryAccept()
    {
        if (m_listenSocket == -1 || m_socket != -1)
            return m_socket != -1;

        fd_set rfds;
        FD_ZERO(&rfds);
#ifdef _WIN32
        const SOCKET ls = static_cast<SOCKET>(m_listenSocket);
        FD_SET(ls, &rfds);
        timeval tv{ 0, 0 };
        const int ready = select(0, &rfds, nullptr, nullptr, &tv);
        if (ready <= 0)
            return false;
        SOCKET client = accept(ls, nullptr, nullptr);
        if (client == INVALID_SOCKET)
            return false;
        CloseNativeSocket(m_listenSocket);
        m_socket = static_cast<intptr_t>(client);
#else
        const int ls = static_cast<int>(m_listenSocket);
        FD_SET(ls, &rfds);
        timeval tv{ 0, 0 };
        const int ready = select(ls + 1, &rfds, nullptr, nullptr, &tv);
        if (ready <= 0)
            return false;
        int client = accept(ls, nullptr, nullptr);
        if (client < 0)
            return false;
        CloseNativeSocket(m_listenSocket);
        m_socket = static_cast<intptr_t>(client);
#endif
        SetNoDelay(m_socket);
        return true;
    }

    Result TcpTransport::ListenAndAccept(const std::string& host, uint16_t port)
    {
        if (Result res = StartListening(host, port); !res)
            return res;

#ifdef _WIN32
        SOCKET client = accept(static_cast<SOCKET>(m_listenSocket), nullptr, nullptr);
        CloseNativeSocket(m_listenSocket);
        if (client == INVALID_SOCKET)
            return Result::Fail("TcpTransport: accept() failed");
        m_socket = static_cast<intptr_t>(client);
#else
        int client = accept(static_cast<int>(m_listenSocket), nullptr, nullptr);
        CloseNativeSocket(m_listenSocket);
        if (client < 0)
            return Result::Fail("TcpTransport: accept() failed");
        m_socket = static_cast<intptr_t>(client);
#endif
        SetNoDelay(m_socket);
        return Result::Ok();
    }

    Result TcpTransport::Connect(const std::string& host, uint16_t port)
    {
        Close();
        EnsureSocketsInit();

#ifdef _WIN32
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET)
            return Result::Fail("TcpTransport: socket() failed");
        m_socket = static_cast<intptr_t>(s);
#else
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0)
            return Result::Fail("TcpTransport: socket() failed");
        m_socket = static_cast<intptr_t>(s);
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
        {
            Close();
            return Result::Fail("TcpTransport: invalid host IP '" + host + "'");
        }

        if (connect(
#ifdef _WIN32
                static_cast<SOCKET>(m_socket),
#else
                static_cast<int>(m_socket),
#endif
                reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
        {
            Close();
            return Result::Fail("TcpTransport: connect() failed to " + host + ":" + std::to_string(port));
        }

        SetNoDelay(m_socket);
        return Result::Ok();
    }

    Result TcpTransport::Send(std::span<const uint8_t> payload)
    {
        if (!IsConnected())
            return Result::Fail("TcpTransport::Send: not connected");
        const uint32_t len = static_cast<uint32_t>(payload.size());
        if (!SendAll(m_socket, reinterpret_cast<const uint8_t*>(&len), sizeof(len)))
            return Result::Fail("TcpTransport::Send: failed to write length header");
        if (len > 0 && !SendAll(m_socket, payload.data(), len))
            return Result::Fail("TcpTransport::Send: failed to write payload");
        return Result::Ok();
    }

    Result TcpTransport::Receive(std::vector<uint8_t>& outPayload)
    {
        if (!IsConnected())
            return Result::Fail("TcpTransport::Receive: not connected");
        uint32_t len = 0;
        if (!RecvAll(m_socket, reinterpret_cast<uint8_t*>(&len), sizeof(len)))
            return Result::Fail("TcpTransport::Receive: connection closed or failed reading length");
        outPayload.resize(len);
        if (len > 0 && !RecvAll(m_socket, outPayload.data(), len))
            return Result::Fail("TcpTransport::Receive: failed reading payload");
        return Result::Ok();
    }

    bool TcpTransport::IsConnected() const noexcept
    {
        return m_socket != -1;
    }

    void TcpTransport::Close() noexcept
    {
        CloseNativeSocket(m_socket);
        CloseNativeSocket(m_listenSocket);
    }
}
