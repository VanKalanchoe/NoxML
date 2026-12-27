#include "NoxML/TrainingBridge.h"

#include <cstring>

#ifdef _WIN32
#include <windows.h>
#endif

namespace NoxML
{
    namespace
    {
        // Shared memory layout:
        // [0..3]   uint32_t payloadSize (Host -> Client)
        // [4..7]   uint32_t payloadSize (Client -> Host)
        // [8 .. half)       Host -> Client buffer
        // [half .. total)   Client -> Host buffer
        constexpr size_t kHeaderBytes = 8;
    }

    SharedMemTransport::~SharedMemTransport()
    {
        Close();
    }

    Result SharedMemTransport::CreateHost(const std::string& name, size_t bufferBytes)
    {
        Close();
#ifdef _WIN32
        if (bufferBytes < 1024)
            bufferBytes = 1024;
        m_bufferBytes = bufferBytes;
        m_isHost      = true;

        const std::string shmName = "Local\\NoxML_SHM_" + name;
        const std::string evtH2C  = "Local\\NoxML_H2C_" + name;
        const std::string evtC2H  = "Local\\NoxML_C2H_" + name;

        const DWORD sizeHi = static_cast<DWORD>((bufferBytes >> 32) & 0xFFFFFFFFull);
        const DWORD sizeLo = static_cast<DWORD>(bufferBytes & 0xFFFFFFFFull);
        m_mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, sizeHi, sizeLo, shmName.c_str());
        if (!m_mapping)
            return Result::Fail("SharedMemTransport: CreateFileMappingA failed");

        m_view = MapViewOfFile(m_mapping, FILE_MAP_ALL_ACCESS, 0, 0, bufferBytes);
        if (!m_view)
        {
            Close();
            return Result::Fail("SharedMemTransport: MapViewOfFile failed");
        }
        std::memset(m_view, 0, kHeaderBytes);

        m_evtHostToCli = CreateEventA(nullptr, FALSE, FALSE, evtH2C.c_str());
        m_evtCliToHost = CreateEventA(nullptr, FALSE, FALSE, evtC2H.c_str());
        if (!m_evtHostToCli || !m_evtCliToHost)
        {
            Close();
            return Result::Fail("SharedMemTransport: CreateEventA failed");
        }
        return Result::Ok();
#else
        (void)name;
        (void)bufferBytes;
        return Result::Fail("SharedMemTransport: POSIX shm backend not yet implemented (use TcpTransport)");
#endif
    }

    Result SharedMemTransport::OpenClient(const std::string& name, size_t bufferBytes)
    {
        Close();
#ifdef _WIN32
        m_bufferBytes = bufferBytes;
        m_isHost      = false;

        const std::string shmName = "Local\\NoxML_SHM_" + name;
        const std::string evtH2C  = "Local\\NoxML_H2C_" + name;
        const std::string evtC2H  = "Local\\NoxML_C2H_" + name;

        m_mapping = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, shmName.c_str());
        if (!m_mapping)
            return Result::Fail("SharedMemTransport: OpenFileMappingA failed for '" + name + "'");

        m_view = MapViewOfFile(m_mapping, FILE_MAP_ALL_ACCESS, 0, 0, bufferBytes);
        if (!m_view)
        {
            Close();
            return Result::Fail("SharedMemTransport: MapViewOfFile failed");
        }

        m_evtHostToCli = OpenEventA(EVENT_ALL_ACCESS, FALSE, evtH2C.c_str());
        m_evtCliToHost = OpenEventA(EVENT_ALL_ACCESS, FALSE, evtC2H.c_str());
        if (!m_evtHostToCli || !m_evtCliToHost)
        {
            Close();
            return Result::Fail("SharedMemTransport: OpenEventA failed");
        }
        return Result::Ok();
#else
        (void)name;
        (void)bufferBytes;
        return Result::Fail("SharedMemTransport: POSIX shm backend not yet implemented (use TcpTransport)");
#endif
    }

    Result SharedMemTransport::Send(std::span<const uint8_t> payload)
    {
#ifdef _WIN32
        if (!m_view)
            return Result::Fail("SharedMemTransport::Send: not connected");
        const size_t slotCap = (m_bufferBytes - kHeaderBytes) / 2;
        if (payload.size() > slotCap)
            return Result::Fail("SharedMemTransport::Send: payload exceeds shared memory slot capacity");

        auto* base     = static_cast<uint8_t*>(m_view);
        const uint32_t len = static_cast<uint32_t>(payload.size());
        if (m_isHost)
        {
            std::memcpy(base + 0, &len, sizeof(len));
            if (len > 0)
                std::memcpy(base + kHeaderBytes, payload.data(), len);
            SetEvent(m_evtHostToCli);
        }
        else
        {
            std::memcpy(base + 4, &len, sizeof(len));
            if (len > 0)
                std::memcpy(base + kHeaderBytes + slotCap, payload.data(), len);
            SetEvent(m_evtCliToHost);
        }
        return Result::Ok();
#else
        (void)payload;
        return Result::Fail("SharedMemTransport::Send: unsupported platform");
#endif
    }

    Result SharedMemTransport::Receive(std::vector<uint8_t>& outPayload)
    {
#ifdef _WIN32
        if (!m_view)
            return Result::Fail("SharedMemTransport::Receive: not connected");

        HANDLE waitEvt = m_isHost ? m_evtCliToHost : m_evtHostToCli;
        if (WaitForSingleObject(waitEvt, 30000) != WAIT_OBJECT_0)
            return Result::Fail("SharedMemTransport::Receive: timed out waiting for peer");

        const size_t slotCap = (m_bufferBytes - kHeaderBytes) / 2;
        const auto* base     = static_cast<const uint8_t*>(m_view);
        uint32_t len         = 0;
        if (m_isHost)
        {
            std::memcpy(&len, base + 4, sizeof(len));
            if (len > slotCap)
                return Result::Fail("SharedMemTransport::Receive: corrupted length");
            outPayload.resize(len);
            if (len > 0)
                std::memcpy(outPayload.data(), base + kHeaderBytes + slotCap, len);
        }
        else
        {
            std::memcpy(&len, base + 0, sizeof(len));
            if (len > slotCap)
                return Result::Fail("SharedMemTransport::Receive: corrupted length");
            outPayload.resize(len);
            if (len > 0)
                std::memcpy(outPayload.data(), base + kHeaderBytes, len);
        }
        return Result::Ok();
#else
        (void)outPayload;
        return Result::Fail("SharedMemTransport::Receive: unsupported platform");
#endif
    }

    void SharedMemTransport::Close() noexcept
    {
#ifdef _WIN32
        if (m_view) { UnmapViewOfFile(m_view); m_view = nullptr; }
        if (m_mapping) { CloseHandle(m_mapping); m_mapping = nullptr; }
        if (m_evtHostToCli) { CloseHandle(m_evtHostToCli); m_evtHostToCli = nullptr; }
        if (m_evtCliToHost) { CloseHandle(m_evtCliToHost); m_evtCliToHost = nullptr; }
#endif
    }
}
