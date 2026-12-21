#include "maya/core/glm_helper_link.hpp"

#include <cstdio>
#include <mutex>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace maya::core::hlink {
namespace {
std::mutex g_mu;
std::vector<Block> g_blocks;

#ifdef __linux__
void* map_fd(const char* name, size_t bytes, Handle& out_h) {
    // (no MFD_CLOEXEC: the helper program inherits it.  Sealing allowed and the file a whole number of pages: an AMD
    // helper seals it against shrinking and imports its pages as buffers - see maya-glm-helper)
    int fd = memfd_create(name, MFD_ALLOW_SEALING);
    if (fd < 0) {
        out_h = kInvalidHandle;
        return nullptr;
    }
    const size_t file_bytes = (bytes + 4095) & ~(size_t) 4095;
    if (ftruncate(fd, (off_t) file_bytes) != 0 || fallocate(fd, 0, 0, (off_t) file_bytes) != 0) {
        ::close(fd);
        out_h = kInvalidHandle;
        return nullptr;
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (p == MAP_FAILED) {
        ::close(fd);
        out_h = kInvalidHandle;
        return nullptr;
    }
    madvise(p, bytes, MADV_HUGEPAGE);   // (honoured where shmem_enabled allows it)
    out_h = (Handle) fd;
    return p;
}
#endif

#ifdef _WIN32
void* map_section(size_t bytes, Handle& out_h) {
    if (bytes == 0) {
        out_h = kInvalidHandle;
        return nullptr;
    }
    // Page-align the section size: MapViewOfFile maps whole pages, and an anonymous section must be backed in full.
    const size_t file_bytes = (bytes + 4095) & ~(size_t) 4095;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;   // (the helper program inherits the section handle)
    HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, &sa, PAGE_READWRITE, (DWORD) (file_bytes >> 32),
                                  (DWORD) (file_bytes & 0xffffffffu), nullptr);
    if (h == nullptr) {
        out_h = kInvalidHandle;
        return nullptr;
    }
    void* p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, file_bytes);
    if (p == nullptr) {
        CloseHandle(h);
        out_h = kInvalidHandle;
        return nullptr;
    }
    out_h = (Handle) (uintptr_t) h;
    return p;
}
#endif
}  // namespace

void* shared_alloc(size_t bytes) {
#if defined(__linux__) || defined(_WIN32)
    Handle h = kInvalidHandle;
#ifdef __linux__
    void* p = map_fd("maya-glm-tier", bytes, h);
#else
    void* p = map_section(bytes, h);
#endif
    if (p == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    g_blocks.push_back({p, bytes, h});
#ifdef __linux__
    std::fprintf(stderr, "glm helper link: RAM tier block %.2f GB in shared memory (fd %lld)\n",
                 bytes / 1073741824.0, (long long) h);
#else
    std::fprintf(stderr, "glm helper link: RAM tier block %.2f GB in shared memory (handle %llu)\n",
                 bytes / 1073741824.0, (unsigned long long) (uintptr_t) h);
#endif
    return p;
#else
    (void) bytes;
    return nullptr;
#endif
}

void shared_free(void* p) {
    if (p == nullptr) return;
    Block b{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (size_t i = 0; i < g_blocks.size(); ++i) {
            if (g_blocks[i].base == p) {
                b = g_blocks[i];
                g_blocks.erase(g_blocks.begin() + (std::ptrdiff_t) i);
                found = true;
                break;
            }
        }
    }
    if (!found) return;
#ifdef _WIN32
    UnmapViewOfFile(p);
    if (b.fd != kInvalidHandle) CloseHandle((HANDLE) (uintptr_t) b.fd);
#elif defined(__linux__)
    munmap(p, b.bytes);
    if (b.fd != kInvalidHandle) ::close((int) b.fd);
#else
    (void) b;
#endif
}

void unmap_handle(void* p, size_t bytes, Handle h) {
#ifdef _WIN32
    (void) bytes;
    if (p != nullptr) UnmapViewOfFile(p);
    if (h != kInvalidHandle) CloseHandle((HANDLE) (uintptr_t) h);
#elif defined(__linux__)
    if (p != nullptr) munmap(p, bytes);
    if (h != kInvalidHandle) ::close((int) h);
#else
    (void) p;
    (void) bytes;
    (void) h;
#endif
}

const std::vector<Block>& blocks() { return g_blocks; }

bool in_shared(const void* p, size_t bytes) {
    for (const auto& b : g_blocks) {
        const uintptr_t off = (uintptr_t) p - (uintptr_t) b.base;
        if ((uintptr_t) p >= (uintptr_t) b.base && off <= b.bytes && bytes <= b.bytes - off) return true;
    }
    return false;
}

void* xchg_alloc(size_t bytes, Handle& fd) {
#if defined(__linux__) || defined(_WIN32)
#ifdef __linux__
    return map_fd("maya-glm-xchg", bytes, fd);
#else
    return map_section(bytes, fd);
#endif
#else
    (void) bytes;
    fd = kInvalidHandle;
    return nullptr;
#endif
}

Ctl* ctl_alloc(Handle& fd) {
#if defined(__linux__) || defined(_WIN32)
#ifdef __linux__
    void* p = map_fd("maya-glm-link", sizeof(Ctl), fd);
#else
    void* p = map_section(sizeof(Ctl), fd);
#endif
    if (p == nullptr) return nullptr;
    std::memset(p, 0, sizeof(Ctl));
    Ctl* c = (Ctl*) p;
    c->magic = kMagic;
    c->ready.store(0u, std::memory_order_relaxed);
    return c;
#else
    fd = kInvalidHandle;
    return nullptr;
#endif
}

namespace {
struct View { uintptr_t host; size_t bytes; uint8_t* dev; };
std::vector<View> g_views;
}  // namespace

void add_device_view(const void* host, size_t bytes, void* dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_views.push_back({(uintptr_t) host, bytes, (uint8_t*) dev});
}

void* device_view(const void* p) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (const auto& v : g_views)
        if ((uintptr_t) p >= v.host && (uintptr_t) p - v.host < v.bytes) return v.dev + ((uintptr_t) p - v.host);
    return nullptr;
}

}  // namespace maya::core::hlink
