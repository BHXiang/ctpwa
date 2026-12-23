/* include/rootio/RootIOProtocol.h — rootio helper 二进制 RPC 协议（header-only）
 *
 * 被两个 TU 共用：
 *   * src/rootio/helper_main.cpp        （常驻 helper：监听/接管 fd，服务请求）
 *   * src/rootio/RootIOBackendHelper.cpp（主进程 facade：连接/接管 fd，发请求）
 *
 * 设计（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §7.4）：
 *   - 独立于 Python/pybind/msgpack，只用 POSIX socket + 标准库；
 *   - 32 字节定长小端 header：
 *       magic(4) protocol_version(2) msg_type(2) flags(4)
 *       payload_len(8) request_id(8) reserved(4)
 *   - payload 为显式逐字段编码（整个 payload 可经多帧分块传输：
 *       flags bit1 (kFlagMore) 表示后面还有同 request_id/msg_type 的帧）；
 *   - 响应 payload 统一以 i32 rc + str err 开头，rc != 0 时后面没有业务字段；
 *   - 接收端在分配前校验 magic / protocol_version / msg_type / payload_len 上限，
 *     不按不可信长度分配内存。
 *
 * 注意：本文件不得引入 Python / pybind / ROOT 头，纯 C++17 + POSIX。
 */
#ifndef CTPWA_ROOTIO_PROTOCOL_H
#define CTPWA_ROOTIO_PROTOCOL_H

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace ctpwa::rootio::proto {

constexpr uint32_t kMagic = 0x524F494F;  // "ROIO" little-endian bytes: 4F 49 4F 52
constexpr uint16_t kProtocolVersion = 1;
constexpr size_t kHeaderSize = 32;
constexpr uint32_t kFlagError = 0x1u;
constexpr uint32_t kFlagMore = 0x2u;

constexpr uint64_t kDefaultMaxFrameBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDefaultChunkBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDefaultMaxTotalBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;

/* 超时（秒）。读/write 批 120s，build/check 300s，可由 launcher/config 覆盖。 */
constexpr int kDefaultIoTimeoutSec = 120;
constexpr int kBuildTimeoutSec = 300;

enum MsgType : uint16_t {
    kHello = 1,
    kCheck = 2,
    kReaderOpen = 3,
    kReaderEntries = 4,
    kReaderReadTlv = 5,
    kReaderReadDouble = 6,
    kReaderClose = 7,
    kResultOpen = 8,
    kResultWriteLegends = 9,
    kResultWriteSavedWeight = 10,
    kResultWriteAxisLabels = 11,
    kResultWriteHist1 = 12,
    kResultWriteHist2 = 13,
    kResultWriteMatrix = 14,
    kResultWriteIntegrals = 15,
    kResultClose = 16,
    kWriteMc = 17,
    kTgenCreate = 18,
    kTgenSetSeed = 19,
    kTgenWeightMax = 20,
    kTgenGenerate = 21,
    kTgenDiagnostics = 22,
    kTgenDestroy = 23,
    kShutdown = 24,
};

inline bool valid_msg_type(uint16_t t) noexcept
{
    return t >= kHello && t <= kShutdown;
}

struct Header {
    uint32_t magic = kMagic;
    uint16_t protocol_version = kProtocolVersion;
    uint16_t msg_type = 0;
    uint32_t flags = 0;
    uint64_t payload_len = 0;
    uint64_t request_id = 0;
    uint32_t reserved = 0;
};

class ProtocolError : public std::runtime_error {
public:
    explicit ProtocolError(const std::string& what) : std::runtime_error(what) {}
};

namespace detail {

inline void put_u16(uint8_t* p, uint16_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}
inline void put_u32(uint8_t* p, uint32_t v) noexcept
{
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
inline void put_u64(uint8_t* p, uint64_t v) noexcept
{
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
inline uint16_t get_u16(const uint8_t* p) noexcept
{
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t get_u32(const uint8_t* p) noexcept
{
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
inline uint64_t get_u64(const uint8_t* p) noexcept
{
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

}  // namespace detail

inline void encode_header(const Header& h, uint8_t out[kHeaderSize]) noexcept
{
    detail::put_u32(out + 0, h.magic);
    detail::put_u16(out + 4, h.protocol_version);
    detail::put_u16(out + 6, h.msg_type);
    detail::put_u32(out + 8, h.flags);
    detail::put_u64(out + 12, h.payload_len);
    detail::put_u64(out + 20, h.request_id);
    detail::put_u32(out + 28, h.reserved);
}

inline Header decode_header(const uint8_t in[kHeaderSize])
{
    Header h;
    h.magic = detail::get_u32(in + 0);
    h.protocol_version = detail::get_u16(in + 4);
    h.msg_type = detail::get_u16(in + 6);
    h.flags = detail::get_u32(in + 8);
    h.payload_len = detail::get_u64(in + 12);
    h.request_id = detail::get_u64(in + 20);
    h.reserved = detail::get_u32(in + 28);
    return h;
}

/* ---- socket 读写（带超时；EINTR 重试；MSG_NOSIGNAL 避免 SIGPIPE） ---- */

inline bool wait_fd(int fd, short events, double timeout_sec, std::string* err)
{
    if (timeout_sec < 0) {
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = events;
        for (;;) {
            int rc = ::poll(&pfd, 1, -1);
            if (rc > 0) return true;
            if (rc < 0 && errno == EINTR) continue;
            if (err) *err = std::string("poll failed: ") + std::strerror(errno);
            return false;
        }
    }
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(timeout_sec));
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            if (err) *err = "socket timeout";
            return false;
        }
        const auto remain_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = events;
        int rc = ::poll(&pfd, 1, static_cast<int>(remain_ms > 0 ? remain_ms : 1));
        if (rc > 0) return true;
        if (rc == 0) {
            if (err) *err = "socket timeout";
            return false;
        }
        if (errno == EINTR) continue;
        if (err) *err = std::string("poll failed: ") + std::strerror(errno);
        return false;
    }
}

inline bool send_all(int fd, const void* data, size_t len, double timeout_sec,
                     std::string* err)
{
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;
#endif
        const ssize_t n = ::send(fd, p + sent, len - sent, flags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd(fd, POLLOUT, timeout_sec, err)) return false;
            continue;
        }
        if (err) {
            *err = (n == 0) ? std::string("send returned 0")
                            : (std::string("send failed: ") + std::strerror(errno));
        }
        return false;
    }
    return true;
}

inline bool recv_exact(int fd, void* data, size_t len, double timeout_sec,
                       std::string* err)
{
    auto* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd(fd, POLLIN, timeout_sec, err)) return false;
            continue;
        }
        if (n == 0) {
            if (err) *err = "connection closed by peer";
            return false;
        }
        if (err) *err = std::string("recv failed: ") + std::strerror(errno);
        return false;
    }
    return true;
}

/* 发送一条逻辑消息：按 chunk_bytes 自动分成多个帧（每帧 payload_len <= max_frame_bytes）。
 * flags 中的 kFlagMore 由函数管理；kFlagError 等其余位在每一帧保留（接收端 OR）。 */
inline bool send_message(int fd, uint16_t msg_type, uint32_t flags, uint64_t request_id,
                         const std::vector<uint8_t>& payload, double timeout_sec,
                         std::string* err, size_t chunk_bytes = kDefaultChunkBytes,
                         uint64_t max_frame_bytes = kDefaultMaxFrameBytes)
{
    if (!valid_msg_type(msg_type)) {
        if (err) *err = "invalid msg_type";
        return false;
    }
    if (chunk_bytes == 0) chunk_bytes = kDefaultChunkBytes;
    if (chunk_bytes > max_frame_bytes) chunk_bytes = static_cast<size_t>(max_frame_bytes);
    const size_t total = payload.size();
    const uint32_t base_flags = flags & ~kFlagMore;
    size_t offset = 0;
    bool first = true;
    do {
        const size_t remain = total - offset;
        const size_t n = (total == 0) ? 0 : (remain > chunk_bytes ? chunk_bytes : remain);
        const bool more = (offset + n) < total;
        Header h;
        h.magic = kMagic;
        h.protocol_version = kProtocolVersion;
        h.msg_type = msg_type;
        h.flags = base_flags | (more ? kFlagMore : 0u);
        h.payload_len = static_cast<uint64_t>(n);
        h.request_id = request_id;
        h.reserved = 0;
        uint8_t hdr[kHeaderSize];
        encode_header(h, hdr);
        if (!send_all(fd, hdr, kHeaderSize, timeout_sec, err)) return false;
        if (n > 0 && !send_all(fd, payload.data() + offset, n, timeout_sec, err)) return false;
        offset += n;
        first = false;
    } while (offset < total);
    (void)first;
    return true;
}

/* 接收一条逻辑消息（自动重组分块）；out_flags 为各帧 flags 的 OR。 */
inline bool recv_message(int fd, uint16_t* out_msg_type, uint32_t* out_flags,
                         uint64_t* out_request_id, std::vector<uint8_t>* out_payload,
                         double timeout_sec, std::string* err,
                         uint64_t max_frame_bytes = kDefaultMaxFrameBytes,
                         uint64_t max_total_bytes = kDefaultMaxTotalBytes)
{
    if (out_payload) out_payload->clear();
    uint64_t total = 0;
    uint16_t msg_type = 0;
    uint64_t request_id = 0;
    uint32_t flags = 0;
    bool have_first = false;
    for (;;) {
        uint8_t hdr[kHeaderSize];
        if (!recv_exact(fd, hdr, kHeaderSize, timeout_sec, err)) return false;
        Header h = decode_header(hdr);
        if (h.magic != kMagic) {
            if (err) *err = "bad protocol magic";
            return false;
        }
        if (h.protocol_version != kProtocolVersion) {
            if (err) {
                *err = "unsupported protocol_version " +
                       std::to_string(h.protocol_version);
            }
            return false;
        }
        if (!valid_msg_type(h.msg_type)) {
            if (err) *err = "invalid msg_type " + std::to_string(h.msg_type);
            return false;
        }
        if (h.reserved != 0) {
            if (err) *err = "non-zero reserved header field";
            return false;
        }
        if (h.payload_len > max_frame_bytes) {
            if (err) {
                *err = "frame payload_len " + std::to_string(h.payload_len) +
                       " exceeds max_frame_bytes " + std::to_string(max_frame_bytes);
            }
            return false;
        }
        if (!have_first) {
            have_first = true;
            msg_type = h.msg_type;
            request_id = h.request_id;
        } else {
            if (h.msg_type != msg_type || h.request_id != request_id) {
                if (err) *err = "chunked frame metadata mismatch";
                return false;
            }
        }
        flags |= h.flags;
        if (h.payload_len > max_total_bytes ||
            total > max_total_bytes - h.payload_len) {
            if (err) *err = "total message payload exceeds max_total_bytes";
            return false;
        }
        if (h.payload_len > 0) {
            const size_t old = out_payload ? out_payload->size() : 0;
            if (out_payload) out_payload->resize(old + static_cast<size_t>(h.payload_len));
            if (!recv_exact(fd, out_payload->data() + old,
                            static_cast<size_t>(h.payload_len), timeout_sec, err)) {
                return false;
            }
        }
        total += h.payload_len;
        if ((h.flags & kFlagMore) == 0) break;
    }
    if (out_msg_type) *out_msg_type = msg_type;
    if (out_flags) *out_flags = flags;
    if (out_request_id) *out_request_id = request_id;
    return true;
}

/* ---- payload 编解码 ---- */

class PayloadWriter {
public:
    void u8(uint8_t v) { buf_.push_back(v); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u32(uint32_t v)
    {
        uint8_t b[4];
        detail::put_u32(b, v);
        buf_.insert(buf_.end(), b, b + 4);
    }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void u64(uint64_t v)
    {
        uint8_t b[8];
        detail::put_u64(b, v);
        buf_.insert(buf_.end(), b, b + 8);
    }
    void f64(double v)
    {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
    }
    void str(std::string_view s)
    {
        u32(static_cast<uint32_t>(s.size()));
        buf_.insert(buf_.end(), reinterpret_cast<const uint8_t*>(s.data()),
                    reinterpret_cast<const uint8_t*>(s.data()) + s.size());
    }
    void str_list(const std::vector<std::string>& v)
    {
        u32(static_cast<uint32_t>(v.size()));
        for (const auto& s : v) str(s);
    }
    void f64_list(const double* data, uint64_t n)
    {
        u64(n);
        if (n == 0) return;
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        const auto* p = reinterpret_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + bytes);
    }
    void i64_list(const int64_t* data, uint64_t n)
    {
        u64(n);
        if (n == 0) return;
        const size_t bytes = static_cast<size_t>(n) * sizeof(int64_t);
        const auto* p = reinterpret_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + bytes);
    }
    void raw(const void* data, size_t n)
    {
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + n);
    }
    const std::vector<uint8_t>& bytes() const { return buf_; }
    std::vector<uint8_t>& mutable_bytes() { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

class PayloadReader {
public:
    explicit PayloadReader(const std::vector<uint8_t>& data)
        : data_(data.data()), size_(data.size()) {}
    PayloadReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    size_t remaining() const noexcept { return size_ - pos_; }
    bool empty() const noexcept { return pos_ >= size_; }

    uint8_t u8()
    {
        need(1);
        return data_[pos_++];
    }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    uint32_t u32()
    {
        need(4);
        const uint32_t v = detail::get_u32(data_ + pos_);
        pos_ += 4;
        return v;
    }
    int64_t i64() { return static_cast<int64_t>(u64()); }
    uint64_t u64()
    {
        need(8);
        const uint64_t v = detail::get_u64(data_ + pos_);
        pos_ += 8;
        return v;
    }
    double f64()
    {
        const uint64_t bits = u64();
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::string str()
    {
        const uint32_t n = u32();
        need(n);
        std::string s(reinterpret_cast<const char*>(data_ + pos_), n);
        pos_ += n;
        return s;
    }
    std::vector<std::string> str_list()
    {
        const uint32_t n = u32();
        if (n > (1u << 20)) throw ProtocolError("string list too large");
        std::vector<std::string> out;
        out.reserve(n);
        for (uint32_t i = 0; i < n; ++i) out.push_back(str());
        return out;
    }
    std::vector<double> f64_list()
    {
        const uint64_t n = u64();
        if (n > (size_ - pos_) / sizeof(double)) {
            throw ProtocolError("f64 list exceeds payload size");
        }
        std::vector<double> out(static_cast<size_t>(n));
        if (n > 0) {
            std::memcpy(out.data(), data_ + pos_, static_cast<size_t>(n) * sizeof(double));
            pos_ += static_cast<size_t>(n) * sizeof(double);
        }
        return out;
    }
    std::vector<int64_t> i64_list()
    {
        const uint64_t n = u64();
        if (n > (size_ - pos_) / sizeof(int64_t)) {
            throw ProtocolError("i64 list exceeds payload size");
        }
        std::vector<int64_t> out(static_cast<size_t>(n));
        if (n > 0) {
            std::memcpy(out.data(), data_ + pos_, static_cast<size_t>(n) * sizeof(int64_t));
            pos_ += static_cast<size_t>(n) * sizeof(int64_t);
        }
        return out;
    }
    void read_doubles(double* out, uint64_t n)
    {
        const uint64_t bytes = n * sizeof(double);
        if (bytes > size_ - pos_) throw ProtocolError("f64 array exceeds payload size");
        if (n > 0) {
            std::memcpy(out, data_ + pos_, static_cast<size_t>(bytes));
            pos_ += static_cast<size_t>(bytes);
        }
    }
    void skip(size_t n)
    {
        need(n);
        pos_ += n;
    }

private:
    void need(size_t n) const
    {
        if (n > size_ - pos_) throw ProtocolError("payload truncated");
    }
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

/* 统一响应头：i32 rc + str err。 */
struct ResponseHead {
    int32_t rc = 0;
    std::string err;
};

inline void write_response_head(PayloadWriter& w, int32_t rc, const std::string& err)
{
    w.i32(rc);
    w.str(err);
}

inline ResponseHead read_response_head(PayloadReader& r)
{
    ResponseHead h;
    h.rc = r.i32();
    h.err = r.str();
    return h;
}

}  // namespace ctpwa::rootio::proto

#endif  // CTPWA_ROOTIO_PROTOCOL_H
