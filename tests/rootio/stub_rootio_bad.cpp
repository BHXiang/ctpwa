/* tests/rootio/stub_rootio_bad.cpp — 可配置故障的 rootio v2 ABI 测试替身（仅测试用）
 *
 * 用于负向测试：helper 启动期 ABI/版本/rootio_check 拒绝、--probe-run 负信号退出、
 * self-check 版本不匹配等。行为由环境变量 STUB_BAD_MODE 控制：
 *   abort          : rootio_check() 直接 std::abort()（模拟 ROOT Fatal -> SIGABRT）
 *   check_fail     : rootio_check() 返回 ROOTIO_ERUNTIME + 错误文本
 *   wrong_major    : abi_major=3 / abi_version="rootio-abi/3.0"
 *   wrong_version  : build/runtime 版本 = STUB_BAD_VERSION（默认 "6.40.99"）
 *   默认           : abi 2 / 版本 STUB_BAD_VERSION 或 "6.40.02" / check 0
 *
 * 编译：g++ -std=c++17 -O2 -fPIC -shared -Iinclude tests/rootio/stub_rootio_bad.cpp -o stub_rootio_bad.so
 */
#include <rootio/rootio_abi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

std::string env_or(const char* name, const char* fallback)
{
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : std::string(fallback);
}

std::string mode() { return env_or("STUB_BAD_MODE", ""); }

void set_err(char* err, size_t cap, const std::string& msg)
{
    if (err != nullptr && cap > 0) std::snprintf(err, cap, "%s", msg.c_str());
}

void clear_err(char* err, size_t cap)
{
    if (err != nullptr && cap > 0) err[0] = '\0';
}

int not_impl(char* err, size_t cap, const char* what)
{
    set_err(err, cap, std::string("stub_rootio_bad: ") + what + " not implemented");
    return ROOTIO_ERUNTIME;
}

}  // namespace

struct rootio_reader {};
struct rootio_result {};
struct rootio_tgen {};

extern "C" {

const char* rootio_abi_version(void)
{
    return mode() == "wrong_major" ? "rootio-abi/3.0" : ROOTIO_ABI_VERSION;
}

int rootio_abi_major(void)
{
    return mode() == "wrong_major" ? 3 : ROOTIO_ABI_MAJOR;
}

const char* rootio_root_build_version(void)
{
    static const std::string v = env_or("STUB_BAD_VERSION", "6.40.02");
    return v.c_str();
}

const char* rootio_runtime_root_version(void)
{
    static const std::string v = env_or("STUB_BAD_VERSION", "6.40.02");
    return v.c_str();
}

int rootio_runtime_libcore_path(char* out, size_t cap, char* err, size_t errcap)
{
    clear_err(err, errcap);
    const std::string p = env_or("STUB_BAD_LIBCORE", "/stub/lib/libCore.so");
    if (out == nullptr || cap == 0) {
        set_err(err, errcap, "stub_bad: null output buffer");
        return ROOTIO_EINVAL;
    }
    if (p.size() + 1 > cap) {
        set_err(err, errcap, "stub_bad: output buffer too small");
        return ROOTIO_EINVAL;
    }
    std::memcpy(out, p.c_str(), p.size() + 1);
    return ROOTIO_OK;
}

int rootio_check(char* err, size_t errcap)
{
    clear_err(err, errcap);
    const std::string m = mode();
    if (m == "abort") {
        std::fprintf(stderr, "stub_rootio_bad: rootio_check simulating ROOT Fatal abort()\n");
        std::fflush(stderr);
        std::abort();
    }
    if (m == "check_fail") {
        set_err(err, errcap, "stub_bad: simulated rootio_check failure");
        return ROOTIO_ERUNTIME;
    }
    return ROOTIO_OK;
}

int rootio_reader_open(const char*, const char*, rootio_reader** out, char* err, size_t cap)
{
    if (out) *out = nullptr;
    return not_impl(err, cap, "reader_open");
}
int rootio_reader_entries(rootio_reader*, int64_t*, char* err, size_t cap)
{
    return not_impl(err, cap, "reader_entries");
}
int rootio_reader_read_tlv_block(rootio_reader*, const char* const*, int, int64_t, int64_t,
                                 double*, char* err, size_t cap)
{
    return not_impl(err, cap, "reader_read_tlv_block");
}
int rootio_reader_read_double(rootio_reader*, const char*, int64_t, int64_t, double*, char* err, size_t cap)
{
    return not_impl(err, cap, "reader_read_double");
}
void rootio_reader_close(rootio_reader** r)
{
    if (r) *r = nullptr;
}
int rootio_write_mc_events(const char*, const char*, const char*, const char* const*, int, int64_t,
                           const double*, const double*, char* err, size_t cap)
{
    return not_impl(err, cap, "write_mc_events");
}
int rootio_result_open(const char*, const char*, rootio_result** out, char* err, size_t cap)
{
    if (out) *out = nullptr;
    return not_impl(err, cap, "result_open");
}
int rootio_result_close(rootio_result** f, char* err, size_t cap)
{
    if (f) *f = nullptr;
    return not_impl(err, cap, "result_close");
}
int rootio_result_write_legends(rootio_result*, const char* const*, int, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_legends");
}
int rootio_result_write_saved_weight(rootio_result*, const rootio_saved_weight*, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_saved_weight");
}
int rootio_result_write_axis_labels(rootio_result*, const char*, const char*, const char*, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_axis_labels");
}
int rootio_result_write_hist1(rootio_result*, const char*, const char*, int, double, double,
                              const double*, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_hist1");
}
int rootio_result_write_hist2(rootio_result*, const char*, const char*, int, double, double,
                              int, double, double, const double*, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_hist2");
}
int rootio_result_write_matrix(rootio_result*, const char*, int, const double*, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_matrix");
}
int rootio_result_write_integrals(rootio_result*, double, double, double, double, int, char* err, size_t cap)
{
    return not_impl(err, cap, "result_write_integrals");
}
int rootio_tgen_create(double, const double*, int, uint64_t, rootio_tgen** out, char* err, size_t cap)
{
    if (out) *out = nullptr;
    return not_impl(err, cap, "tgen_create");
}
int rootio_tgen_set_seed(rootio_tgen*, uint64_t, char* err, size_t cap)
{
    return not_impl(err, cap, "tgen_set_seed");
}
int rootio_tgen_weight_max(rootio_tgen*, double*, char* err, size_t cap)
{
    return not_impl(err, cap, "tgen_weight_max");
}
int rootio_tgen_generate(rootio_tgen*, int64_t, double*, double*, int64_t*, char* err, size_t cap)
{
    return not_impl(err, cap, "tgen_generate");
}
int rootio_tgen_diagnostics(const rootio_tgen*, int*, int*, uint64_t*, char* err, size_t cap)
{
    return not_impl(err, cap, "tgen_diagnostics");
}
void rootio_tgen_destroy(rootio_tgen** h)
{
    if (h) *h = nullptr;
}

}  // extern "C"
