/* tests/rootio/stub_rootio.cpp — rootio v2 C ABI 的纯 C++ 测试替身（不依赖 ROOT）
 *
 * 用途：runtime/helper 的协议与缓存测试需要一个可确定性控制的 rootio.so。
 * 本文件实现 ctpwa/rootio_src/rootio_abi.h 的全部导出函数（不含任何 ROOT 代码）：
 *   - 版本/诊断：可被环境变量 STUB_ROOTIO_VERSION / STUB_ROOTIO_LIBCORE /
 *     STUB_ROOTIO_CHECK_FAIL 控制；
 *   - mc 读写：rootio_write_mc_events 写一个私有二进制格式，rootio_reader_* 读回；
 *   - result：所有 write_* 以制表符分隔的文本行追加到目标文件（供测试断言参数）；
 *     path 含 "close_fail" 时 close 返回 ROOTIO_EWRITE（用于验证 helper 仍摘除句柄）；
 *   - tgen：确定性输出；可被 STUB_TGEN_GEN_FAIL 触发失败路径。
 *
 * 编译：g++ -std=c++17 -O2 -fPIC -shared -Iinclude tests/rootio/stub_rootio.cpp -o stub_rootio.so
 * 注意：生产路径永远不使用本文件；仅测试使用。
 */
#include <rootio/rootio_abi.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr size_t kErrCapDefault = 4096;

void set_err(char* err, size_t errcap, const std::string& msg)
{
    if (err == nullptr || errcap == 0) return;
    std::snprintf(err, errcap, "%s", msg.c_str());
}

void clear_err(char* err, size_t errcap)
{
    if (err != nullptr && errcap > 0) err[0] = '\0';
}

std::string env_or(const char* name, const char* fallback)
{
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    return v;
}

std::string fmt_double(double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

template <typename T>
std::string join_csv(const std::vector<T>& vals)
{
    std::string out;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += fmt_double(static_cast<double>(vals[i]));
    }
    return out;
}

std::string join_str_csv(const std::vector<std::string>& vals)
{
    std::string out;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += vals[i];
    }
    return out;
}

struct McFile {
    std::string tree_name;
    std::string tree_title;
    std::vector<std::string> branches;
    int64_t n_events = 0;
    bool has_weights = false;
    std::vector<double> momenta; /* [event][branch][4] */
    std::vector<double> weights;
};

bool write_u32(std::ostream& os, uint32_t v)
{
    unsigned char b[4] = {static_cast<unsigned char>(v & 0xFFu),
                          static_cast<unsigned char>((v >> 8) & 0xFFu),
                          static_cast<unsigned char>((v >> 16) & 0xFFu),
                          static_cast<unsigned char>((v >> 24) & 0xFFu)};
    os.write(reinterpret_cast<const char*>(b), 4);
    return static_cast<bool>(os);
}

bool read_u32(std::istream& is, uint32_t* out)
{
    unsigned char b[4];
    if (!is.read(reinterpret_cast<char*>(b), 4)) return false;
    *out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

bool write_str(std::ostream& os, const std::string& s)
{
    if (!write_u32(os, static_cast<uint32_t>(s.size()))) return false;
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
    return static_cast<bool>(os);
}

bool read_str(std::istream& is, std::string* out)
{
    uint32_t n = 0;
    if (!read_u32(is, &n) || n > (1u << 24)) return false;
    out->resize(n);
    if (n > 0 && !is.read(&(*out)[0], static_cast<std::streamsize>(n))) return false;
    return true;
}

bool write_mc_file(const std::string& path, const McFile& f, std::string* err)
{
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os.is_open()) {
        *err = "stub: cannot open '" + path + "' for writing: " + std::strerror(errno);
        return false;
    }
    const char magic[8] = {'S', 'T', 'U', 'B', 'I', 'O', '1', '\0'};
    os.write(magic, 8);
    const bool ok = write_u32(os, static_cast<uint32_t>(f.branches.size())) &&
                    write_u32(os, static_cast<uint32_t>(f.n_events)) &&
                    write_u32(os, f.has_weights ? 1u : 0u) &&
                    write_str(os, f.tree_name) && write_str(os, f.tree_title);
    if (ok) {
        for (const auto& b : f.branches) {
            if (!write_str(os, b)) break;
        }
    }
    if (ok && !f.momenta.empty()) {
        os.write(reinterpret_cast<const char*>(f.momenta.data()),
                 static_cast<std::streamsize>(f.momenta.size() * sizeof(double)));
    }
    if (ok && f.has_weights && !f.weights.empty()) {
        os.write(reinterpret_cast<const char*>(f.weights.data()),
                 static_cast<std::streamsize>(f.weights.size() * sizeof(double)));
    }
    if (!os.good()) {
        *err = "stub: write failed for '" + path + "'";
        return false;
    }
    os.flush();
    return true;
}

bool read_mc_file(const std::string& path, McFile* f, std::string* err)
{
    std::ifstream is(path, std::ios::binary);
    if (!is.is_open()) {
        *err = "stub: cannot open '" + path + "' for reading: " + std::strerror(errno);
        return false;
    }
    char magic[8] = {0};
    if (!is.read(magic, 8) || std::memcmp(magic, "STUBIO1", 7) != 0) {
        *err = "stub: '" + path + "' is not a stub mc file";
        return false;
    }
    uint32_t nb = 0, ne = 0, hw = 0;
    if (!read_u32(is, &nb) || !read_u32(is, &ne) || !read_u32(is, &hw) ||
        !read_str(is, &f->tree_name) || !read_str(is, &f->tree_title) || nb > (1u << 20) ||
        ne > (1u << 24)) {
        *err = "stub: malformed mc header in '" + path + "'";
        return false;
    }
    f->n_events = static_cast<int64_t>(ne);
    f->has_weights = hw != 0;
    f->branches.resize(nb);
    for (uint32_t i = 0; i < nb; ++i) {
        if (!read_str(is, &f->branches[i])) {
            *err = "stub: malformed branch table in '" + path + "'";
            return false;
        }
    }
    const size_t mom_n = static_cast<size_t>(nb) * static_cast<size_t>(ne) * 4u;
    f->momenta.resize(mom_n);
    if (mom_n > 0 &&
        !is.read(reinterpret_cast<char*>(f->momenta.data()),
                 static_cast<std::streamsize>(mom_n * sizeof(double)))) {
        *err = "stub: truncated momenta in '" + path + "'";
        return false;
    }
    if (f->has_weights) {
        f->weights.resize(ne);
        if (ne > 0 && !is.read(reinterpret_cast<char*>(f->weights.data()),
                               static_cast<std::streamsize>(ne * sizeof(double)))) {
            *err = "stub: truncated weights in '" + path + "'";
            return false;
        }
    }
    return true;
}

}  // namespace

struct rootio_reader {
    McFile mc;
};

struct rootio_result {
    std::string path;
    std::string mode;
    std::ofstream out;
    bool closed = false;
};

struct rootio_tgen {
    double mother_mass = 0.0;
    std::vector<double> daughter_masses;
    uint64_t seed = 0;
    int last_swapped = 0;
    int last_restored = 0;
    uint64_t restore_count = 0;
};

extern "C" {

const char* rootio_abi_version(void)
{
    return ROOTIO_ABI_VERSION;
}

int rootio_abi_major(void)
{
    return ROOTIO_ABI_MAJOR;
}

const char* rootio_root_build_version(void)
{
    static const std::string v = env_or("STUB_ROOTIO_VERSION", "6.40.02");
    return v.c_str();
}

const char* rootio_runtime_root_version(void)
{
    static const std::string v = env_or("STUB_ROOTIO_VERSION", "6.40.02");
    return v.c_str();
}

int rootio_runtime_libcore_path(char* out, size_t cap, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (out == nullptr || cap == 0) {
        set_err(err, errcap, "stub: output buffer is null or zero-sized");
        return ROOTIO_EINVAL;
    }
    const std::string p = env_or("STUB_ROOTIO_LIBCORE", "/stub/lib/libCore.so");
    if (p.size() + 1 > cap) {
        set_err(err, errcap, "stub: output buffer too small");
        return ROOTIO_EINVAL;
    }
    std::memcpy(out, p.c_str(), p.size() + 1);
    return ROOTIO_OK;
}

int rootio_check(char* err, size_t errcap)
{
    clear_err(err, errcap);
    const char* fail = std::getenv("STUB_ROOTIO_CHECK_FAIL");
    if (fail != nullptr && *fail != '\0') {
        set_err(err, errcap, std::string("stub: rootio_check forced failure (") + fail + ")");
        return ROOTIO_ERUNTIME;
    }
    return ROOTIO_OK;
}

int rootio_reader_open(const char* path, const char* tree, rootio_reader** out,
                       char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (out == nullptr) {
        set_err(err, errcap, "stub: out is null");
        return ROOTIO_EINVAL;
    }
    *out = nullptr;
    if (path == nullptr || *path == '\0') {
        set_err(err, errcap, "stub: path is empty");
        return ROOTIO_EINVAL;
    }
    auto* r = new rootio_reader();
    std::string e;
    if (!read_mc_file(path, &r->mc, &e)) {
        delete r;
        set_err(err, errcap, e);
        return ROOTIO_ENOTFOUND;
    }
    if (tree != nullptr && *tree != '\0' && r->mc.tree_name != tree) {
        const std::string want = tree;
        const std::string have = r->mc.tree_name;
        delete r;
        set_err(err, errcap, "stub: tree '" + want + "' not found (have '" + have + "')");
        return ROOTIO_ENOTFOUND;
    }
    *out = r;
    return ROOTIO_OK;
}

int rootio_reader_entries(rootio_reader* r, int64_t* out_entries, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (r == nullptr || out_entries == nullptr) {
        set_err(err, errcap, "stub: reader handle or out_entries is null");
        return ROOTIO_EINVAL;
    }
    *out_entries = r->mc.n_events;
    return ROOTIO_OK;
}

int rootio_reader_read_tlv_block(rootio_reader* r, const char* const* branches, int n_branches,
                                 int64_t offset, int64_t count, double* out,
                                 char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (r == nullptr || out == nullptr || n_branches < 0 || offset < 0 || count < 0) {
        set_err(err, errcap, "stub: invalid read_tlv_block arguments");
        return ROOTIO_EINVAL;
    }
    if (offset + count > r->mc.n_events) {
        set_err(err, errcap, "stub: read_tlv_block range out of bounds");
        return ROOTIO_EINVAL;
    }
    std::vector<int> idx(static_cast<size_t>(n_branches), -1);
    for (int b = 0; b < n_branches; ++b) {
        if (branches == nullptr || branches[b] == nullptr || *branches[b] == '\0') {
            set_err(err, errcap, "stub: branch name is null/empty");
            return ROOTIO_EINVAL;
        }
        const std::string name = branches[b];
        if (name == "bad") {
            set_err(err, errcap, "stub: branch 'bad' is not a TLorentzVector");
            return ROOTIO_ETYPE;
        }
        for (size_t i = 0; i < r->mc.branches.size(); ++i) {
            if (r->mc.branches[i] == name) {
                idx[static_cast<size_t>(b)] = static_cast<int>(i);
                break;
            }
        }
        if (idx[static_cast<size_t>(b)] < 0) {
            set_err(err, errcap, "stub: branch '" + name + "' not found");
            return ROOTIO_ENOTFOUND;
        }
    }
    const int64_t n_stored = static_cast<int64_t>(r->mc.branches.size());
    for (int64_t i = 0; i < count; ++i) {
        for (int b = 0; b < n_branches; ++b) {
            const int64_t src_b = idx[static_cast<size_t>(b)];
            const size_t src = (static_cast<size_t>(offset + i) * static_cast<size_t>(n_stored) +
                                static_cast<size_t>(src_b)) * 4u;
            const size_t dst = (static_cast<size_t>(i) * static_cast<size_t>(n_branches) +
                                static_cast<size_t>(b)) * 4u;
            for (int k = 0; k < 4; ++k) out[dst + static_cast<size_t>(k)] = r->mc.momenta[src + static_cast<size_t>(k)];
        }
    }
    return ROOTIO_OK;
}

int rootio_reader_read_double(rootio_reader* r, const char* branch, int64_t offset,
                              int64_t count, double* out, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (r == nullptr || branch == nullptr || out == nullptr || offset < 0 || count < 0) {
        set_err(err, errcap, "stub: invalid read_double arguments");
        return ROOTIO_EINVAL;
    }
    if (offset + count > r->mc.n_events) {
        set_err(err, errcap, "stub: read_double range out of bounds");
        return ROOTIO_EINVAL;
    }
    const std::string name = branch;
    if (name == "bad") {
        set_err(err, errcap, "stub: branch 'bad' is not numeric");
        return ROOTIO_ETYPE;
    }
    if (name != "weight" || !r->mc.has_weights) {
        set_err(err, errcap, "stub: double branch '" + name + "' not found");
        return ROOTIO_ENOTFOUND;
    }
    for (int64_t i = 0; i < count; ++i) out[i] = r->mc.weights[static_cast<size_t>(offset + i)];
    return ROOTIO_OK;
}

void rootio_reader_close(rootio_reader** r)
{
    if (r == nullptr || *r == nullptr) return;
    delete *r;
    *r = nullptr;
}

int rootio_write_mc_events(const char* path, const char* tree_name, const char* tree_title,
                           const char* const* branches, int n_branches, int64_t n_events,
                           const double* momenta, const double* weights,
                           char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (path == nullptr || *path == '\0' || tree_name == nullptr || n_branches < 0 ||
        n_events < 0) {
        set_err(err, errcap, "stub: invalid write_mc_events arguments");
        return ROOTIO_EINVAL;
    }
    McFile f;
    f.tree_name = tree_name;
    f.tree_title = tree_title != nullptr ? tree_title : "";
    f.n_events = n_events;
    f.has_weights = weights != nullptr;
    f.branches.reserve(static_cast<size_t>(n_branches));
    for (int i = 0; i < n_branches; ++i) {
        if (branches == nullptr || branches[i] == nullptr) {
            set_err(err, errcap, "stub: null branch name");
            return ROOTIO_EINVAL;
        }
        f.branches.emplace_back(branches[i]);
    }
    const size_t mom_n = static_cast<size_t>(n_branches) * static_cast<size_t>(n_events) * 4u;
    if (mom_n > 0) {
        if (momenta == nullptr) {
            set_err(err, errcap, "stub: momenta is null");
            return ROOTIO_EINVAL;
        }
        f.momenta.assign(momenta, momenta + mom_n);
    }
    if (weights != nullptr && n_events > 0) {
        f.weights.assign(weights, weights + n_events);
    }
    std::string e;
    if (!write_mc_file(path, f, &e)) {
        set_err(err, errcap, e);
        return ROOTIO_EWRITE;
    }
    return ROOTIO_OK;
}

int rootio_result_open(const char* path, const char* mode, rootio_result** out,
                       char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (out == nullptr) {
        set_err(err, errcap, "stub: out is null");
        return ROOTIO_EINVAL;
    }
    *out = nullptr;
    if (path == nullptr || *path == '\0') {
        set_err(err, errcap, "stub: path is empty");
        return ROOTIO_EINVAL;
    }
    const std::string m = mode != nullptr ? mode : "";
    if (!m.empty() && m != "RECREATE" && m != "UPDATE") {
        set_err(err, errcap, "stub: unsupported mode '" + m + "'");
        return ROOTIO_EINVAL;
    }
    const bool update = (m == "UPDATE");
    if (update) {
        std::ifstream probe(path);
        if (!probe.good()) {
            set_err(err, errcap, "stub: UPDATE requires existing file: " + std::string(path));
            return ROOTIO_ENOTFOUND;
        }
    }
    auto* f = new rootio_result();
    f->path = path;
    f->mode = m.empty() ? "RECREATE" : m;
    f->out.open(path, update ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
    if (!f->out.is_open()) {
        const std::string e = std::string("stub: cannot open result file '") + path + "': " +
                              std::strerror(errno);
        delete f;
        set_err(err, errcap, e);
        return ROOTIO_EWRITE;
    }
    *out = f;
    return ROOTIO_OK;
}

int rootio_result_close(rootio_result** f, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || *f == nullptr) return ROOTIO_OK;
    rootio_result* h = *f;
    const bool close_fail = h->path.find("close_fail") != std::string::npos;
    h->out.flush();
    const bool good = h->out.good();
    h->out.close();
    delete h;
    *f = nullptr;
    if (close_fail) {
        set_err(err, errcap, "stub: simulated close failure (path contains close_fail)");
        return ROOTIO_EWRITE;
    }
    if (!good) {
        set_err(err, errcap, "stub: flush failed on result close");
        return ROOTIO_EWRITE;
    }
    return ROOTIO_OK;
}

int rootio_result_write_legends(rootio_result* f, const char* const* legends, int n_legends,
                                char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || n_legends < 0) {
        set_err(err, errcap, "stub: invalid write_legends arguments");
        return ROOTIO_EINVAL;
    }
    std::vector<std::string> v;
    for (int i = 0; i < n_legends; ++i) {
        if (legends == nullptr || legends[i] == nullptr) {
            set_err(err, errcap, "stub: null legend");
            return ROOTIO_EINVAL;
        }
        v.emplace_back(legends[i]);
    }
    f->out << "legends\t" << n_legends;
    for (const auto& s : v) f->out << "\t" << s;
    f->out << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_saved_weight(rootio_result* f, const rootio_saved_weight* sw,
                                     char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || sw == nullptr) {
        set_err(err, errcap, "stub: null result handle or saved_weight");
        return ROOTIO_EINVAL;
    }
    if (sw->struct_size < sizeof(rootio_saved_weight)) {
        set_err(err, errcap, "stub: saved_weight.struct_size too small");
        return ROOTIO_EINVAL;
    }
    if (sw->flags != 0) {
        set_err(err, errcap, "stub: saved_weight.flags must be 0");
        return ROOTIO_EINVAL;
    }
    if (sw->n_events < 0 || sw->n_partials < 0 || sw->n_pairs < 0 || sw->n_mom < 0) {
        set_err(err, errcap, "stub: negative count in saved_weight");
        return ROOTIO_EINVAL;
    }
    std::vector<double> total, partials, pairs, momenta;
    std::vector<std::string> pnames, prnames, mnames;
    if (sw->n_events > 0 && sw->total_weight == nullptr) {
        set_err(err, errcap, "stub: total_weight is null");
        return ROOTIO_EINVAL;
    }
    if (sw->n_events > 0) total.assign(sw->total_weight, sw->total_weight + sw->n_events);
    if (sw->n_partials > 0) {
        if (sw->partial_branch_names == nullptr || sw->partials == nullptr) {
            set_err(err, errcap, "stub: partial names/values null");
            return ROOTIO_EINVAL;
        }
        for (int i = 0; i < sw->n_partials; ++i) {
            if (sw->partial_branch_names[i] == nullptr) {
                set_err(err, errcap, "stub: null partial branch name");
                return ROOTIO_EINVAL;
            }
            pnames.emplace_back(sw->partial_branch_names[i]);
        }
        partials.assign(sw->partials, sw->partials + static_cast<size_t>(sw->n_partials) * static_cast<size_t>(sw->n_events));
    }
    if (sw->n_pairs > 0) {
        if (sw->pair_branch_names == nullptr || sw->pair_weights == nullptr) {
            set_err(err, errcap, "stub: pair names/values null");
            return ROOTIO_EINVAL;
        }
        for (int i = 0; i < sw->n_pairs; ++i) {
            if (sw->pair_branch_names[i] == nullptr) {
                set_err(err, errcap, "stub: null pair branch name");
                return ROOTIO_EINVAL;
            }
            prnames.emplace_back(sw->pair_branch_names[i]);
        }
        pairs.assign(sw->pair_weights, sw->pair_weights + static_cast<size_t>(sw->n_pairs) * static_cast<size_t>(sw->n_events));
    }
    if (sw->n_mom > 0) {
        if (sw->mom_names == nullptr || sw->momenta == nullptr) {
            set_err(err, errcap, "stub: mom names/values null");
            return ROOTIO_EINVAL;
        }
        for (int i = 0; i < sw->n_mom; ++i) {
            if (sw->mom_names[i] == nullptr) {
                set_err(err, errcap, "stub: null mom name");
                return ROOTIO_EINVAL;
            }
            mnames.emplace_back(sw->mom_names[i]);
        }
        const size_t n = static_cast<size_t>(sw->n_mom) * static_cast<size_t>(sw->n_events) * 4u;
        momenta.assign(sw->momenta, sw->momenta + n);
    }
    f->out << "saved_weight\t" << (sw->tree_title ? sw->tree_title : "") << "\t" << sw->n_events
           << "\t" << sw->n_partials << "\t" << sw->n_pairs << "\t" << sw->n_mom << "\t"
           << join_csv(total) << "\t" << join_csv(partials) << "\t" << join_csv(pairs) << "\t"
           << join_str_csv(pnames) << "\t" << join_str_csv(prnames) << "\t"
           << join_str_csv(mnames) << "\t" << join_csv(momenta) << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_axis_labels(rootio_result* f, const char* dir, const char* xlabel,
                                    const char* ylabel, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || dir == nullptr || xlabel == nullptr || ylabel == nullptr) {
        set_err(err, errcap, "stub: null argument in write_axis_labels");
        return ROOTIO_EINVAL;
    }
    f->out << "axis_labels\t" << dir << "\t" << xlabel << "\t" << ylabel << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_hist1(rootio_result* f, const char* dir, const char* name, int nbins,
                              double lo, double hi, const double* contents,
                              char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || dir == nullptr || name == nullptr || nbins < 0 ||
        (nbins > 0 && contents == nullptr)) {
        set_err(err, errcap, "stub: invalid write_hist1 arguments");
        return ROOTIO_EINVAL;
    }
    std::vector<double> c;
    if (nbins > 0) c.assign(contents, contents + nbins);
    f->out << "hist1\t" << dir << "\t" << name << "\t" << nbins << "\t" << fmt_double(lo) << "\t"
           << fmt_double(hi) << "\t" << join_csv(c) << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_hist2(rootio_result* f, const char* dir, const char* name, int nx,
                              double lox, double hix, int ny, double loy, double hiy,
                              const double* contents_y_fast, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || dir == nullptr || name == nullptr || nx < 0 || ny < 0 ||
        (nx * ny > 0 && contents_y_fast == nullptr)) {
        set_err(err, errcap, "stub: invalid write_hist2 arguments");
        return ROOTIO_EINVAL;
    }
    const size_t n = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    std::vector<double> c;
    if (n > 0) c.assign(contents_y_fast, contents_y_fast + n);
    f->out << "hist2\t" << dir << "\t" << name << "\t" << nx << "\t" << fmt_double(lox) << "\t"
           << fmt_double(hix) << "\t" << ny << "\t" << fmt_double(loy) << "\t" << fmt_double(hiy)
           << "\t" << join_csv(c) << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_matrix(rootio_result* f, const char* name, int n,
                               const double* values_row_major, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || name == nullptr || n < 0 || (n > 0 && values_row_major == nullptr)) {
        set_err(err, errcap, "stub: invalid write_matrix arguments");
        return ROOTIO_EINVAL;
    }
    std::vector<double> vals;
    if (n > 0) vals.assign(values_row_major, values_row_major + static_cast<size_t>(n) * static_cast<size_t>(n));
    f->out << "matrix\t" << name << "\t" << n << "\t" << join_csv(vals) << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_result_write_integrals(rootio_result* f, double N_rec, double W_rec, double N_gen,
                                  double W_gen, int n_partials, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (f == nullptr || n_partials < 0) {
        set_err(err, errcap, "stub: invalid write_integrals arguments");
        return ROOTIO_EINVAL;
    }
    f->out << "integrals\t" << fmt_double(N_rec) << "\t" << fmt_double(W_rec) << "\t"
           << fmt_double(N_gen) << "\t" << fmt_double(W_gen) << "\t" << n_partials << "\n";
    return f->out.good() ? ROOTIO_OK : ROOTIO_EWRITE;
}

int rootio_tgen_create(double mother_mass, const double* daughter_masses, int n_daughters,
                       uint64_t seed, rootio_tgen** out, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (out == nullptr) {
        set_err(err, errcap, "stub: out is null");
        return ROOTIO_EINVAL;
    }
    *out = nullptr;
    if (n_daughters < 2) {
        set_err(err, errcap, "stub: TGenPhaseSpace requires at least 2 daughters");
        return ROOTIO_EINVAL;
    }
    if (n_daughters > ROOTIO_MAX_FINAL_STATES) {
        set_err(err, errcap, "stub: TGenPhaseSpace supports at most 18 daughters");
        return ROOTIO_EINVAL;
    }
    if (daughter_masses == nullptr || mother_mass <= 0.0) {
        set_err(err, errcap, "stub: invalid tgen masses");
        return ROOTIO_EINVAL;
    }
    auto* h = new rootio_tgen();
    h->mother_mass = mother_mass;
    h->daughter_masses.assign(daughter_masses, daughter_masses + n_daughters);
    h->seed = seed;
    *out = h;
    return ROOTIO_OK;
}

int rootio_tgen_set_seed(rootio_tgen* h, uint64_t seed, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (h == nullptr) {
        set_err(err, errcap, "stub: tgen handle is null");
        return ROOTIO_EINVAL;
    }
    h->seed = seed;
    return ROOTIO_OK;
}

int rootio_tgen_weight_max(rootio_tgen* h, double* out_max, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (h == nullptr || out_max == nullptr) {
        set_err(err, errcap, "stub: null tgen handle or out_max");
        return ROOTIO_EINVAL;
    }
    *out_max = 1.25;
    return ROOTIO_OK;
}

int rootio_tgen_generate(rootio_tgen* h, int64_t n_events, double* out_momenta,
                         double* out_base_weights, int64_t* out_trials,
                         char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (h == nullptr || n_events < 0 || out_trials == nullptr ||
        (n_events > 0 && (out_momenta == nullptr || out_base_weights == nullptr))) {
        set_err(err, errcap, "stub: invalid tgen_generate arguments");
        return ROOTIO_EINVAL;
    }
    const int nf = static_cast<int>(h->daughter_masses.size());
    h->last_swapped = 1;
    h->last_restored = 1;
    h->restore_count += 1;
    const char* fail = std::getenv("STUB_TGEN_GEN_FAIL");
    if (fail != nullptr && *fail != '\0') {
        h->last_swapped = 2;
        h->last_restored = 3;
        set_err(err, errcap, "stub: simulated tgen_generate failure");
        return ROOTIO_ERUNTIME;
    }
    for (int64_t e = 0; e < n_events; ++e) {
        for (int d = 0; d < nf; ++d) {
            const size_t base = (static_cast<size_t>(e) * static_cast<size_t>(nf) +
                                 static_cast<size_t>(d)) * 4u;
            const double s = static_cast<double>(e + 1) + 0.1 * static_cast<double>(d);
            out_momenta[base + 0] = h->mother_mass / static_cast<double>(nf) + 0.001 * s;
            out_momenta[base + 1] = 0.1 * s;
            out_momenta[base + 2] = -0.05 * s;
            out_momenta[base + 3] = 0.01 * s;
        }
        out_base_weights[e] = 0.5 + 0.01 * static_cast<double>(e) +
                              0.001 * static_cast<double>(h->seed % 997);
    }
    *out_trials = n_events > 0 ? (n_events * 2 + static_cast<int64_t>(h->seed % 3)) : 0;
    return ROOTIO_OK;
}

int rootio_tgen_diagnostics(const rootio_tgen* h, int* last_swapped, int* last_restored,
                            uint64_t* restore_count, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (h == nullptr || last_swapped == nullptr || last_restored == nullptr ||
        restore_count == nullptr) {
        set_err(err, errcap, "stub: null argument in tgen_diagnostics");
        return ROOTIO_EINVAL;
    }
    *last_swapped = h->last_swapped;
    *last_restored = h->last_restored;
    *restore_count = h->restore_count;
    return ROOTIO_OK;
}

void rootio_tgen_destroy(rootio_tgen** h)
{
    if (h == nullptr || *h == nullptr) return;
    delete *h;
    *h = nullptr;
}

}  // extern "C"
