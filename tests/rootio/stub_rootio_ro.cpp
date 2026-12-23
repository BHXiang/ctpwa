/* tests/rootio/stub_rootio_ro.cpp — ROOT 版 rootio v2 ABI 测试替身（仅测试用）
 *
 * 用途：在真正的 `ctpwa/rootio_src/rootio.cpp` 尚未就绪或需要独立对照时，
 * 让 ctpwa/rootio_runtime.py 的 --ensure / 暖缓存自检 / 真实环境探针 / helper 联调
 * 能对着一个**真的链接 ROOT、真的写读 TTree** 的 v2 ABI .so 运行。
 *
 * 仅实现 runtime 自检与 helper 联调需要的 mc/reader 路径；result/tgen 符号存在但返回
 * ROOTIO_ERUNTIME（生产路径永远使用 ctpwa/rootio_src/rootio.cpp，不用本文件）。
 *
 * 编译：
 *   g++ -O2 -fPIC -shared -Iinclude tests/rootio/stub_rootio_ro.cpp \
 *       $(root-config --cflags) -L$(root-config --libdir) \
 *       -lCore -lRIO -lTree -lHist -lMatrix -lPhysics -lMathCore -ldl \
 *       -Wl,-z,defs -Wl,--disable-new-dtags,-rpath,$(root-config --libdir) \
 *       -o stub_rootio_ro.so
 */
#include <rootio/rootio_abi.h>

#include <TError.h>
#include <TFile.h>
#include <TLeaf.h>
#include <TROOT.h>
#include <TTree.h>
#include <TLorentzVector.h>
#include <RVersion.h>

#include <dlfcn.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void clear_err(char* err, size_t errcap)
{
    if (err != nullptr && errcap > 0) err[0] = '\0';
}

void set_err(char* err, size_t errcap, const std::string& msg)
{
    if (err != nullptr && errcap > 0) std::snprintf(err, errcap, "%s", msg.c_str());
}

std::string str_or_empty(const char* s) { return s != nullptr ? std::string(s) : std::string(); }

}  // namespace

struct rootio_reader {
    std::unique_ptr<TFile> file;
    TTree* tree = nullptr;
    std::vector<std::unique_ptr<TLorentzVector>> lv_storage;
};

struct rootio_result {};

struct rootio_tgen {};

extern "C" {

const char* rootio_abi_version(void) { return ROOTIO_ABI_VERSION; }
int rootio_abi_major(void) { return ROOTIO_ABI_MAJOR; }

const char* rootio_root_build_version(void) { return ROOT_RELEASE; }

const char* rootio_runtime_root_version(void)
{
    const char* v = gROOT->GetVersion();
    return v != nullptr ? v : "unknown";
}

int rootio_runtime_libcore_path(char* out, size_t cap, char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        using RootErrorFn = void (*)(const char*, const char*, ...);
        RootErrorFn sym_addr = &Error;
        Dl_info info;
        std::memset(&info, 0, sizeof(info));
        if (::dladdr(reinterpret_cast<const void*>(sym_addr), &info) == 0 ||
            info.dli_fname == nullptr) {
            throw std::runtime_error("dladdr on TError::Error failed");
        }
        const std::string p = info.dli_fname;
        if (out == nullptr || cap == 0) throw std::runtime_error("output buffer is null/zero");
        if (p.size() + 1 > cap) throw std::runtime_error("output buffer too small");
        std::memcpy(out, p.c_str(), p.size() + 1);
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_ERUNTIME;
    }
}

int rootio_check(char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        const char* v = gROOT->GetVersion();
        if (v == nullptr || *v == '\0') {
            set_err(err, errcap, "TROOT initialized but GetVersion() is empty");
            return ROOTIO_ERUNTIME;
        }
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_ERUNTIME;
    } catch (...) {
        set_err(err, errcap, "unknown exception in rootio_check");
        return ROOTIO_ERUNTIME;
    }
}

int rootio_reader_open(const char* path, const char* tree, rootio_reader** out,
                       char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        if (out == nullptr) throw std::runtime_error("out is null");
        *out = nullptr;
        if (path == nullptr || *path == '\0') throw std::runtime_error("path is empty");
        auto r = std::make_unique<rootio_reader>();
        r->file.reset(TFile::Open(path, "READ"));
        if (!r->file || r->file->IsZombie()) {
            set_err(err, errcap, std::string("cannot open file: ") + path);
            return ROOTIO_EIO;
        }
        if (tree == nullptr || *tree == '\0') {
            set_err(err, errcap, "tree name is empty");
            return ROOTIO_ENOTFOUND;
        }
        r->tree = dynamic_cast<TTree*>(r->file->Get(tree));
        if (r->tree == nullptr) {
            set_err(err, errcap, std::string("tree not found: ") + tree);
            return ROOTIO_ENOTFOUND;
        }
        *out = r.release();
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_ERUNTIME;
    } catch (...) {
        set_err(err, errcap, "unknown exception in rootio_reader_open");
        return ROOTIO_ERUNTIME;
    }
}

int rootio_reader_entries(rootio_reader* r, int64_t* out_entries, char* err, size_t errcap)
{
    clear_err(err, errcap);
    if (r == nullptr || out_entries == nullptr) {
        set_err(err, errcap, "reader handle or out_entries is null");
        return ROOTIO_EINVAL;
    }
    *out_entries = static_cast<int64_t>(r->tree->GetEntries());
    return ROOTIO_OK;
}

int rootio_reader_read_tlv_block(rootio_reader* r, const char* const* branches, int n_branches,
                                 int64_t offset, int64_t count, double* out,
                                 char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        if (r == nullptr || n_branches < 0 || offset < 0 || count < 0 ||
            (count > 0 && (out == nullptr || branches == nullptr))) {
            throw std::runtime_error("invalid read_tlv_block arguments");
        }
        const int64_t entries = static_cast<int64_t>(r->tree->GetEntries());
        if (offset > entries || count > entries - offset) {
            throw std::runtime_error("requested event range out of bounds");
        }
        r->tree->SetBranchStatus("*", 0);
        std::vector<TLorentzVector*> ptrs(static_cast<size_t>(n_branches), nullptr);
        for (int b = 0; b < n_branches; ++b) {
            if (branches[b] == nullptr || *branches[b] == '\0') {
                throw std::runtime_error("branch name is null/empty");
            }
            if (r->tree->GetBranch(branches[b]) == nullptr) {
                set_err(err, errcap, std::string("branch not found: ") + branches[b]);
                return ROOTIO_ENOTFOUND;
            }
            r->tree->SetBranchStatus(branches[b], 1);
            r->tree->SetBranchAddress(branches[b], &ptrs[static_cast<size_t>(b)]);
        }
        for (int64_t i = 0; i < count; ++i) {
            if (r->tree->GetEntry(offset + i) <= 0) {
                throw std::runtime_error("GetEntry failed at " + std::to_string(offset + i));
            }
            for (int b = 0; b < n_branches; ++b) {
                TLorentzVector* lv = ptrs[static_cast<size_t>(b)];
                if (lv == nullptr) throw std::runtime_error("null TLorentzVector after GetEntry");
                const size_t dst = (static_cast<size_t>(i) * static_cast<size_t>(n_branches) +
                                    static_cast<size_t>(b)) * 4u;
                out[dst + 0] = lv->E();
                out[dst + 1] = lv->Px();
                out[dst + 2] = lv->Py();
                out[dst + 3] = lv->Pz();
            }
        }
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_EINVAL;
    } catch (...) {
        set_err(err, errcap, "unknown exception in rootio_reader_read_tlv_block");
        return ROOTIO_ERUNTIME;
    }
}

int rootio_reader_read_double(rootio_reader* r, const char* branch, int64_t offset,
                              int64_t count, double* out, char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        if (r == nullptr || branch == nullptr || *branch == '\0' || offset < 0 || count < 0 ||
            (count > 0 && out == nullptr)) {
            throw std::runtime_error("invalid read_double arguments");
        }
        const int64_t entries = static_cast<int64_t>(r->tree->GetEntries());
        if (offset > entries || count > entries - offset) {
            throw std::runtime_error("requested event range out of bounds");
        }
        TBranch* br = r->tree->GetBranch(branch);
        if (br == nullptr) {
            set_err(err, errcap, std::string("branch not found: ") + branch);
            return ROOTIO_ENOTFOUND;
        }
        TLeaf* leaf = br->GetLeaf(branch);
        if (leaf == nullptr) leaf = br->GetLeaf(br->GetName());
        if (leaf == nullptr) {
            set_err(err, errcap, std::string("cannot get leaf for branch: ") + branch);
            return ROOTIO_ETYPE;
        }
        r->tree->SetBranchStatus("*", 0);
        r->tree->SetBranchStatus(branch, 1);
        for (int64_t i = 0; i < count; ++i) {
            if (r->tree->GetEntry(offset + i) <= 0) {
                throw std::runtime_error("GetEntry failed at " + std::to_string(offset + i));
            }
            out[i] = leaf->GetValue();
        }
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_EINVAL;
    } catch (...) {
        set_err(err, errcap, "unknown exception in rootio_reader_read_double");
        return ROOTIO_ERUNTIME;
    }
}

void rootio_reader_close(rootio_reader** r)
{
    if (r == nullptr || *r == nullptr) return;
    (*r)->tree = nullptr;
    (*r)->file.reset();
    delete *r;
    *r = nullptr;
}

int rootio_write_mc_events(const char* path, const char* tree_name, const char* tree_title,
                           const char* const* branches, int n_branches, int64_t n_events,
                           const double* momenta, const double* weights,
                           char* err, size_t errcap)
{
    clear_err(err, errcap);
    try {
        if (path == nullptr || *path == '\0' || tree_name == nullptr || *tree_name == '\0') {
            throw std::runtime_error("path/tree_name is empty");
        }
        if (n_branches < 0 || n_events < 0) throw std::runtime_error("negative n_branches/n_events");
        if (n_events > 0 && n_branches > 0 && momenta == nullptr) {
            throw std::runtime_error("momenta is null");
        }
        if (weights != nullptr && n_events > 0 && n_branches == 0) {
            // 允许仅写 weight？保持简单：仍需 branches 非空
        }
        std::vector<std::string> names;
        for (int i = 0; i < n_branches; ++i) {
            if (branches == nullptr || branches[i] == nullptr || *branches[i] == '\0') {
                throw std::runtime_error("branch name is null/empty");
            }
            names.emplace_back(branches[i]);
        }
        TFile f(path, "RECREATE");
        if (f.IsZombie()) {
            set_err(err, errcap, std::string("cannot create file: ") + path);
            return ROOTIO_EWRITE;
        }
        TTree t(tree_name, tree_title != nullptr ? tree_title : "");
        std::vector<TLorentzVector> lvs(static_cast<size_t>(n_branches));
        for (int b = 0; b < n_branches; ++b) {
            t.Branch(names[static_cast<size_t>(b)].c_str(), "TLorentzVector",
                     &lvs[static_cast<size_t>(b)]);
        }
        double weight = 0.0;
        if (weights != nullptr) t.Branch("weight", &weight, "weight/D");
        for (int64_t e = 0; e < n_events; ++e) {
            for (int b = 0; b < n_branches; ++b) {
                const size_t src = (static_cast<size_t>(e) * static_cast<size_t>(n_branches) +
                                    static_cast<size_t>(b)) * 4u;
                lvs[static_cast<size_t>(b)].SetPxPyPzE(momenta[src + 1], momenta[src + 2],
                                                       momenta[src + 3], momenta[src + 0]);
            }
            if (weights != nullptr) weight = weights[e];
            t.Fill();
        }
        t.Write();
        f.Close();
        if (!f.IsZombie() && f.GetSize() == 0) {
            // 某些 ROOT 版本 Close 后 GetSize 可能为 0；以文件存在性为准
        }
        return ROOTIO_OK;
    } catch (const std::exception& e) {
        set_err(err, errcap, e.what());
        return ROOTIO_ERUNTIME;
    } catch (...) {
        set_err(err, errcap, "unknown exception in rootio_write_mc_events");
        return ROOTIO_ERUNTIME;
    }
}

/* ---- result / tgen：仅提供符号占位（runtime 自检/helper 联调不需要） ---- */

int rootio_result_open(const char*, const char*, rootio_result**, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: rootio_result_open not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_close(rootio_result**, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: rootio_result_close not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_legends(rootio_result*, const char* const*, int, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_saved_weight(rootio_result*, const rootio_saved_weight*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_axis_labels(rootio_result*, const char*, const char*, const char*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_hist1(rootio_result*, const char*, const char*, int, double, double,
                              const double*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_hist2(rootio_result*, const char*, const char*, int, double, double,
                              int, double, double, const double*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_matrix(rootio_result*, const char*, int, const double*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_result_write_integrals(rootio_result*, double, double, double, double, int, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: result writer not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_tgen_create(double, const double*, int, uint64_t, rootio_tgen**, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: tgen not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_tgen_set_seed(rootio_tgen*, uint64_t, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: tgen not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_tgen_weight_max(rootio_tgen*, double*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: tgen not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_tgen_generate(rootio_tgen*, int64_t, double*, double*, int64_t*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: tgen not implemented");
    return ROOTIO_ERUNTIME;
}
int rootio_tgen_diagnostics(const rootio_tgen*, int*, int*, uint64_t*, char* err, size_t errcap)
{
    set_err(err, errcap, "stub_rootio_ro: tgen not implemented");
    return ROOTIO_ERUNTIME;
}
void rootio_tgen_destroy(rootio_tgen** h)
{
    if (h != nullptr) *h = nullptr;
}

}  // extern "C"
