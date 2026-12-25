// ctpwa/rootio_src/rootio.cpp — rootio v2 C ABI implementation
//
// ABI: ctpwa/rootio_src/rootio_abi.h (ROOTIO_ABI_VERSION "rootio-abi/2.0",
//      ROOTIO_ABI_MAJOR 2).  Design: doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §5.
//
// Design summary
// --------------
//  * Only the extern "C" functions declared in rootio_abi.h are exported from
//    the resulting shared object; all helpers/types are hidden (internal
//    linkage or hidden visibility).  Nothing C++/STL/ROOT crosses the ABI.
//  * Every extern "C" entry point catches all exceptions; errors are reported
//    as a negative rootio error code plus a NUL-terminated message in the
//    caller's err buffer (truncated if necessary, never required to be set).
//  * A process-wide std::recursive_mutex serializes all entry points because
//    ROOT globals (gROOT/gDirectory/Cling/gRandom) are not thread safe.
//  * Handles are opaque; *_close/*_destroy take T** and are idempotent
//    (NULL/*p == NULL safe), always set *p = NULL and deep-free even if a
//    flush/close reports an error.
//  * Write errors: ROOT reports disk/quota failures through its global error
//    handler and by returning <= 0 from Fill/Write (and setting
//    TFile::kWriteError), not through C++ exceptions.  Every result write,
//    result open/close and write_mc_events call runs under an RAII
//    ErrorCapture that temporarily takes over ROOT's error handler, counts
//    kError/kSysError and above plus their messages, and restores the previous
//    handler on scope exit.  Result handles accumulate captured errors so a
//    later rootio_result_close() still reports ROOTIO_EWRITE; the close call
//    additionally captures flush/close failures.
//  * gDirectory is explicitly saved/restored around every result write and
//    every operation that creates a TFile/TTree, and objects are always
//    created after an explicit cd to the file root or target directory.
//  * TGenPhaseSpace replication: seed 0 maps to 0x9E3779B97F4A7C15ULL
//    (effective low 32 bits 0x7F4A7C15, matching TGenPhaseSpaceSource);
//    gRandom is swapped to a handle-owned TRandom3 for each non-empty batch,
//    restored with pointer+seed verification and diagnostics updated on both
//    success and failure paths.
//
// Build (both ROOT 6.40.02 and 6.42.02; note -lMathCore is required for
// gRandom/TRandom3):
//   g++ -O2 -fPIC -shared rootio.cpp $(root-config --cflags) \
//       -L$(root-config --libdir) -lCore -lRIO -lTree -lHist -lMatrix \
//       -lPhysics -lMathCore -ldl -Wl,-z,defs \
//       -Wl,--disable-new-dtags,-rpath,$(root-config --libdir) -o _rootio.so
//
// ABI version: rootio-abi/2.0 (see rootio_abi.h; bump on ABI changes).

#include <TError.h>
#include <TFile.h>
#include <TDirectory.h>
#include <TTree.h>
#include <TBranch.h>
#include <TLeaf.h>
#include <TLeafC.h>
#include <TObjArray.h>
#include <TROOT.h>
#include <TClass.h>
#include <TLorentzVector.h>
#include <TH1F.h>
#include <TH2F.h>
#include <TMatrixD.h>
#include <TObjString.h>
#include <TGenPhaseSpace.h>
#include <TRandom.h>
#include <TRandom3.h>
#include <ROOT/RVersion.hxx>

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "rootio_abi.h"

#pragma GCC visibility push(hidden)

// ---------------------------------------------------------------------------
// Opaque handle definitions (names match the forward declarations in the ABI)
// ---------------------------------------------------------------------------

struct rootio_reader {
    std::unique_ptr<TFile> file;
    TTree* tree = nullptr;
    std::string path;
    std::string tree_name;

    ~rootio_reader() {
        try {
            if (tree != nullptr) {
                tree->ResetBranchAddresses();
                tree = nullptr;
            }
            if (file) {
                file->Close();
                file.reset();
            }
        } catch (...) {
            // Destructor must never throw.
        }
    }
};

struct rootio_result {
    std::unique_ptr<TFile> file;
    std::string path;
    std::string mode;
    int error_count = 0;
    std::string error_summary;

    ~rootio_result() {
        try {
            if (file) {
                file->Close();
                file.reset();
            }
        } catch (...) {
            // Destructor must never throw.
        }
    }
};

struct rootio_tgen {
    std::unique_ptr<TGenPhaseSpace> gen;
    std::unique_ptr<TRandom3> rng;
    std::vector<double> masses;
    double mother_mass = 0.0;
    int n_daughters = 0;
    double wtmax = 0.0;
    uint64_t base_seed = 0;
    uint64_t batch_counter = 0;
    int last_swapped = 0;
    int last_restored = 0;
    uint64_t restore_count = 0;
};

namespace {

// ---------------------------------------------------------------------------
// Error handling primitives
// ---------------------------------------------------------------------------

struct RootioFailure : std::runtime_error {
    int code;
    RootioFailure(int c, const std::string& msg)
        : std::runtime_error(msg), code(c) {}
};

void clear_error(char* err, std::size_t errcap) noexcept
{
    if (err != nullptr && errcap > 0) err[0] = '\0';
}

void set_error(char* err, std::size_t errcap, const std::string& msg) noexcept
{
    if (err == nullptr || errcap == 0) return;
    std::snprintf(err, errcap, "%s", msg.c_str());
}

std::recursive_mutex& rootio_mutex()
{
    static std::recursive_mutex mutex;
    return mutex;
}

template <typename Fn>
int rootio_call(char* err, std::size_t errcap, Fn&& fn) noexcept
{
    std::lock_guard<std::recursive_mutex> lock(rootio_mutex());
    clear_error(err, errcap);
    try {
        return fn();
    } catch (const RootioFailure& e) {
        set_error(err, errcap, e.what());
        return e.code;
    } catch (const std::exception& e) {
        set_error(err, errcap,
                  std::string("rootio internal error: ") + e.what());
        return ROOTIO_ERUNTIME;
    } catch (...) {
        set_error(err, errcap, "rootio internal error: unknown C++ exception");
        return ROOTIO_ERUNTIME;
    }
}

// ---------------------------------------------------------------------------
// ROOT error-handler capture (RAII).  Thread-local stack so nested captures
// (if any) restore the exact previous handler in LIFO order.
// ---------------------------------------------------------------------------

struct ErrorCapture;
thread_local ErrorCapture* tls_error_capture = nullptr;

struct ErrorCapture {
    static constexpr int kMaxMessages = 8;
    static constexpr std::size_t kSummaryCap = 4096;

    int count = 0;
    int kept = 0;
    char summary[kSummaryCap];
    std::size_t summary_len = 0;
    ErrorHandlerFunc_t previous_handler = nullptr;
    ErrorCapture* previous_capture = nullptr;
    bool installed = false;

    ErrorCapture() noexcept
    {
        summary[0] = '\0';
        install();
    }

    ~ErrorCapture() { restore(); }

    ErrorCapture(const ErrorCapture&) = delete;
    ErrorCapture& operator=(const ErrorCapture&) = delete;

    void install() noexcept
    {
        if (installed) return;
        previous_handler = GetErrorHandler();
        previous_capture = tls_error_capture;
        tls_error_capture = this;
        SetErrorHandler(&ErrorCapture::handle);
        installed = true;
    }

    void restore() noexcept
    {
        if (!installed) return;
        installed = false;
        if (tls_error_capture == this) {
            tls_error_capture = previous_capture;
        } else {
            ErrorCapture* cur = tls_error_capture;
            while (cur != nullptr && cur->previous_capture != this) {
                cur = cur->previous_capture;
            }
            if (cur != nullptr) cur->previous_capture = previous_capture;
        }
        SetErrorHandler(previous_handler);
    }

    void append(const char* text, std::size_t len) noexcept
    {
        if (summary_len >= kSummaryCap - 1) return;
        const std::size_t room = (kSummaryCap - 1) - summary_len;
        const std::size_t take = len < room ? len : room;
        if (take > 0) std::memcpy(summary + summary_len, text, take);
        summary_len += take;
        summary[summary_len] = '\0';
    }

    void record(const char* location, const char* message) noexcept
    {
        ++count;
        if (kept >= kMaxMessages) return;
        ++kept;
        char line[1024];
        const int n = std::snprintf(
            line, sizeof(line), "%s: %s",
            (location != nullptr && location[0] != '\0') ? location : "ROOT",
            message != nullptr ? message : "");
        if (n <= 0) return;
        std::size_t len = static_cast<std::size_t>(n);
        if (len >= sizeof(line)) len = sizeof(line) - 1;
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            --len;
        }
        if (kept > 1) append("; ", 2);
        append(line, len);
    }

    std::string summary_text() const
    {
        std::string out(summary, summary_len);
        if (count > kept) {
            out += " (+" + std::to_string(count - kept) + " more)";
        }
        return out;
    }

    static void handle(int level, Bool_t abort, const char* location,
                       const char* message) noexcept
    {
        ErrorCapture* top = tls_error_capture;
        if (top != nullptr) {
            if (level >= kError) {
                // Capture and suppress: ROOT would otherwise let kFatal/abort
                // paths terminate the host process (and print noisy stderr).
                top->record(location, message);
                return;
            }
            // Non-error messages (warnings/info): forward to the handler that
            // was installed before the outermost capture.
            ErrorCapture* bottom = top;
            while (bottom->previous_capture != nullptr) {
                bottom = bottom->previous_capture;
            }
            ErrorHandlerFunc_t prev = bottom->previous_handler;
            if (prev != nullptr && prev != &ErrorCapture::handle) {
                prev(level, abort, location, message);
                return;
            }
            if (prev == nullptr) {
                ROOT::Internal::MinimalErrorHandler(level, abort, location,
                                                    message);
                return;
            }
        }
        // The handler was stale (should not happen); fall back to ROOT default.
        ROOT::Internal::MinimalErrorHandler(level, abort, location, message);
    }
};

// ---------------------------------------------------------------------------
// gDirectory guard: save the current directory and restore it on scope exit.
// ---------------------------------------------------------------------------

struct DirectoryGuard {
    TDirectory* previous = nullptr;
    bool restored = false;

    DirectoryGuard() : previous(gDirectory) {}
    ~DirectoryGuard() { restore(); }

    DirectoryGuard(const DirectoryGuard&) = delete;
    DirectoryGuard& operator=(const DirectoryGuard&) = delete;

    void restore() noexcept
    {
        if (restored) return;
        restored = true;
        try {
            if (previous != nullptr) {
                previous->cd();
            } else if (gROOT != nullptr) {
                gROOT->cd();
            }
        } catch (...) {
            // Never throw from cleanup.
        }
    }
};

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

std::string normalize_path_key(const std::string& path)
{
    std::error_code ec;
    std::filesystem::path p =
        std::filesystem::absolute(std::filesystem::path(path), ec);
    if (ec) p = std::filesystem::path(path);
    return p.lexically_normal().string();
}

std::set<std::string>& open_result_paths()
{
    static std::set<std::string> paths;
    return paths;
}

void require_nonempty(const char* value, const char* what, const char* op)
{
    if (value == nullptr || value[0] == '\0') {
        throw RootioFailure(ROOTIO_EINVAL,
                            std::string(op) + ": " + what + " is null or empty");
    }
}

void check_unique_names(const std::vector<std::string>& names, const char* op)
{
    std::set<std::string> seen;
    for (const std::string& n : names) {
        if (n.empty()) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": empty branch name");
        }
        if (!seen.insert(n).second) {
            throw RootioFailure(ROOTIO_EINVAL, std::string(op) +
                                                   ": duplicate branch name '" +
                                                   n + "'");
        }
    }
}

rootio_result* require_result(rootio_result* f, const char* op)
{
    if (f == nullptr) {
        throw RootioFailure(ROOTIO_EINVAL,
                            std::string(op) + ": result handle is null");
    }
    if (f->file == nullptr) {
        throw RootioFailure(ROOTIO_EINVAL,
                            std::string(op) + ": result handle is not open");
    }
    return f;
}

// ---------------------------------------------------------------------------
// Result write context: error capture + gDirectory guard + accumulated errors.
// ---------------------------------------------------------------------------

struct ResultWriteCtx {
    rootio_result* h;
    const char* op;
    ErrorCapture cap;
    DirectoryGuard dir_guard;
    bool failed = false;
    std::string detail;

    ResultWriteCtx(rootio_result* h_, const char* op_) : h(h_), op(op_) {}

    void note(const std::string& msg)
    {
        failed = true;
        if (!detail.empty()) detail += "; ";
        detail += msg;
    }

    bool cd_file()
    {
        if (h->file == nullptr) {
            note("result file is not open");
            return false;
        }
        if (!h->file->cd()) {
            note("cannot cd to result file root");
            return false;
        }
        return true;
    }

    TDirectory* ensure_dir(const char* dir_name)
    {
        if (h->file == nullptr) {
            note("result file is not open");
            return nullptr;
        }
        TDirectory* d = h->file->GetDirectory(dir_name);
        if (d == nullptr) d = h->file->mkdir(dir_name);
        if (d == nullptr) {
            note(std::string("cannot create directory '") + dir_name +
                 "' in result file");
            return nullptr;
        }
        return d;
    }

    int finish(char* err, std::size_t errcap)
    {
        const bool kwe =
            (h->file != nullptr) && h->file->TestBit(TFile::kWriteError);
        const std::string cap_text = cap.summary_text();
        const bool any = failed || cap.count > 0 || kwe;
        if (!any) return ROOTIO_OK;

        std::string msg = std::string(op) + ": failed writing to result file '" +
                          h->path + "'";
        bool has_detail = false;
        if (!detail.empty()) {
            msg += ": " + detail;
            has_detail = true;
        }
        if (cap.count > 0) {
            msg += has_detail ? "; " : ": ";
            msg += cap_text;
            has_detail = true;
        }
        if (kwe) {
            msg += has_detail ? "; " : ": ";
            msg += "TFile::kWriteError is set";
        }

        // Accumulate on the handle so close() still reports ROOTIO_EWRITE.
        const int inc = cap.count > 0 ? cap.count : 1;
        h->error_count += inc;
        std::string rec = detail;
        if (cap.count > 0) {
            if (!rec.empty()) rec += "; ";
            rec += cap_text;
        }
        if (kwe) {
            if (!rec.empty()) rec += "; ";
            rec += "TFile::kWriteError is set";
        }
        if (rec.empty()) rec = "write failed";
        if (h->error_summary.empty()) {
            h->error_summary = rec;
        } else if (h->error_summary.size() < 8192) {
            h->error_summary += "; " + rec;
        }
        if (h->error_summary.size() > 8192) h->error_summary.resize(8192);

        set_error(err, errcap, msg);
        return ROOTIO_EWRITE;
    }
};

// ---------------------------------------------------------------------------
// Reader helpers: exact branch activation, leaf inspection.
// ---------------------------------------------------------------------------

struct BranchStatusGuard {
    TTree* tree;

    explicit BranchStatusGuard(TTree* t) : tree(t)
    {
        tree->SetBranchStatus("*", 0);
    }

    ~BranchStatusGuard()
    {
        try {
            tree->ResetBranchAddresses();
            tree->SetBranchStatus("*", 1);
        } catch (...) {
            // Never throw from cleanup.
        }
    }

    BranchStatusGuard(const BranchStatusGuard&) = delete;
    BranchStatusGuard& operator=(const BranchStatusGuard&) = delete;
};

TLeaf* single_leaf(TBranch* br, int* n_leaves_out)
{
    TObjArray* leaves = br->GetListOfLeaves();
    const int n = leaves != nullptr ? leaves->GetEntries() : 0;
    if (n_leaves_out != nullptr) *n_leaves_out = n;
    if (n != 1) return nullptr;
    return dynamic_cast<TLeaf*>(leaves->At(0));
}

bool is_numeric_type_name(const char* type)
{
    if (type == nullptr || type[0] == '\0') return false;
    static const char* const kAllowed[] = {
        "Double_t",       "Float_t",        "Int_t",
        "UInt_t",         "Long_t",         "ULong_t",
        "Long64_t",       "ULong64_t",      "Short_t",
        "UShort_t",       "Char_t",         "UChar_t",
        "Bool_t",         "LongDouble_t",   "Double32_t",
        "Float16_t",      "double",         "float",
        "int",            "unsigned int",   "long",
        "unsigned long",  "long long",      "unsigned long long",
        "short",          "unsigned short", "char",
        "unsigned char",  "bool"};
    for (const char* a : kAllowed) {
        if (std::strcmp(type, a) == 0) return true;
    }
    return false;
}

bool is_tlv_branch(TBranch* br, std::string* observed)
{
    int n_leaves = 0;
    TLeaf* leaf = single_leaf(br, &n_leaves);
    const char* cls = br->GetClassName();
    const char* type = leaf != nullptr ? leaf->GetTypeName() : nullptr;
    const bool tlv = (n_leaves == 1) &&
                     ((type != nullptr &&
                       std::strcmp(type, "TLorentzVector") == 0) ||
                      (cls != nullptr &&
                       std::strcmp(cls, "TLorentzVector") == 0));
    if (!tlv && observed != nullptr) {
        *observed = "class='" + std::string(cls != nullptr ? cls : "") +
                    "', leaves=" + std::to_string(n_leaves) +
                    ", leaf type='" + std::string(type != nullptr ? type : "") +
                    "'";
    }
    return tlv;
}

bool is_scalar_numeric_leaf(TLeaf* leaf, std::string* observed)
{
    if (leaf == nullptr) {
        if (observed != nullptr) *observed = "missing leaf";
        return false;
    }
    const char* type = leaf->GetTypeName();
    const int len = leaf->GetLen();
    const bool is_string = dynamic_cast<TLeafC*>(leaf) != nullptr;
    const bool numeric = !is_string && is_numeric_type_name(type) && len == 1;
    if (!numeric && observed != nullptr) {
        *observed = "leaf='" + std::string(leaf->GetName() != nullptr
                                               ? leaf->GetName()
                                               : "") +
                    "', type='" +
                    std::string(type != nullptr ? type : "") +
                    "', len=" + std::to_string(len) +
                    (is_string ? ", string leaf" : "");
    }
    return numeric;
}

// ---------------------------------------------------------------------------
// TGenPhaseSpace helpers (mirror src/io/TGenPhaseSpaceSource.cu semantics).
// ---------------------------------------------------------------------------

uint64_t effective_tgen_seed(uint64_t seed)
{
    return seed == 0 ? 0x9E3779B97F4A7C15ULL : seed;
}

struct GRandomSwapGuard {
    TRandom* caller = nullptr;
    TRandom* owned = nullptr;
    bool restored = false;

    GRandomSwapGuard(TRandom* caller_, TRandom* owned_)
        : caller(caller_), owned(owned_)
    {
        gRandom = owned;
    }

    ~GRandomSwapGuard() { restore(); }

    GRandomSwapGuard(const GRandomSwapGuard&) = delete;
    GRandomSwapGuard& operator=(const GRandomSwapGuard&) = delete;

    void restore() noexcept
    {
        if (restored) return;
        gRandom = caller;
        restored = true;
    }

    bool callerPreserved(UInt_t caller_seed_before) const
    {
        if (gRandom != caller) return false;
        if (caller == nullptr) return true;
        return caller->GetSeed() == caller_seed_before;
    }
};

void validate_generated_batch(const rootio_tgen* h, int64_t n_events,
                              const double* momenta, const double* weights)
{
    const std::size_t nf = static_cast<std::size_t>(h->n_daughters);
    const std::size_t total =
        static_cast<std::size_t>(n_events) * nf * static_cast<std::size_t>(4);
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(momenta[i])) {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                "rootio_tgen_generate: non-finite four-momentum component at "
                "index " +
                    std::to_string(i));
        }
    }
    for (int64_t i = 0; i < n_events; ++i) {
        const double b = weights[static_cast<std::size_t>(i)];
        if (!std::isfinite(b) || b < 0.0) {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                "rootio_tgen_generate: base_weights[" + std::to_string(i) +
                    "] is not a finite non-negative weight");
        }
    }
}

}  // namespace

#pragma GCC visibility pop

// ===========================================================================
// C ABI implementation
// ===========================================================================

extern "C" {

/* ---- version, health check, diagnostics ---- */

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
    return ROOT_RELEASE;
}

const char* rootio_runtime_root_version(void)
{
    std::lock_guard<std::recursive_mutex> lock(rootio_mutex());
    try {
        // gROOT expands to ROOT::GetROOT() on ROOT 6.40/6.42 and lazily
        // initializes TROOT, so this reports the actually loaded libCore.
        TROOT* root = gROOT;
        if (root != nullptr) {
            const char* version = root->GetVersion();
            if (version != nullptr && version[0] != '\0') return version;
        }
    } catch (...) {
        // Fall through to "unknown".
    }
    return "unknown";
}

int rootio_runtime_libcore_path(char* out, std::size_t cap,
                                char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_runtime_libcore_path";
        if (out == nullptr || cap == 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": output buffer is null or zero-sized");
        }
        out[0] = '\0';
        using RootErrorFn = void (*)(const char*, const char*, ...);
        RootErrorFn symbol = &Error;
        Dl_info info;
        std::memset(&info, 0, sizeof(info));
        if (dladdr(reinterpret_cast<const void*>(symbol), &info) == 0 ||
            info.dli_fname == nullptr || info.dli_fname[0] == '\0') {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                std::string(op) + ": dladdr failed on libCore symbol");
        }
        const std::string path(info.dli_fname);
        if (cap < path.size() + 1) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": output buffer too small (cap=" +
                    std::to_string(cap) + ", need=" +
                    std::to_string(path.size() + 1) + ")");
        }
        std::memcpy(out, path.c_str(), path.size() + 1);
        return ROOTIO_OK;
    });
}

int rootio_check(char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_check";
        static bool checked_ok = false;
        if (checked_ok) return ROOTIO_OK;

        ErrorCapture cap;
        try {
            TROOT* root = gROOT;
            if (root == nullptr) {
                throw RootioFailure(
                    ROOTIO_EABI,
                    std::string(op) + ": TROOT initialization failed (gROOT is null)");
            }
            const char* version = root->GetVersion();
            if (version == nullptr || version[0] == '\0') {
                throw RootioFailure(ROOTIO_EABI,
                                    std::string(op) +
                                        ": ROOT runtime version is empty");
            }
            if (root->GetInterpreter() == nullptr) {
                throw RootioFailure(
                    ROOTIO_EABI,
                    std::string(op) + ": Cling interpreter is not initialized");
            }
            const Longptr_t result = root->ProcessLine("1+1;");
            if (result != 2) {
                throw RootioFailure(
                    ROOTIO_ERUNTIME,
                    std::string(op) +
                        ": Cling sanity evaluation failed (1+1 returned " +
                        std::to_string(static_cast<long long>(result)) + ")");
            }
            if (TClass::GetClass("TLorentzVector") == nullptr) {
                std::string msg =
                    std::string(op) + ": TLorentzVector dictionary is unavailable";
                if (cap.count > 0) msg += ": " + cap.summary_text();
                throw RootioFailure(ROOTIO_EABI, msg);
            }
            if (cap.count > 0) {
                throw RootioFailure(
                    ROOTIO_ERUNTIME,
                    std::string(op) +
                        ": ROOT reported error(s) during initialization check: " +
                        cap.summary_text());
            }
        } catch (const RootioFailure&) {
            throw;
        } catch (const std::exception& e) {
            throw RootioFailure(ROOTIO_ERUNTIME,
                                std::string(op) + ": " + e.what());
        } catch (...) {
            throw RootioFailure(ROOTIO_ERUNTIME,
                                std::string(op) + ": unknown C++ exception");
        }
        checked_ok = true;
        return ROOTIO_OK;
    });
}

/* ---- reader ---- */

int rootio_reader_open(const char* path, const char* tree,
                       rootio_reader** out,
                       char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_reader_open";
        if (out == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out handle pointer is null");
        }
        *out = nullptr;
        if (path == nullptr || path[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": path is null or empty");
        }
        if (tree == nullptr || tree[0] == '\0') {
            throw RootioFailure(ROOTIO_ENOTFOUND,
                                std::string(op) + ": tree name is null or empty (path='" +
                                    path + "')");
        }

        DirectoryGuard dir_guard;
        ErrorCapture cap;
        std::unique_ptr<TFile> file(TFile::Open(path, "READ"));
        if (!file || file->IsZombie()) {
            std::string msg = std::string(op) + ": cannot open ROOT file '" +
                              path + "'";
            if (cap.count > 0) msg += ": " + cap.summary_text();
            throw RootioFailure(ROOTIO_EIO, msg);
        }
        TObject* object = file->Get(tree);
        if (object == nullptr) {
            std::string msg = std::string(op) + ": TTree '" + tree +
                              "' not found in '" + path + "'";
            if (cap.count > 0) msg += ": " + cap.summary_text();
            throw RootioFailure(ROOTIO_ENOTFOUND, msg);
        }
        TTree* ttree = dynamic_cast<TTree*>(object);
        if (ttree == nullptr) {
            const char* cls = object->ClassName();
            throw RootioFailure(
                ROOTIO_ETYPE,
                std::string(op) + ": object '" + tree + "' in '" + path +
                    "' is not a TTree (class '" +
                    (cls != nullptr ? cls : "") + "')");
        }
        if (cap.count > 0) {
            throw RootioFailure(
                ROOTIO_EIO,
                std::string(op) + ": ROOT reported error(s) opening '" + path +
                    "': " + cap.summary_text());
        }

        std::unique_ptr<rootio_reader> handle(new rootio_reader());
        handle->file = std::move(file);
        handle->tree = ttree;
        handle->path = path;
        handle->tree_name = tree;
        *out = handle.release();
        return ROOTIO_OK;
    });
}

int rootio_reader_entries(rootio_reader* r, int64_t* out_entries,
                          char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_reader_entries";
        if (r == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": reader handle is null");
        }
        if (out_entries == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out_entries is null");
        }
        if (r->tree == nullptr) {
            throw RootioFailure(ROOTIO_EIO,
                                std::string(op) + ": reader has no TTree");
        }
        *out_entries = static_cast<int64_t>(r->tree->GetEntries());
        return ROOTIO_OK;
    });
}

int rootio_reader_read_tlv_block(rootio_reader* r,
                                 const char* const* branches, int n_branches,
                                 int64_t offset, int64_t count,
                                 double* out,
                                 char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_reader_read_tlv_block";
        if (r == nullptr || r->tree == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": reader handle is null");
        }
        if (branches == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": branches is null");
        }
        if (n_branches <= 0) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) +
                                    ": n_branches must be > 0 (got " +
                                    std::to_string(n_branches) + ")");
        }
        if (offset < 0 || count < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": offset/count must be non-negative (offset=" +
                    std::to_string(offset) + ", count=" + std::to_string(count) +
                    ")");
        }
        if (count > 0 && out == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out is null for count=" +
                                    std::to_string(count));
        }
        const int64_t entries =
            static_cast<int64_t>(r->tree->GetEntries());
        if (offset > entries || count > entries - offset) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": event range out of bounds (offset=" +
                    std::to_string(offset) + ", count=" + std::to_string(count) +
                    ", entries=" + std::to_string(entries) + ", tree='" +
                    r->tree_name + "', path='" + r->path + "')");
        }

        std::vector<std::string> requested;
        requested.reserve(static_cast<std::size_t>(n_branches));
        for (int b = 0; b < n_branches; ++b) {
            const char* name = branches[b];
            if (name == nullptr || name[0] == '\0') {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": branches[" + std::to_string(b) +
                        "] is null or empty");
            }
            requested.emplace_back(name);
        }

        // Map requested slots to unique branches (duplicates are read once and
        // copied to every requested slot).
        std::vector<std::string> unique_names;
        std::vector<std::size_t> slot_to_unique(
            static_cast<std::size_t>(n_branches), 0);
        for (std::size_t b = 0; b < requested.size(); ++b) {
            std::size_t idx = unique_names.size();
            for (std::size_t u = 0; u < unique_names.size(); ++u) {
                if (unique_names[u] == requested[b]) {
                    idx = u;
                    break;
                }
            }
            if (idx == unique_names.size()) unique_names.push_back(requested[b]);
            slot_to_unique[b] = idx;
        }
        const std::size_t n_unique = unique_names.size();

        ErrorCapture cap;
        // BranchStatusGuard 的析构会调用 ResetBranchAddresses；它必须在
        // SetBranchAddress 目标存储销毁之前执行（因此 guard 放在内层作用域，
        // 下面的 TlvBuffer 放在外层）。
        // TLeafObject 读取 TLorentzVector 时会 delete 当前对象再按对象分支
        // 协议重新装载；把它指向 vector 元素（栈到堆的批量存储）会被 ROOT
        // 当作独立对象 delete，触发 `free(): invalid pointer`。每个分支必须
        // 拥有独立的堆对象；ptrs 仍保持为 SetBranchAddress 的指针槽。
        struct TlvBuffer {
            std::vector<TLorentzVector*> ptrs;
            explicit TlvBuffer(std::size_t n) : ptrs(n, nullptr) {
                for (auto& p : ptrs) p = new TLorentzVector();
            }
            ~TlvBuffer() {
                for (auto p : ptrs) delete p;
            }
        } tlv(n_unique);
        auto& ptrs = tlv.ptrs;
        {
            BranchStatusGuard guard(r->tree);

            std::vector<TBranch*> branch_ptrs(n_unique, nullptr);
            for (std::size_t u = 0; u < n_unique; ++u) {
                TBranch* br = r->tree->GetBranch(unique_names[u].c_str());
                if (br == nullptr) {
                    throw RootioFailure(
                        ROOTIO_ENOTFOUND,
                        std::string(op) + ": branch '" + unique_names[u] +
                            "' not found in TTree '" + r->tree_name +
                            "' of '" + r->path + "'");
                }
                std::string observed;
                if (!is_tlv_branch(br, &observed)) {
                    throw RootioFailure(
                        ROOTIO_ETYPE,
                        std::string(op) + ": branch '" + unique_names[u] +
                            "' in TTree '" + r->tree_name + "' of '" + r->path +
                            "' is not a TLorentzVector branch (" + observed +
                            ")");
                }
                br->SetStatus(true);
                branch_ptrs[u] = br;
            }

            for (std::size_t u = 0; u < n_unique; ++u) {
                const Int_t rc = r->tree->SetBranchAddress(
                    unique_names[u].c_str(), &ptrs[u]);
                if (rc != 0) {
                    std::string msg =
                        std::string(op) + ": cannot bind TLorentzVector branch '" +
                        unique_names[u] + "' in TTree '" + r->tree_name +
                        "' of '" + r->path + "' (SetBranchAddress returned " +
                        std::to_string(rc) + ")";
                    if (cap.count > 0) msg += ": " + cap.summary_text();
                    throw RootioFailure(ROOTIO_EIO, msg);
                }
            }

            for (int64_t i = 0; i < count; ++i) {
                const int64_t entry = offset + i;
                const Int_t nbytes = r->tree->GetEntry(entry);
                if (nbytes <= 0) {
                    throw RootioFailure(
                        ROOTIO_EIO,
                        std::string(op) + ": TTree::GetEntry(" +
                            std::to_string(entry) + ") failed (returned " +
                            std::to_string(nbytes) + ") for TTree '" +
                            r->tree_name + "' in '" + r->path + "'");
                }
                for (int b = 0; b < n_branches; ++b) {
                    const std::size_t u =
                        slot_to_unique[static_cast<std::size_t>(b)];
                    const TLorentzVector& lv = *ptrs[u];
                    double* dst =
                        out + ((static_cast<std::size_t>(i) *
                                    static_cast<std::size_t>(n_branches) +
                                static_cast<std::size_t>(b)) *
                               4);
                    dst[0] = lv.E();
                    dst[1] = lv.Px();
                    dst[2] = lv.Py();
                    dst[3] = lv.Pz();
                }
            }
        }  // BranchStatusGuard restores addresses and statuses.

        if (cap.count > 0) {
            throw RootioFailure(
                ROOTIO_EIO,
                std::string(op) + ": ROOT reported error(s) reading TTree '" +
                    r->tree_name + "' of '" + r->path + "': " +
                    cap.summary_text());
        }
        return ROOTIO_OK;
    });
}

int rootio_reader_read_double(rootio_reader* r, const char* branch,
                              int64_t offset, int64_t count, double* out,
                              char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_reader_read_double";
        if (r == nullptr || r->tree == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": reader handle is null");
        }
        if (branch == nullptr || branch[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": branch name is null or empty");
        }
        if (offset < 0 || count < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": offset/count must be non-negative (offset=" +
                    std::to_string(offset) + ", count=" + std::to_string(count) +
                    ")");
        }
        if (count > 0 && out == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out is null for count=" +
                                    std::to_string(count));
        }
        const int64_t entries =
            static_cast<int64_t>(r->tree->GetEntries());
        if (offset > entries || count > entries - offset) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": event range out of bounds (offset=" +
                    std::to_string(offset) + ", count=" + std::to_string(count) +
                    ", entries=" + std::to_string(entries) + ", tree='" +
                    r->tree_name + "', path='" + r->path + "')");
        }

        ErrorCapture cap;
        {
            BranchStatusGuard guard(r->tree);

            TBranch* br = r->tree->GetBranch(branch);
            if (br == nullptr) {
                throw RootioFailure(
                    ROOTIO_ENOTFOUND,
                    std::string(op) + ": branch '" + branch +
                        "' not found in TTree '" + r->tree_name + "' of '" +
                        r->path + "'");
            }
            int n_leaves = 0;
            TLeaf* leaf = single_leaf(br, &n_leaves);
            std::string observed;
            if (!is_scalar_numeric_leaf(leaf, &observed)) {
                throw RootioFailure(
                    ROOTIO_ETYPE,
                    std::string(op) + ": branch '" + branch +
                        "' in TTree '" + r->tree_name + "' of '" + r->path +
                        "' is not a scalar numeric leaf (leaves=" +
                        std::to_string(n_leaves) + ", " + observed + ")");
            }
            br->SetStatus(true);
            for (int64_t i = 0; i < count; ++i) {
                const int64_t entry = offset + i;
                const Int_t nbytes = r->tree->GetEntry(entry);
                if (nbytes <= 0) {
                    throw RootioFailure(
                        ROOTIO_EIO,
                        std::string(op) + ": TTree::GetEntry(" +
                            std::to_string(entry) + ") failed (returned " +
                            std::to_string(nbytes) + ") for branch '" + branch +
                            "' in TTree '" + r->tree_name + "' of '" + r->path +
                            "'");
                }
                out[i] = leaf->GetValue(0);
            }
        }  // BranchStatusGuard restores addresses and statuses.

        if (cap.count > 0) {
            throw RootioFailure(
                ROOTIO_EIO,
                std::string(op) + ": ROOT reported error(s) reading branch '" +
                    branch + "' in TTree '" + r->tree_name + "' of '" +
                    r->path + "': " + cap.summary_text());
        }
        return ROOTIO_OK;
    });
}

void rootio_reader_close(rootio_reader** r)
{
    if (r == nullptr) return;
    std::lock_guard<std::recursive_mutex> lock(rootio_mutex());
    try {
        if (*r == nullptr) return;
        rootio_reader* handle = *r;
        *r = nullptr;
        TDirectory* current_dir = gDirectory;
        if (current_dir != nullptr && handle->file &&
            current_dir->GetFile() == handle->file.get() && gROOT != nullptr) {
            gROOT->cd();
        }
        delete handle;
    } catch (...) {
        // *r was already set to NULL; swallow everything.
    }
}

/* ---- mc tree writer ---- */

int rootio_write_mc_events(const char* path,
                           const char* tree_name, const char* tree_title,
                           const char* const* branches, int n_branches,
                           int64_t n_events, const double* momenta,
                           const double* weights,
                           char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_write_mc_events";
        if (path == nullptr || path[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": path is null or empty");
        }
        if (tree_name == nullptr || tree_name[0] == '\0') {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": tree_name is null or empty");
        }
        if (n_branches <= 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": n_branches must be > 0 (got " +
                    std::to_string(n_branches) + ")");
        }
        if (branches == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": branches is null");
        }
        if (n_events < 0) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) +
                                    ": n_events must be >= 0 (got " +
                                    std::to_string(n_events) + ")");
        }
        std::vector<std::string> branch_names;
        branch_names.reserve(static_cast<std::size_t>(n_branches));
        for (int a = 0; a < n_branches; ++a) {
            if (branches[a] == nullptr || branches[a][0] == '\0') {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": branches[" + std::to_string(a) +
                        "] is null or empty");
            }
            branch_names.emplace_back(branches[a]);
        }
        if (n_events > 0 && momenta == nullptr) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": momenta is null for n_events=" +
                    std::to_string(n_events));
        }
        check_unique_names(branch_names, op);
        if (weights != nullptr &&
            std::find(branch_names.begin(), branch_names.end(), "weight") !=
                branch_names.end()) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": branch name 'weight' collides with the weight branch");
        }
        const std::string title = tree_title != nullptr ? tree_title : "";

        DirectoryGuard dir_guard;
        ErrorCapture cap;
        std::unique_ptr<TFile> file;
        bool failed = false;
        std::string detail;

        try {
            file.reset(TFile::Open(path, "RECREATE"));
            if (!file || file->IsZombie()) {
                failed = true;
                detail = std::string("cannot create ROOT file '") + path + "'";
            } else if (!file->cd()) {
                failed = true;
                detail = "cannot cd to newly created ROOT file";
            } else {
                TTree tree(tree_name, title.c_str());
                std::vector<TLorentzVector> lv(
                    static_cast<std::size_t>(n_branches));
                std::vector<TLorentzVector*> lvp(
                    static_cast<std::size_t>(n_branches), nullptr);
                bool branches_ok = true;
                for (int a = 0; a < n_branches; ++a) {
                    lvp[static_cast<std::size_t>(a)] =
                        &lv[static_cast<std::size_t>(a)];
                    if (tree.Branch(branch_names[static_cast<std::size_t>(a)].c_str(),
                                    "TLorentzVector",
                                    &lvp[static_cast<std::size_t>(a)]) ==
                        nullptr) {
                        failed = true;
                        detail = "failed to create TLorentzVector branch '" +
                                 branch_names[static_cast<std::size_t>(a)] + "'";
                        branches_ok = false;
                        break;
                    }
                }
                double weight = 1.0;
                if (branches_ok && weights != nullptr) {
                    if (tree.Branch("weight", &weight, "weight/D") == nullptr) {
                        failed = true;
                        detail = "failed to create weight branch";
                        branches_ok = false;
                    }
                }
                if (branches_ok) {
                    for (int64_t i = 0; i < n_events; ++i) {
                        for (int a = 0; a < n_branches; ++a) {
                            const double* m =
                                momenta +
                                ((static_cast<std::size_t>(i) *
                                      static_cast<std::size_t>(n_branches) +
                                  static_cast<std::size_t>(a)) *
                                 4);
                            lv[static_cast<std::size_t>(a)].SetPxPyPzE(
                                m[1], m[2], m[3], m[0]);
                        }
                        if (weights != nullptr) {
                            weight = weights[static_cast<std::size_t>(i)];
                        }
                        const Int_t nbytes = tree.Fill();
                        if (nbytes <= 0) {
                            failed = true;
                            detail = "TTree::Fill failed at event " +
                                     std::to_string(i) + " (returned " +
                                     std::to_string(nbytes) + ")";
                            break;
                        }
                    }
                    if (!failed) {
                        const Int_t written = tree.Write();
                        if (written <= 0) {
                            failed = true;
                            detail = "TTree::Write returned " +
                                     std::to_string(written);
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            failed = true;
            if (detail.empty()) detail = e.what();
            else detail += std::string("; ") + e.what();
        } catch (...) {
            failed = true;
            if (detail.empty()) detail = "unknown C++ exception";
        }

        bool kwe = false;
        if (file) kwe = kwe || file->TestBit(TFile::kWriteError);
        if (file) {
            try {
                file->Close();
            } catch (const std::exception& e) {
                failed = true;
                if (detail.empty()) detail = e.what();
                else detail += std::string("; ") + e.what();
            } catch (...) {
                failed = true;
                if (detail.empty()) detail = "unknown C++ exception on close";
            }
            kwe = kwe || file->TestBit(TFile::kWriteError);
            try {
                file.reset();
            } catch (...) {
                // Destructor must not throw; ignore.
            }
        }
        if (cap.count > 0) {
            if (!failed) {
                failed = true;
                detail = cap.summary_text();
            } else if (detail.find(cap.summary_text()) == std::string::npos) {
                if (!detail.empty()) detail += "; ";
                detail += cap.summary_text();
            }
        }
        if (kwe) {
            if (!failed) {
                failed = true;
                detail = "TFile::kWriteError is set";
            } else if (detail.find("kWriteError") == std::string::npos) {
                detail += "; TFile::kWriteError is set";
            }
        }

        if (!failed) return ROOTIO_OK;
        std::string msg = std::string(op) + ": failed writing ROOT file '" +
                          path + "'";
        if (!detail.empty()) msg += ": " + detail;
        set_error(err, errcap, msg);
        return ROOTIO_EWRITE;
    });
}

/* ---- result file ---- */

int rootio_result_open(const char* path, const char* mode,
                       rootio_result** out,
                       char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_open";
        if (out == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out handle pointer is null");
        }
        *out = nullptr;
        if (path == nullptr || path[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": path is null or empty");
        }
        const std::string m =
            (mode == nullptr || mode[0] == '\0') ? "RECREATE" : std::string(mode);
        if (m != "RECREATE" && m != "UPDATE") {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": unsupported mode '" + m +
                    "' (expected 'RECREATE' or 'UPDATE')");
        }
        const bool update = (m == "UPDATE");
        const std::string key = normalize_path_key(path);
        if (open_result_paths().count(key) != 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": file '" + path +
                    "' is already open by another result writer");
        }
        if (update) {
            struct stat st;
            if (::stat(path, &st) != 0) {
                const int e = errno;
                if (e == ENOENT || e == ENOTDIR) {
                    throw RootioFailure(
                        ROOTIO_ENOTFOUND,
                        std::string(op) +
                            ": UPDATE requires an existing ROOT file '" + path +
                            "'");
                }
                throw RootioFailure(
                    ROOTIO_EIO,
                    std::string(op) + ": cannot stat '" + path + "': " +
                        std::strerror(e));
            }
        }

        DirectoryGuard dir_guard;
        ErrorCapture cap;
        std::unique_ptr<TFile> file(TFile::Open(path, m.c_str()));
        const bool zombie = (!file || file->IsZombie());
        const bool kwe = (!zombie && file->TestBit(TFile::kWriteError));
        if (zombie || kwe) {
            std::string msg = std::string(op) + ": cannot " +
                              (update ? "open existing" : "create") +
                              " ROOT file '" + path + "'";
            if (kwe) msg += " [TFile::kWriteError is set]";
            if (cap.count > 0) msg += ": " + cap.summary_text();
            if (file) {
                try {
                    file.reset();
                } catch (...) {
                }
            }
            throw RootioFailure(update ? ROOTIO_EIO : ROOTIO_EWRITE, msg);
        }
        if (cap.count > 0) {
            std::string msg = std::string(op) + ": ROOT reported error(s) " +
                              (update ? "opening" : "creating") +
                              " ROOT file '" + path + "': " + cap.summary_text();
            try {
                file.reset();
            } catch (...) {
            }
            throw RootioFailure(update ? ROOTIO_EIO : ROOTIO_EWRITE, msg);
        }

        std::unique_ptr<rootio_result> handle(new rootio_result());
        handle->file = std::move(file);
        handle->path = path;
        handle->mode = m;
        open_result_paths().insert(key);
        *out = handle.release();
        return ROOTIO_OK;
    });
}

int rootio_result_close(rootio_result** f, char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_close";
        if (f == nullptr || *f == nullptr) return ROOTIO_OK;
        rootio_result* raw = *f;
        *f = nullptr;  // idempotent even if flush/close reports an error
        std::unique_ptr<rootio_result> holder(raw);
        open_result_paths().erase(normalize_path_key(raw->path));

        ErrorCapture cap;
        TDirectory* previous = gDirectory;
        bool previous_in_file = false;
        try {
            previous_in_file =
                (previous != nullptr && raw->file &&
                 previous->GetFile() == raw->file.get());
        } catch (...) {
            previous_in_file = false;
        }
        if (previous_in_file && gROOT != nullptr) {
            try {
                gROOT->cd();
            } catch (...) {
            }
        }

        bool kwe = false;
        bool failed = false;
        std::string detail;
        if (raw->file) {
            try {
                kwe = kwe || raw->file->TestBit(TFile::kWriteError);
                raw->file->Close();
                kwe = kwe || raw->file->TestBit(TFile::kWriteError);
            } catch (const std::exception& e) {
                failed = true;
                detail = e.what();
            } catch (...) {
                failed = true;
                detail = "unknown C++ exception during TFile::Close";
            }
            try {
                raw->file.reset();
            } catch (const std::exception& e) {
                failed = true;
                if (detail.empty()) detail = e.what();
            } catch (...) {
                failed = true;
                if (detail.empty()) detail = "unknown C++ exception during TFile destruction";
            }
        } else {
            failed = true;
            detail = "result file handle is not open";
        }

        // Restore the caller's directory unless it belonged to the closed file.
        try {
            if (!previous_in_file && previous != nullptr) {
                previous->cd();
            } else if (gROOT != nullptr) {
                gROOT->cd();
            }
        } catch (...) {
        }

        const int total_errors = raw->error_count + cap.count;
        const bool any = failed || total_errors > 0 || kwe;
        if (!any) return ROOTIO_OK;

        std::string msg = std::string(op) +
                          ": failed to flush/close result file '" + raw->path +
                          "'";
        bool has_detail = false;
        if (!detail.empty()) {
            msg += ": " + detail;
            has_detail = true;
        }
        if (cap.count > 0) {
            msg += has_detail ? "; " : ": ";
            msg += cap.summary_text();
            has_detail = true;
        }
        if (kwe) {
            msg += has_detail ? "; " : ": ";
            msg += "TFile::kWriteError is set";
            has_detail = true;
        }
        if (total_errors > 0) {
            msg += has_detail ? "; " : ": ";
            msg += std::to_string(total_errors) + " write error(s)";
            if (!raw->error_summary.empty()) {
                msg += " (earlier: " + raw->error_summary + ")";
            }
        }
        set_error(err, errcap, msg);
        return ROOTIO_EWRITE;
    });
}

int rootio_result_write_legends(rootio_result* f,
                                const char* const* legends, int n_legends,
                                char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_legends";
        rootio_result* h = require_result(f, op);
        if (n_legends < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": n_legends must be >= 0 (got " +
                    std::to_string(n_legends) + ")");
        }
        if (n_legends > 0 && legends == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": legends is null");
        }
        std::vector<std::string> values;
        values.reserve(static_cast<std::size_t>(n_legends));
        for (int i = 0; i < n_legends; ++i) {
            if (legends[i] == nullptr) {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": legends[" + std::to_string(i) +
                        "] is null");
            }
            values.emplace_back(legends[i]);
        }

        ResultWriteCtx ctx(h, op);
        try {
            if (ctx.cd_file()) {
                std::unique_ptr<TTree> tree(
                    new TTree("legends", "Amplitude Legends"));
                if (tree->Branch("legend", &values) == nullptr) {
                    ctx.note("failed to create branch 'legend'");
                } else {
                    const Int_t nbytes = tree->Fill();
                    if (nbytes <= 0) {
                        ctx.note("TTree::Fill returned " +
                                 std::to_string(nbytes));
                    } else {
                        const Int_t written = tree->Write();
                        if (written <= 0) {
                            ctx.note("TTree::Write returned " +
                                     std::to_string(written));
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_saved_weight(rootio_result* f,
                                     const rootio_saved_weight* sw,
                                     char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_saved_weight";
        rootio_result* h = require_result(f, op);
        if (sw == nullptr) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": saved_weight struct is null");
        }
        if (sw->struct_size < sizeof(rootio_saved_weight)) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": saved_weight.struct_size (" +
                    std::to_string(sw->struct_size) +
                    ") is smaller than sizeof(rootio_saved_weight) (" +
                    std::to_string(sizeof(rootio_saved_weight)) + ")");
        }
        if (sw->flags != 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": saved_weight.flags must be 0 (got " +
                    std::to_string(sw->flags) + ")");
        }
        if (sw->n_events < 0 || sw->n_partials < 0 || sw->n_pairs < 0 ||
            sw->n_mom < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": negative count in saved_weight (n_events=" +
                    std::to_string(sw->n_events) + ", n_partials=" +
                    std::to_string(sw->n_partials) + ", n_pairs=" +
                    std::to_string(sw->n_pairs) + ", n_mom=" +
                    std::to_string(sw->n_mom) + ")");
        }

        const std::size_t n_events = static_cast<std::size_t>(sw->n_events);
        const std::size_t n_partials =
            static_cast<std::size_t>(sw->n_partials);
        const std::size_t n_pairs = static_cast<std::size_t>(sw->n_pairs);
        const std::size_t n_mom = static_cast<std::size_t>(sw->n_mom);

        if (n_events > 0 && sw->total_weight == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": total_weight is null");
        }
        if (n_partials > 0) {
            if (sw->partial_branch_names == nullptr) {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": partial_branch_names is null");
            }
            for (std::size_t p = 0; p < n_partials; ++p) {
                if (sw->partial_branch_names[p] == nullptr ||
                    sw->partial_branch_names[p][0] == '\0') {
                    throw RootioFailure(
                        ROOTIO_EINVAL,
                        std::string(op) + ": partial_branch_names[" +
                            std::to_string(p) + "] is null or empty");
                }
            }
            if (n_events > 0 && sw->partials == nullptr) {
                throw RootioFailure(ROOTIO_EINVAL,
                                    std::string(op) + ": partials is null");
            }
        }
        if (n_pairs > 0) {
            if (sw->pair_branch_names == nullptr) {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": pair_branch_names is null");
            }
            for (std::size_t q = 0; q < n_pairs; ++q) {
                if (sw->pair_branch_names[q] == nullptr ||
                    sw->pair_branch_names[q][0] == '\0') {
                    throw RootioFailure(
                        ROOTIO_EINVAL,
                        std::string(op) + ": pair_branch_names[" +
                            std::to_string(q) + "] is null or empty");
                }
            }
            if (n_events > 0 && sw->pair_weights == nullptr) {
                throw RootioFailure(ROOTIO_EINVAL,
                                    std::string(op) + ": pair_weights is null");
            }
        }
        if (n_mom > 0) {
            if (sw->mom_names == nullptr) {
                throw RootioFailure(ROOTIO_EINVAL,
                                    std::string(op) + ": mom_names is null");
            }
            for (std::size_t m = 0; m < n_mom; ++m) {
                if (sw->mom_names[m] == nullptr ||
                    sw->mom_names[m][0] == '\0') {
                    throw RootioFailure(
                        ROOTIO_EINVAL,
                        std::string(op) + ": mom_names[" +
                            std::to_string(m) + "] is null or empty");
                }
            }
            if (n_events > 0 && sw->momenta == nullptr) {
                throw RootioFailure(ROOTIO_EINVAL,
                                    std::string(op) + ": momenta is null");
            }
        }

        std::vector<std::string> partial_names;
        partial_names.reserve(n_partials);
        for (std::size_t p = 0; p < n_partials; ++p) {
            partial_names.emplace_back(sw->partial_branch_names[p]);
        }
        std::vector<std::string> pair_names;
        pair_names.reserve(n_pairs);
        for (std::size_t q = 0; q < n_pairs; ++q) {
            pair_names.emplace_back(sw->pair_branch_names[q]);
        }
        std::vector<std::string> mom_names;
        mom_names.reserve(n_mom);
        for (std::size_t m = 0; m < n_mom; ++m) {
            mom_names.emplace_back(sw->mom_names[m]);
        }

        std::vector<std::string> all_names;
        all_names.reserve(1 + n_partials + n_pairs + n_mom * 4);
        all_names.emplace_back("totalweight");
        for (const std::string& n : partial_names) all_names.push_back(n);
        for (const std::string& n : pair_names) all_names.push_back(n);
        for (const std::string& n : mom_names) {
            all_names.push_back(n + "_px");
            all_names.push_back(n + "_py");
            all_names.push_back(n + "_pz");
            all_names.push_back(n + "_E");
        }
        check_unique_names(all_names, op);

        const std::string title =
            sw->tree_title != nullptr ? sw->tree_title : "";

        // Branch address buffers must stay alive until Fill/Write/delete.
        std::vector<double> total_buf(1, 0.0);
        std::vector<double> partial_buf(n_partials > 0 ? n_partials : 1, 0.0);
        std::vector<double> pair_buf(n_pairs > 0 ? n_pairs : 1, 0.0);
        std::vector<double> mom_buf((n_mom > 0 ? n_mom : 1) * 4, 0.0);

        ResultWriteCtx ctx(h, op);
        try {
            if (ctx.cd_file()) {
                std::unique_ptr<TTree> tree(
                    new TTree("saved_weight", title.c_str()));
                bool branches_ok = true;
                if (tree->Branch("totalweight", &total_buf[0]) == nullptr) {
                    ctx.note("failed to create branch 'totalweight'");
                    branches_ok = false;
                }
                for (std::size_t p = 0; branches_ok && p < n_partials; ++p) {
                    if (tree->Branch(partial_names[p].c_str(),
                                     &partial_buf[p]) == nullptr) {
                        ctx.note("failed to create branch '" + partial_names[p] +
                                 "'");
                        branches_ok = false;
                    }
                }
                for (std::size_t q = 0; branches_ok && q < n_pairs; ++q) {
                    if (tree->Branch(pair_names[q].c_str(), &pair_buf[q]) ==
                        nullptr) {
                        ctx.note("failed to create branch '" + pair_names[q] +
                                 "'");
                        branches_ok = false;
                    }
                }
                for (std::size_t m = 0; branches_ok && m < n_mom; ++m) {
                    const std::string& nm = mom_names[m];
                    if (tree->Branch((nm + "_px").c_str(),
                                     &mom_buf[m * 4 + 0]) == nullptr ||
                        tree->Branch((nm + "_py").c_str(),
                                     &mom_buf[m * 4 + 1]) == nullptr ||
                        tree->Branch((nm + "_pz").c_str(),
                                     &mom_buf[m * 4 + 2]) == nullptr ||
                        tree->Branch((nm + "_E").c_str(),
                                     &mom_buf[m * 4 + 3]) == nullptr) {
                        ctx.note("failed to create momentum branches for '" + nm +
                                 "'");
                        branches_ok = false;
                    }
                }

                if (branches_ok) {
                    bool fill_ok = true;
                    for (std::size_t i = 0; i < n_events; ++i) {
                        total_buf[0] = sw->total_weight[i];
                        for (std::size_t p = 0; p < n_partials; ++p) {
                            partial_buf[p] =
                                sw->partials[p * n_events + i];
                        }
                        for (std::size_t q = 0; q < n_pairs; ++q) {
                            pair_buf[q] =
                                sw->pair_weights[q * n_events + i];
                        }
                        for (std::size_t m = 0; m < n_mom; ++m) {
                            const double* mv =
                                sw->momenta + ((i * n_mom + m) * 4);
                            mom_buf[m * 4 + 0] = mv[1];  // px
                            mom_buf[m * 4 + 1] = mv[2];  // py
                            mom_buf[m * 4 + 2] = mv[3];  // pz
                            mom_buf[m * 4 + 3] = mv[0];  // E
                        }
                        const Int_t nbytes = tree->Fill();
                        if (nbytes <= 0) {
                            ctx.note("TTree::Fill failed at event " +
                                     std::to_string(i) + " (returned " +
                                     std::to_string(nbytes) + ")");
                            fill_ok = false;
                            break;
                        }
                    }
                    if (fill_ok) {
                        const Int_t written = tree->Write();
                        if (written <= 0) {
                            ctx.note("TTree::Write returned " +
                                     std::to_string(written));
                        } else if (h->file != nullptr) {
                            // 把 TTree/TFile 缓冲落到磁盘，确保 RLIMIT_FSIZE /
                            // 写盘失败在本次 write 调用就反映到 kWriteError，
                            // 而不是等到 result_close 才被发现。
                            h->file->Flush();
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_axis_labels(rootio_result* f,
                                    const char* dir,
                                    const char* xlabel, const char* ylabel,
                                    char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_axis_labels";
        rootio_result* h = require_result(f, op);
        if (dir == nullptr || dir[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": dir is null or empty");
        }
        if (xlabel == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": xlabel is null");
        }
        if (ylabel == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": ylabel is null");
        }

        ResultWriteCtx ctx(h, op);
        try {
            TDirectory* d = ctx.ensure_dir(dir);
            if (d != nullptr) {
                if (!d->cd()) {
                    ctx.note(std::string("cannot cd to directory '") + dir + "'");
                } else {
                    TObjString xl(xlabel);
                    TObjString yl(ylabel);
                    const Int_t rx = xl.Write("xlabel", TObject::kOverwrite);
                    if (rx <= 0) {
                        ctx.note("xlabel Write returned " + std::to_string(rx));
                    }
                    const Int_t ry = yl.Write("ylabel", TObject::kOverwrite);
                    if (ry <= 0) {
                        ctx.note("ylabel Write returned " + std::to_string(ry));
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_hist1(rootio_result* f,
                              const char* dir, const char* name,
                              int nbins, double lo, double hi,
                              const double* contents,
                              char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_hist1";
        rootio_result* h = require_result(f, op);
        if (dir == nullptr || dir[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": dir is null or empty");
        }
        if (name == nullptr || name[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": name is null or empty");
        }
        if (nbins <= 0) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) +
                                    ": nbins must be > 0 (got " +
                                    std::to_string(nbins) + ")");
        }
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": invalid axis range [" +
                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
        }
        if (contents == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": contents is null");
        }

        ResultWriteCtx ctx(h, op);
        try {
            TDirectory* d = ctx.ensure_dir(dir);
            if (d != nullptr) {
                if (!d->cd()) {
                    ctx.note(std::string("cannot cd to directory '") + dir + "'");
                } else {
                    std::unique_ptr<TH1F> hist(
                        new TH1F(name, "", nbins, lo, hi));
                    for (int b = 0; b < nbins; ++b) {
                        hist->SetBinContent(b + 1, contents[b]);
                    }
                    const Int_t written =
                        hist->Write(name, TObject::kOverwrite);
                    if (written <= 0) {
                        ctx.note("TH1F::Write returned " +
                                 std::to_string(written));
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_hist2(rootio_result* f,
                              const char* dir, const char* name,
                              int nx, double lox, double hix,
                              int ny, double loy, double hiy,
                              const double* contents_y_fast,
                              char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_hist2";
        rootio_result* h = require_result(f, op);
        if (dir == nullptr || dir[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": dir is null or empty");
        }
        if (name == nullptr || name[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": name is null or empty");
        }
        if (nx <= 0 || ny <= 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": nx/ny must be > 0 (got nx=" +
                    std::to_string(nx) + ", ny=" + std::to_string(ny) + ")");
        }
        if (!std::isfinite(lox) || !std::isfinite(hix) || !(lox < hix) ||
            !std::isfinite(loy) || !std::isfinite(hiy) || !(loy < hiy)) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": invalid axis ranges x=[" +
                    std::to_string(lox) + ", " + std::to_string(hix) +
                    "], y=[" + std::to_string(loy) + ", " +
                    std::to_string(hiy) + "]");
        }
        if (contents_y_fast == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": contents is null");
        }

        ResultWriteCtx ctx(h, op);
        try {
            TDirectory* d = ctx.ensure_dir(dir);
            if (d != nullptr) {
                if (!d->cd()) {
                    ctx.note(std::string("cannot cd to directory '") + dir + "'");
                } else {
                    std::unique_ptr<TH2F> hist(
                        new TH2F(name, "", nx, lox, hix, ny, loy, hiy));
                    for (int ix = 0; ix < nx; ++ix) {
                        for (int iy = 0; iy < ny; ++iy) {
                            const std::size_t k =
                                static_cast<std::size_t>(ix) *
                                    static_cast<std::size_t>(ny) +
                                static_cast<std::size_t>(iy);
                            hist->SetBinContent(ix + 1, iy + 1,
                                                contents_y_fast[k]);
                        }
                    }
                    const Int_t written =
                        hist->Write(name, TObject::kOverwrite);
                    if (written <= 0) {
                        ctx.note("TH2F::Write returned " +
                                 std::to_string(written));
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_matrix(rootio_result* f,
                               const char* name, int n,
                               const double* values_row_major,
                               char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_matrix";
        rootio_result* h = require_result(f, op);
        if (name == nullptr || name[0] == '\0') {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": name is null or empty");
        }
        if (n <= 0) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": n must be > 0 (got " +
                                    std::to_string(n) + ")");
        }
        if (values_row_major == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": values_row_major is null");
        }

        ResultWriteCtx ctx(h, op);
        try {
            if (ctx.cd_file()) {
                TMatrixD mat(n, n);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        mat[i][j] =
                            values_row_major[static_cast<std::size_t>(i) *
                                                 static_cast<std::size_t>(n) +
                                             static_cast<std::size_t>(j)];
                    }
                }
                const Int_t written = mat.Write(name);
                if (written <= 0) {
                    ctx.note("TMatrixD::Write returned " +
                             std::to_string(written));
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

int rootio_result_write_integrals(rootio_result* f,
                                  double N_rec, double W_rec,
                                  double N_gen, double W_gen,
                                  int n_partials,
                                  char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_result_write_integrals";
        rootio_result* h = require_result(f, op);
        if (n_partials < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": n_partials must be >= 0 (got " +
                    std::to_string(n_partials) + ")");
        }

        // Branch address variables must outlive the TTree.
        double n_rec = N_rec;
        double w_rec = W_rec;
        double n_gen = N_gen;
        double w_gen = W_gen;
        int npartials = n_partials;

        ResultWriteCtx ctx(h, op);
        try {
            if (ctx.cd_file()) {
                std::unique_ptr<TTree> tree(new TTree(
                    "integrals",
                    "sum of weights and coherent totals of the interference matrices"));
                bool branches_ok = true;
                if (tree->Branch("N_rec", &n_rec, "N_rec/D") == nullptr ||
                    tree->Branch("W_rec", &w_rec, "W_rec/D") == nullptr ||
                    tree->Branch("N_gen", &n_gen, "N_gen/D") == nullptr ||
                    tree->Branch("W_gen", &w_gen, "W_gen/D") == nullptr ||
                    tree->Branch("npartials", &npartials, "npartials/I") ==
                        nullptr) {
                    ctx.note("failed to create integrals branches");
                    branches_ok = false;
                }
                if (branches_ok) {
                    const Int_t nbytes = tree->Fill();
                    if (nbytes <= 0) {
                        ctx.note("TTree::Fill returned " +
                                 std::to_string(nbytes));
                    } else {
                        const Int_t written = tree->Write();
                        if (written <= 0) {
                            ctx.note("TTree::Write returned " +
                                     std::to_string(written));
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            ctx.note(std::string("exception: ") + e.what());
        } catch (...) {
            ctx.note("unknown C++ exception");
        }
        return ctx.finish(err, errcap);
    });
}

/* ---- TGenPhaseSpace ---- */

int rootio_tgen_create(double mother_mass,
                       const double* daughter_masses, int n_daughters,
                       uint64_t seed,
                       rootio_tgen** out,
                       char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_tgen_create";
        if (out == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out handle pointer is null");
        }
        *out = nullptr;
        if (n_daughters < 2) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": at least 2 final-state particles are required (got " +
                    std::to_string(n_daughters) + ")");
        }
        if (n_daughters > ROOTIO_MAX_FINAL_STATES) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": TGenPhaseSpace supports at most " +
                    std::to_string(ROOTIO_MAX_FINAL_STATES) +
                    " final-state particles (got " +
                    std::to_string(n_daughters) + ")");
        }
        if (daughter_masses == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": daughter_masses is null");
        }
        if (!std::isfinite(mother_mass) || mother_mass <= 0.0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": mother_mass must be finite and > 0 (got " +
                    std::to_string(mother_mass) + ")");
        }
        std::vector<double> masses(static_cast<std::size_t>(n_daughters), 0.0);
        for (int i = 0; i < n_daughters; ++i) {
            const double m = daughter_masses[i];
            if (!std::isfinite(m) || m < 0.0) {
                throw RootioFailure(
                    ROOTIO_EINVAL,
                    std::string(op) + ": daughter_masses[" + std::to_string(i) +
                        "] must be finite and >= 0 (got " +
                        std::to_string(m) + ")");
            }
            masses[static_cast<std::size_t>(i)] = m;
        }

        ErrorCapture cap;
        std::unique_ptr<TGenPhaseSpace> gen(new TGenPhaseSpace());
        TLorentzVector p4(0.0, 0.0, 0.0, mother_mass);
        if (!gen->SetDecay(p4, n_daughters, masses.data())) {
            std::string msg =
                std::string(op) +
                ": TGenPhaseSpace::SetDecay failed (mother mass " +
                std::to_string(mother_mass) +
                " GeV may be below the final-state threshold)";
            if (cap.count > 0) msg += ": " + cap.summary_text();
            throw RootioFailure(ROOTIO_EINVAL, msg);
        }
        if (gen->GetNt() != n_daughters) {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                std::string(op) +
                    ": TGenPhaseSpace::SetDecay produced unexpected multiplicity (got " +
                    std::to_string(gen->GetNt()) + ", expected " +
                    std::to_string(n_daughters) + ")");
        }
        const double wtmax = gen->GetWtMax();
        if (!(wtmax > 0.0) || !std::isfinite(wtmax)) {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                std::string(op) + ": invalid TGenPhaseSpace::GetWtMax() (" +
                    std::to_string(wtmax) + ")");
        }
        if (cap.count > 0) {
            throw RootioFailure(
                ROOTIO_ERUNTIME,
                std::string(op) + ": ROOT reported error(s) during creation: " +
                    cap.summary_text());
        }

        std::unique_ptr<rootio_tgen> handle(new rootio_tgen());
        handle->gen = std::move(gen);
        handle->masses = std::move(masses);
        handle->mother_mass = mother_mass;
        handle->n_daughters = n_daughters;
        handle->wtmax = wtmax;
        handle->base_seed = seed;
        handle->batch_counter = 0;
        handle->rng.reset(new TRandom3());
        handle->rng->SetSeed(
            static_cast<ULong_t>(effective_tgen_seed(seed)));
        handle->last_swapped = 0;
        handle->last_restored = 0;
        handle->restore_count = 0;
        *out = handle.release();
        return ROOTIO_OK;
    });
}

int rootio_tgen_set_seed(rootio_tgen* h, uint64_t seed,
                         char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_tgen_set_seed";
        if (h == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": tgen handle is null");
        }
        h->base_seed = seed;
        h->batch_counter = 0;
        if (!h->rng) {
            throw RootioFailure(ROOTIO_ERUNTIME,
                                std::string(op) + ": tgen RNG is not initialized");
        }
        h->rng->SetSeed(static_cast<ULong_t>(effective_tgen_seed(seed)));
        return ROOTIO_OK;
    });
}

int rootio_tgen_weight_max(rootio_tgen* h, double* out_max,
                           char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_tgen_weight_max";
        if (h == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": tgen handle is null");
        }
        if (out_max == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out_max is null");
        }
        *out_max = h->wtmax;
        return ROOTIO_OK;
    });
}

int rootio_tgen_generate(rootio_tgen* h, int64_t n_events,
                         double* out_momenta, double* out_base_weights,
                         int64_t* out_trials,
                         char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_tgen_generate";
        if (h == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": tgen handle is null");
        }
        if (out_trials == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out_trials is null");
        }
        *out_trials = 0;
        if (n_events < 0) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) + ": n_events must be >= 0 (got " +
                    std::to_string(n_events) + ")");
        }
        if (n_events > 0 && out_momenta == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out_momenta is null");
        }
        if (n_events > 0 && out_base_weights == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": out_base_weights is null");
        }

        // n_events == 0: no swap, no SetDecay/Generate, restore_count unchanged.
        if (n_events == 0) {
            h->last_swapped = 0;
            h->last_restored = 1;
            *out_trials = 0;
            return ROOTIO_OK;
        }
        if (!h->gen || !h->rng) {
            throw RootioFailure(ROOTIO_ERUNTIME,
                                std::string(op) + ": tgen handle is not initialized");
        }
        const int nf = h->n_daughters;
        if (nf < 2 || nf > ROOTIO_MAX_FINAL_STATES) {
            throw RootioFailure(ROOTIO_ERUNTIME,
                                std::string(op) + ": invalid daughter count");
        }
        const uint64_t max_events =
            std::numeric_limits<std::size_t>::max() /
            (static_cast<uint64_t>(nf) * 4ull);
        if (static_cast<uint64_t>(n_events) > max_events) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": n_events too large");
        }

        ErrorCapture cap;
        const UInt_t caller_seed_before =
            gRandom != nullptr ? gRandom->GetSeed() : 0U;
        TRandom* const caller = gRandom;
        bool swapped_ok = false;
        bool restored_ok = false;
        bool failed = false;
        int failure_code = ROOTIO_ERUNTIME;
        std::string failure_msg;

        {
            GRandomSwapGuard guard(caller, h->rng.get());
            try {
                swapped_ok = (gRandom == h->rng.get());

                // TGenPhaseSpace::SetDecay does not use gRandom, but keep it
                // inside the guard like TGenPhaseSpaceSource does.
                TLorentzVector p4(0.0, 0.0, 0.0, h->mother_mass);
                if (!h->gen->SetDecay(p4, nf, h->masses.data())) {
                    throw RootioFailure(
                        ROOTIO_ERUNTIME,
                        std::string(op) +
                            ": TGenPhaseSpace::SetDecay failed for batch generation");
                }

                for (int64_t i = 0; i < n_events; ++i) {
                    const double w = h->gen->Generate();
                    out_base_weights[static_cast<std::size_t>(i)] = w;
                    double* dst =
                        out_momenta + static_cast<std::size_t>(i) *
                                          static_cast<std::size_t>(nf) * 4;
                    for (int a = 0; a < nf; ++a) {
                        const TLorentzVector* p = h->gen->GetDecay(a);
                        if (p == nullptr) {
                            throw RootioFailure(
                                ROOTIO_ERUNTIME,
                                std::string(op) +
                                    ": TGenPhaseSpace::GetDecay returned null at event " +
                                    std::to_string(i));
                        }
                        dst[4 * a + 0] = p->E();
                        dst[4 * a + 1] = p->Px();
                        dst[4 * a + 2] = p->Py();
                        dst[4 * a + 3] = p->Pz();
                    }
                }
                swapped_ok = swapped_ok && (gRandom == h->rng.get());
                *out_trials = n_events;
                guard.restore();
                restored_ok = guard.callerPreserved(caller_seed_before);
                ++h->batch_counter;

                if (cap.count > 0) {
                    throw RootioFailure(
                        ROOTIO_ERUNTIME,
                        std::string(op) +
                            ": ROOT reported error(s) during generation: " +
                            cap.summary_text());
                }
                validate_generated_batch(h, n_events, out_momenta,
                                         out_base_weights);
            } catch (const RootioFailure& e) {
                failed = true;
                failure_code = e.code;
                failure_msg = e.what();
            } catch (const std::exception& e) {
                failed = true;
                failure_code = ROOTIO_ERUNTIME;
                failure_msg = std::string(op) + ": " + e.what();
            } catch (...) {
                failed = true;
                failure_code = ROOTIO_ERUNTIME;
                failure_msg = std::string(op) + ": unknown C++ exception";
            }
            guard.restore();
            if (failed) {
                // Diagnostics must be updated before returning a nonzero code.
                h->last_swapped = swapped_ok ? 1 : 0;
                h->last_restored =
                    guard.callerPreserved(caller_seed_before) ? 1 : 0;
                ++h->restore_count;
            }
        }

        if (failed) {
            if (cap.count > 0) {
                const std::string cap_text = cap.summary_text();
                if (failure_msg.find(cap_text) == std::string::npos) {
                    if (!failure_msg.empty()) failure_msg += "; ";
                    failure_msg += "ROOT errors: " + cap_text;
                }
            }
            throw RootioFailure(failure_code, failure_msg);
        }

        h->last_swapped = swapped_ok ? 1 : 0;
        h->last_restored = restored_ok ? 1 : 0;
        ++h->restore_count;
        return ROOTIO_OK;
    });
}

int rootio_tgen_diagnostics(const rootio_tgen* h,
                            int* last_swapped, int* last_restored,
                            uint64_t* restore_count,
                            char* err, std::size_t errcap)
{
    return rootio_call(err, errcap, [&]() -> int {
        const char* op = "rootio_tgen_diagnostics";
        if (h == nullptr) {
            throw RootioFailure(ROOTIO_EINVAL,
                                std::string(op) + ": tgen handle is null");
        }
        if (last_swapped == nullptr || last_restored == nullptr ||
            restore_count == nullptr) {
            throw RootioFailure(
                ROOTIO_EINVAL,
                std::string(op) +
                    ": last_swapped/last_restored/restore_count output is null");
        }
        *last_swapped = h->last_swapped;
        *last_restored = h->last_restored;
        *restore_count = h->restore_count;
        return ROOTIO_OK;
    });
}

void rootio_tgen_destroy(rootio_tgen** h)
{
    if (h == nullptr) return;
    std::lock_guard<std::recursive_mutex> lock(rootio_mutex());
    try {
        if (*h == nullptr) return;
        rootio_tgen* handle = *h;
        *h = nullptr;
        delete handle;
    } catch (...) {
        // *h was already set to NULL; swallow everything.
    }
}

}  // extern "C"
