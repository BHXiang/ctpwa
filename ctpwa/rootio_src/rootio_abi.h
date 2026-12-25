/* ctpwa/rootio_src/rootio_abi.h — rootio v2 C ABI（主扩展与 rootio.so 之间的唯一接口）
 *
 * 设计约束（见 doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §5）：
 *   - 只跨边界传 POD / 原始缓冲区 / 不透明句柄；不传 std::string / std::vector /
 *     ROOT 类型 / C++ 异常。
 *   - 所有 extern "C" 函数内部 catch(...)，错误通过返回码 + err 缓冲区返回。
 *   - 句柄由 rootio 分配，由 *_close / *_destroy 释放；close/destroy 采用 T** 形式，
 *     幂等并把 *p 置 NULL。
 *   - 布局约定：四动量 (E, px, py, pz) float64；树多分支输出 [event][branch][4]；
 *     矩阵行主序；hist2 内容 [ix*ny + iy]（y 变化最快，与 FitPlot 一致）。
 *
 * 本头文件同时由 rootio.cpp（实现）、C++ facade（dlsym 函数表）与独立测试使用。
 * ABI 主版本变更必须同步 bump ROOTIO_ABI_VERSION / ROOTIO_ABI_MAJOR。
 */
#ifndef CTPWA_ROOTIO_ABI_H
#define CTPWA_ROOTIO_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ROOTIO_ABI_VERSION "rootio-abi/2.0"
#define ROOTIO_ABI_MAJOR 2
#define ROOTIO_PROTOCOL_VERSION 1
#define ROOTIO_MAX_FINAL_STATES 18

/* 统一错误码：0 成功，负值失败；err/errcap 写入 NUL 结尾的文本（可截断）。 */
enum {
    ROOTIO_OK = 0,
    ROOTIO_EINVAL = -1,     /* 参数/布局非法 */
    ROOTIO_EIO = -2,        /* 文件/ROOT I/O 失败 */
    ROOTIO_ENOTFOUND = -3,  /* 文件/树/分支/对象不存在 */
    ROOTIO_ETYPE = -4,      /* 分支/类型不匹配 */
    ROOTIO_EWRITE = -5,     /* 写文件/对象/落盘失败 */
    ROOTIO_ERUNTIME = -6,   /* 其他运行期错误（含内部异常转译） */
    ROOTIO_EABI = -7        /* ABI/版本/已加载 ROOT 冲突 */
};

/* ---- 版本、健康检查与诊断 ---- */
const char* rootio_abi_version(void);          /* 如 "rootio-abi/2.0" */
int         rootio_abi_major(void);            /* 2 */
const char* rootio_root_build_version(void);   /* 编译时 ROOT_RELEASE */
const char* rootio_runtime_root_version(void); /* 运行时 gROOT->GetVersion() */
int rootio_runtime_libcore_path(char* out, size_t cap,
                                char* err, size_t errcap);
/* 显式触发 TROOT/Cling 初始化并做最小自检；成功可缓存。 */
int rootio_check(char* err, size_t errcap);

/* ---- 输入读取（rootio_reader） ---- */
typedef struct rootio_reader rootio_reader;

/* path 由 facade 规范化为绝对路径；tree 为空/不存在 -> ROOTIO_ENOTFOUND。 */
int rootio_reader_open(const char* path, const char* tree,
                       rootio_reader** out,
                       char* err, size_t errcap);
int rootio_reader_entries(rootio_reader* r, int64_t* out_entries,
                          char* err, size_t errcap);

/* 批量读 n_branches 个 TLorentzVector 分支；out 布局 [event][branch][4] (E,px,py,pz)。
 * offset/count 为事件范围；count 必须满足 offset/count >= 0 且 offset+count <= entries。 */
int rootio_reader_read_tlv_block(rootio_reader* r,
                                 const char* const* branches, int n_branches,
                                 int64_t offset, int64_t count,
                                 double* out,
                                 char* err, size_t errcap);

/* 读一个数值分支为 double（兼容 Float_t/Double_t/整型叶，不裸用 double* 接 Float_t）。 */
int rootio_reader_read_double(rootio_reader* r, const char* branch,
                              int64_t offset, int64_t count, double* out,
                              char* err, size_t errcap);

/* 幂等关闭：传 NULL 或 *r == NULL 为安全 no-op。 */
void rootio_reader_close(rootio_reader** r);

/* ---- 事件写出（mc 树） ---- */
/* branches[i] 为末态分支名；momenta 布局 [event][branch][4] (E,px,py,pz)。
 * weights 为 NULL 则不写 weight 分支；非 NULL 时写 [n_events] double。
 * n_events == 0 仍创建空树/文件。 */
int rootio_write_mc_events(const char* path,
                           const char* tree_name, const char* tree_title,
                           const char* const* branches, int n_branches,
                           int64_t n_events, const double* momenta,
                           const double* weights,
                           char* err, size_t errcap);

/* ---- 结果文件（rootio_result） ---- */
typedef struct rootio_result rootio_result;

typedef struct rootio_saved_weight {
    uint32_t struct_size;       /* 必须 >= sizeof(rootio_saved_weight) */
    uint32_t flags;             /* 备用，当前必须为 0 */
    const char* tree_title;     /* 如 "fitting result weights" */
    int64_t n_events;
    const double* total_weight; /* [n_events] */
    int n_partials;
    const char* const* partial_branch_names; /* [n_partials] 完整分支名 */
    const double* partials;     /* [n_partials][n_events]，p-major */
    int n_pairs;
    const char* const* pair_branch_names; /* [n_pairs] 或 NULL */
    const double* pair_weights; /* [n_pairs][n_events] q-major，或 NULL */
    int n_mom;
    const char* const* mom_names; /* [n_mom] */
    const double* momenta;      /* [n_events][n_mom][4]，event-major */
} rootio_saved_weight;

/* mode: NULL/"RECREATE" 新建覆盖；"UPDATE" 打开已存在文件（不存在必须报错）。 */
int rootio_result_open(const char* path, const char* mode,
                       rootio_result** out,
                       char* err, size_t errcap);
/* 幂等 close：flush/close 并置 *f = NULL；写盘阶段错误返回 ROOTIO_EWRITE。 */
int rootio_result_close(rootio_result** f, char* err, size_t errcap);

int rootio_result_write_legends(rootio_result* f,
                                const char* const* legends, int n_legends,
                                char* err, size_t errcap);

int rootio_result_write_saved_weight(rootio_result* f,
                                     const rootio_saved_weight* sw,
                                     char* err, size_t errcap);

int rootio_result_write_axis_labels(rootio_result* f,
                                    const char* dir,
                                    const char* xlabel, const char* ylabel,
                                    char* err, size_t errcap);

int rootio_result_write_hist1(rootio_result* f,
                              const char* dir, const char* name,
                              int nbins, double lo, double hi,
                              const double* contents,
                              char* err, size_t errcap);

/* contents_y_fast 布局：索引 k = ix * ny + iy（iy 变化最快）。 */
int rootio_result_write_hist2(rootio_result* f,
                              const char* dir, const char* name,
                              int nx, double lox, double hix,
                              int ny, double loy, double hiy,
                              const double* contents_y_fast,
                              char* err, size_t errcap);

int rootio_result_write_matrix(rootio_result* f,
                               const char* name, int n,
                               const double* values_row_major,
                               char* err, size_t errcap);

int rootio_result_write_integrals(rootio_result* f,
                                  double N_rec, double W_rec,
                                  double N_gen, double W_gen,
                                  int n_partials,
                                  char* err, size_t errcap);

/* ---- TGenPhaseSpace 句柄（rootio_tgen） ---- */
typedef struct rootio_tgen rootio_tgen;

int rootio_tgen_create(double mother_mass,
                       const double* daughter_masses, int n_daughters,
                       uint64_t seed,
                       rootio_tgen** out,
                       char* err, size_t errcap);

int rootio_tgen_set_seed(rootio_tgen* h, uint64_t seed,
                         char* err, size_t errcap);
int rootio_tgen_weight_max(rootio_tgen* h, double* out_max,
                           char* err, size_t errcap);

/* 生成 n_events 个候选；out_momenta [n_events][n_daughters][4] (E,px,py,pz)；
 * out_base_weights [n_events]；out_trials 为本次消耗的 Generate 次数。
 * 失败返回前已更新句柄内 diagnostics 字段。 */
int rootio_tgen_generate(rootio_tgen* h, int64_t n_events,
                         double* out_momenta, double* out_base_weights,
                         int64_t* out_trials,
                         char* err, size_t errcap);

int rootio_tgen_diagnostics(const rootio_tgen* h,
                            int* last_swapped, int* last_restored,
                            uint64_t* restore_count,
                            char* err, size_t errcap);

void rootio_tgen_destroy(rootio_tgen** h);

#ifdef __cplusplus
}
#endif

#endif /* CTPWA_ROOTIO_ABI_H */
