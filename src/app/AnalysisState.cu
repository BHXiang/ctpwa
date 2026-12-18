// src/app/AnalysisState.cu — θ/A/Gram 状态协议与 FitSnapshot 实现（M2 / Phase 2B）
//
// 见 include/app/AnalysisState.h 与 include/app/FitSnapshot.h。本翻译单元的边界：
//   * 只做状态/版本/异常失效/只读视图；不启动 kernel、不计算 Gram 尺寸公式；
//     A/Gram 的实际重算由 analysis 注入的 FitAmplitudeOps 完成；
//   * 正常释放路径释放 state 拥有的缓存；退出期 CUDA 上下文已销毁时只 disarm
//     （Gram 缓冲直接 disarm；MultiGpuStorage 无 disarm()，放弃释放由驱动回收），
//     与 analysis::release()/DevBuffer::disarm() 的既有约定一致；
//   * 非线程安全；FitSnapshot 只允许存在于同步调用栈，不能存入长期对象/异步任务；
//     FitSnapshot 除 state 弱令牌外还记录 EventData 生命周期弱令牌，events() 在
//     解引用前校验（EventData 析构/release/move 后抛 std::logic_error 而非 UAF）。
#include <AnalysisState.h>
#include <FitSnapshot.h>
#include <EventData.h>

#include <DeviceGuard.h>   // ctpwa::ensure_device

#include <cuda_runtime.h>  // cudaGetDevice / cudaFree（退出期上下文探针）

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ctpwa {

// 弱令牌：只用于判断 AnalysisState 是否仍存活（快照持 weak_ptr，不延长生命周期）。
struct StateEpoch {
    int reserved = 0;
};

namespace {

// 退出期探针：上下文仍可用才允许释放设备缓存；否则只 disarm/放弃释放。
bool probe_context(int* saved_dev) noexcept
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (saved_dev) *saved_dev = dev;
    if (cudaFree(nullptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// n_theta==0 的规范化空 θ 张量（已定义、float64、CPU 空向量，仅作占位；
// n_theta==0 时 ops 不应读取其数据）。
torch::Tensor make_empty_theta()
{
    return torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64)
                                  .device(torch::kCPU));
}

// 输入校验（调用 ops 之前完成；只校验 dtype/dim/numel，设备位置由 analysis
// wrapper / ops 负责，见设计 §3.3）。失败抛 std::invalid_argument。
void validate_theta_tensor(int n_theta, const torch::Tensor& theta_dev, const char* what)
{
    if (n_theta > 0) {
        if (!theta_dev.defined()) {
            throw std::invalid_argument(
                std::string("AnalysisState::") + what +
                ": theta tensor is undefined (expected float64[" +
                std::to_string(n_theta) + "])");
        }
        if (theta_dev.scalar_type() != torch::kFloat64) {
            throw std::invalid_argument(
                std::string("AnalysisState::") + what + ": theta dtype must be float64");
        }
        if (theta_dev.dim() != 1) {
            throw std::invalid_argument(
                std::string("AnalysisState::") + what +
                ": theta must be a 1-D tensor");
        }
        if (theta_dev.numel() != static_cast<int64_t>(n_theta)) {
            throw std::invalid_argument(
                std::string("AnalysisState::") + what + ": theta numel mismatch (got " +
                std::to_string(theta_dev.numel()) + ", expected " +
                std::to_string(n_theta) + ")");
        }
        return;
    }

    // n_theta == 0：允许 undefined 或空的 float64 张量。
    if (!theta_dev.defined()) return;
    if (theta_dev.scalar_type() != torch::kFloat64) {
        throw std::invalid_argument(
            std::string("AnalysisState::") + what +
            ": theta dtype must be float64 when provided");
    }
    if (theta_dev.numel() != 0) {
        throw std::invalid_argument(
            std::string("AnalysisState::") + what +
            ": theta must be empty when n_theta==0 (got numel " +
            std::to_string(theta_dev.numel()) + ")");
    }
}

}  // namespace

// ============================================================================
// AnalysisState::Impl
// ============================================================================

struct AnalysisState::Impl {
    FitAmplitudeOps ops;
    int n_theta = 0;
    bool adopted = false;
    bool initialized = false;
    bool released = false;

    // 缓存经 unique_ptr 持有：正常释放走 reset()（DevBuffer 按所属设备释放）；
    // 退出期上下文失效时 Gram 直接 disarm、A 放弃释放（见 release()）。
    std::unique_ptr<AmplitudeCache> amps;
    std::unique_ptr<GramCache> gram;

    torch::Tensor theta;
    mutable std::vector<double> theta_host;
    mutable bool theta_host_valid = false;

    bool theta_valid = false;
    bool amp_ready = false;
    bool df_ready = false;
    bool gram_ready = false;

    uint64_t theta_version = 0;
    uint64_t amp_version = 0;
    uint64_t gram_version = 0;
    uint64_t epoch = 0;

    std::shared_ptr<const StateEpoch> token;

    Impl() : token(std::make_shared<StateEpoch>()) {}
    ~Impl() { release(); }

    // ensureAmplitudes 的 ops 抛错路径：θ 不再可信 → 清全部 ready/θ 缓存；
    // amp/gram 内容可能部分写 → 两者版本++；epoch++；theta_version 不变。
    static void fail_after_amp_error(Impl& imp)
    {
        imp.theta = torch::Tensor();
        imp.theta_host.clear();
        imp.theta_host_valid = false;
        imp.theta_valid = false;
        imp.amp_ready = false;
        imp.df_ready = false;
        imp.gram_ready = false;
        imp.amp_version++;
        imp.gram_version++;
        imp.epoch++;
    }

    // ensureGram 的失败路径：gram_version++/epoch++/gram_ready=false；
    // 若前置 A 无效（amps_invalid=true）则清全部 ready 与 θ 缓存，A 版本不变。
    static void fail_after_gram_error(Impl& imp, bool amps_invalid)
    {
        imp.gram_ready = false;
        imp.gram_version++;
        imp.epoch++;
        if (amps_invalid) {
            imp.theta = torch::Tensor();
            imp.theta_host.clear();
            imp.theta_host_valid = false;
            imp.theta_valid = false;
            imp.amp_ready = false;
            imp.df_ready = false;
        }
    }

    void release() noexcept
    {
        if (released) return;
        epoch++;
        theta_version++;
        amp_version++;
        gram_version++;
        theta_valid = false;
        amp_ready = false;
        df_ready = false;
        gram_ready = false;
        theta = torch::Tensor();
        theta_host.clear();
        theta_host_valid = false;
        ops = FitAmplitudeOps{};

        const bool has_device_cache = (amps != nullptr) || (gram != nullptr);
        if (has_device_cache) {
            int saved_dev = 0;
            const bool ctx_ok = probe_context(&saved_dev);
            if (ctx_ok) {
                amps.reset();
                gram.reset();
                ctpwa::ensure_device(saved_dev);
            } else {
                if (gram) {
                    gram->d_phsp_matrix.disarm();
                    gram->d_phsp_matrix_double.disarm();
                    gram.reset();
                }
                if (amps) {
                    // 上下文已销毁且 MultiGpuStorage 无 disarm()：放弃所有权，
                    // 由驱动在上下文销毁时回收，避免对失效上下文 cudaFree。
                    (void)amps.release();
                }
            }
        }
        initialized = false;
        released = true;
    }
};

// ============================================================================
// AnalysisState
// ============================================================================

AnalysisState::AnalysisState() : impl_(std::make_unique<Impl>()) {}
AnalysisState::~AnalysisState() = default;

bool AnalysisState::initialized() const
{
    return impl_ && impl_->adopted && impl_->initialized && !impl_->released;
}

bool AnalysisState::hasFreeTheta() const
{
    return impl_ && impl_->n_theta > 0;
}

int AnalysisState::nTheta() const
{
    return impl_ ? impl_->n_theta : 0;
}

void AnalysisState::adoptCaches(AmplitudeCache amps, GramCache gram,
                                torch::Tensor initial_theta_dev, FitAmplitudeOps ops)
{
    Impl& imp = *impl_;
    if (imp.released) {
        throw std::logic_error(
            "AnalysisState::adoptCaches: state has been released");
    }
    if (imp.adopted) {
        throw std::logic_error(
            "AnalysisState::adoptCaches: caches already adopted");
    }
    if (ops.n_theta < 0) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: ops.n_theta must be >= 0");
    }
    if (!ops.recompute_resident) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: ops.recompute_resident is empty");
    }
    // 非流式模式必须提供 Gram 重建；phsp_freed 模式不允许运行期从常驻 A 重建，
    // rebuild_gram 可留空（ensureGram 会在调用前按 phsp_freed 规则抛错）。
    if (!ops.rebuild_gram && !amps.phsp_freed) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: ops.rebuild_gram is empty "
            "(required unless phsp_freed)");
    }
    if (amps.n_amplitudes < 0 || amps.n_polar < 0) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: negative amplitude cache dimensions");
    }
    if (!gram.d_phsp_matrix) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: GramCache.d_phsp_matrix is not allocated");
    }
    if (amps.phsp_freed && !gram.d_phsp_matrix_double) {
        throw std::invalid_argument(
            "AnalysisState::adoptCaches: phsp_freed cache requires "
            "GramCache.d_phsp_matrix_double");
    }
    validate_theta_tensor(ops.n_theta, initial_theta_dev, "adoptCaches");

    // ---- 校验全部通过后才开始接管/修改状态 ----
    torch::Tensor theta_owned = initial_theta_dev.defined()
        ? initial_theta_dev.detach().clone().contiguous()
        : make_empty_theta();

    // 先建两个 unique_ptr（可能抛 bad_alloc；此时 state 尚未改动，传入缓存由局部
    // 对象销毁并释放）。
    auto new_amps = std::make_unique<AmplitudeCache>(std::move(amps));
    auto new_gram = std::make_unique<GramCache>(std::move(gram));

    imp.amps = std::move(new_amps);
    imp.gram = std::move(new_gram);
    imp.ops = std::move(ops);
    imp.n_theta = imp.ops.n_theta;
    imp.theta = std::move(theta_owned);
    imp.theta_host.clear();
    imp.theta_host_valid = false;
    imp.theta_valid = true;
    imp.amp_ready = true;
    imp.df_ready = (imp.n_theta == 0);
    imp.gram_ready = true;
    imp.theta_version = 1;
    imp.amp_version = 1;
    imp.gram_version = 1;
    imp.epoch = 1;
    imp.adopted = true;
    imp.initialized = true;
}

bool AnalysisState::ensureAmplitudes(const torch::Tensor& theta_dev)
{
    Impl& imp = *impl_;
    if (!imp.adopted || imp.released || !imp.ops.recompute_resident || !imp.amps) {
        throw std::logic_error(
            "AnalysisState::ensureAmplitudes: state not initialized");
    }

    // 输入校验在调用 ops 之前完成；失败时旧状态完全不变。
    validate_theta_tensor(imp.n_theta, theta_dev, "ensureAmplitudes");

    if (imp.n_theta == 0) {
        if (imp.amp_ready && imp.df_ready) return false;
        // 失效恢复：传规范化空 θ 张量；ops 负责原地重新物化 A。
        torch::Tensor empty_theta = imp.theta.defined() ? imp.theta : make_empty_theta();
        try {
            imp.ops.recompute_resident(empty_theta, *imp.amps);
        } catch (...) {
            Impl::fail_after_amp_error(imp);
            throw;
        }
        imp.theta = std::move(empty_theta);
        imp.theta_host.clear();
        imp.theta_host_valid = false;
        imp.theta_valid = true;
        imp.amp_ready = true;
        imp.df_ready = true;
        imp.gram_ready = false;
        imp.amp_version++;
        imp.epoch++;
        return true;
    }

    // n_theta > 0：保守重算（不做逐轮 D2H θ 比较）。先在 ops 之外克隆 θ，保证
    // 克隆失败时不会有任何状态变更。
    torch::Tensor next_theta = theta_dev.detach().clone().contiguous();
    try {
        imp.ops.recompute_resident(next_theta, *imp.amps);
    } catch (...) {
        Impl::fail_after_amp_error(imp);
        throw;
    }

    imp.theta = std::move(next_theta);
    imp.theta_host.clear();
    imp.theta_host_valid = false;
    imp.theta_valid = true;
    imp.amp_ready = true;
    imp.df_ready = true;
    imp.gram_ready = false;
    imp.theta_version++;
    imp.amp_version++;
    imp.epoch++;
    return true;
}

void AnalysisState::ensureGram()
{
    Impl& imp = *impl_;
    if (!imp.adopted || imp.released || !imp.amps || !imp.gram) {
        throw std::logic_error(
            "AnalysisState::ensureGram: state not initialized");
    }
    if (imp.gram_ready) return;   // 已就绪：no-op（不推进版本/epoch）

    if (!imp.theta_valid || !imp.amp_ready) {
        Impl::fail_after_gram_error(imp, /*amps_invalid=*/true);
        throw std::logic_error(
            "AnalysisState::ensureGram: resident amplitudes are not valid");
    }
    if (imp.amps->phsp_freed) {
        // 流式 phsp 的 Gram 只能在构造期从 phsp 批构建，不能从常驻 A 重建。
        Impl::fail_after_gram_error(imp, /*amps_invalid=*/false);
        throw std::logic_error(
            "AnalysisState::ensureGram: phsp_freed streaming Gram cannot be rebuilt "
            "from resident amplitudes");
    }
    if (!imp.ops.rebuild_gram) {
        // 非流式 adopt 已保证非空；此处仅作防御（不改变已就绪状态）。
        throw std::logic_error(
            "AnalysisState::ensureGram: ops.rebuild_gram is empty");
    }

    try {
        imp.ops.rebuild_gram(*imp.amps, *imp.gram);
    } catch (...) {
        Impl::fail_after_gram_error(imp, /*amps_invalid=*/false);
        throw;
    }

    imp.gram_ready = true;
    imp.gram_version++;
    imp.epoch++;
}

const torch::Tensor& AnalysisState::theta() const
{
    const Impl& imp = *impl_;
    if (!imp.theta_valid || !imp.theta.defined()) {
        throw std::logic_error("AnalysisState::theta: theta is not valid");
    }
    return imp.theta;
}

const std::vector<double>& AnalysisState::thetaHost() const
{
    const Impl& imp = *impl_;
    if (!imp.theta_valid) {
        throw std::logic_error("AnalysisState::thetaHost: theta is not valid");
    }
    if (imp.theta_host_valid) return imp.theta_host;

    std::vector<double> host(static_cast<std::size_t>(imp.n_theta));
    if (imp.n_theta > 0) {
        if (!imp.theta.defined()) {
            throw std::logic_error(
                "AnalysisState::thetaHost: recorded theta tensor is undefined");
        }
        // lazy D2H：仅冷路径/输出路径使用；禁止在 NLL 热路径调用。
        torch::Tensor cpu = imp.theta.detach().to(torch::kCPU).contiguous();
        if (cpu.scalar_type() != torch::kFloat64 ||
            cpu.numel() != static_cast<int64_t>(imp.n_theta)) {
            throw std::logic_error(
                "AnalysisState::thetaHost: recorded theta tensor is corrupt");
        }
        const double* begin = cpu.data_ptr<double>();
        host.assign(begin, begin + imp.n_theta);
    }
    imp.theta_host = std::move(host);
    imp.theta_host_valid = true;
    return imp.theta_host;
}

const AmplitudeCache& AnalysisState::amplitudes() const
{
    const Impl& imp = *impl_;
    if (!imp.theta_valid || !imp.amp_ready || !imp.amps) {
        throw std::logic_error(
            "AnalysisState::amplitudes: resident amplitudes are not valid");
    }
    return *imp.amps;
}

const GramCache& AnalysisState::gram() const
{
    const Impl& imp = *impl_;
    if (!imp.gram_ready || !imp.gram) {
        throw std::logic_error(
            "AnalysisState::gram: phsp Gram is not valid");
    }
    return *imp.gram;
}

bool AnalysisState::thetaValid() const { return impl_ && impl_->theta_valid; }
bool AnalysisState::amplitudesValid() const { return impl_ && impl_->amp_ready; }
bool AnalysisState::derivativesValid() const { return impl_ && impl_->df_ready; }
bool AnalysisState::gramValid() const { return impl_ && impl_->gram_ready; }

uint64_t AnalysisState::epoch() const { return impl_ ? impl_->epoch : 0; }
uint64_t AnalysisState::thetaVersion() const { return impl_ ? impl_->theta_version : 0; }
uint64_t AnalysisState::amplitudeVersion() const { return impl_ ? impl_->amp_version : 0; }
uint64_t AnalysisState::gramVersion() const { return impl_ ? impl_->gram_version : 0; }

FitSnapshot AnalysisState::snapshot(const EventData& events) const
{
    const Impl& imp = *impl_;
    if (!imp.adopted || imp.released || !imp.initialized) {
        throw std::logic_error("AnalysisState::snapshot: state not initialized");
    }
    if (!imp.theta_valid || !imp.theta.defined()) {
        throw std::logic_error(
            "AnalysisState::snapshot: state has no valid recorded theta");
    }
    if (events.released()) {
        throw std::invalid_argument(
            "AnalysisState::snapshot: EventData has been released");
    }
    return FitSnapshot(*this, events);
}

void AnalysisState::invalidateAll()
{
    Impl& imp = *impl_;
    if (imp.released) return;
    // 失效全部内容/版本并清 θ 缓存；保留 ops 与已分配缓存，允许后续原地 ensure 恢复。
    imp.epoch++;
    imp.theta_version++;
    imp.amp_version++;
    imp.gram_version++;
    imp.theta_valid = false;
    imp.amp_ready = false;
    imp.df_ready = false;
    imp.gram_ready = false;
    imp.theta = torch::Tensor();
    imp.theta_host.clear();
    imp.theta_host_valid = false;
}

void AnalysisState::release()
{
    if (impl_) impl_->release();
}

// ============================================================================
// FitSnapshot
// ============================================================================

FitSnapshot::FitSnapshot(const AnalysisState& state, const EventData& events)
    : token_(state.impl_->token),
      state_(&state),
      events_(&events),
      event_token_(events.lifecycleToken()),
      event_generation_(event_token_.lock() ? event_token_.lock()->generation : 0),
      theta_version_(state.impl_->theta_version),
      amp_version_(state.impl_->amp_version),
      gram_version_(state.impl_->gram_version),
      epoch_(state.impl_->epoch)
{
}

void FitSnapshot::requireEpoch(const char* what) const
{
    if (token_.expired() || state_ == nullptr || !state_->impl_) {
        throw std::logic_error(std::string("FitSnapshot::") + what +
                               ": AnalysisState has been destroyed");
    }
    const AnalysisState::Impl& imp = *state_->impl_;
    if (imp.epoch != epoch_) {
        std::string msg = std::string("FitSnapshot::") + what +
                          ": stale snapshot (epoch " + std::to_string(epoch_) +
                          " -> " + std::to_string(imp.epoch) + ")";
        if (imp.theta_version != theta_version_) {
            msg += "; theta_version " + std::to_string(theta_version_) + " -> " +
                   std::to_string(imp.theta_version);
        }
        if (imp.amp_version != amp_version_) {
            msg += "; amp_version " + std::to_string(amp_version_) + " -> " +
                   std::to_string(imp.amp_version);
        }
        if (imp.gram_version != gram_version_) {
            msg += "; gram_version " + std::to_string(gram_version_) + " -> " +
                   std::to_string(imp.gram_version);
        }
        throw std::logic_error(msg);
    }
}

// valid() 仅检查 state token/epoch（noexcept，不解引用 EventData）；EventData 的
// 生命周期由 events() 在访问时校验（EventData release/析构后 valid() 仍可能为 true，
// 保持既有语义：state/epoch 未变即视为有效）。
bool FitSnapshot::valid() const noexcept
{
    if (token_.expired() || state_ == nullptr || !state_->impl_) return false;
    return state_->impl_->epoch == epoch_;
}

const EventData& FitSnapshot::events() const
{
    requireEpoch("events");
    if (events_ == nullptr) {
        throw std::logic_error("FitSnapshot::events: no EventData bound");
    }
    // EventData 生命周期检查（在解引用 events_ 之前完成）：
    //   * 弱令牌过期 → EventData 已析构（或 move 赋值销毁了旧 Impl），裸指针不可
    //     解引用 → 报 "destroyed" 而不是 UAF；
    //   * generation 不一致 → release() 或 move 使创建时的绑定失效（令牌可能仍由
    //     其它对象持有，故此处同样不得解引用 events_）；
    //   * 最后保留原有 released() 检查作为兜底（generation 校验已覆盖 release）。
    const std::shared_ptr<const EventDataEpoch> event_token = event_token_.lock();
    if (!event_token) {
        throw std::logic_error(
            "FitSnapshot::events: EventData has been destroyed");
    }
    if (event_token->generation != event_generation_) {
        if (event_token->state == EventDataEpoch::State::released) {
            throw std::logic_error(
                "FitSnapshot::events: EventData has been released");
        }
        throw std::logic_error(
            "FitSnapshot::events: EventData has been moved from or replaced");
    }
    if (events_->released()) {
        throw std::logic_error(
            "FitSnapshot::events: EventData has been released");
    }
    return *events_;
}

uint64_t FitSnapshot::thetaVersion() const
{
    requireEpoch("thetaVersion");
    if (state_->impl_->theta_version != theta_version_) {
        throw std::logic_error(
            "FitSnapshot::thetaVersion: theta_version changed without epoch bump");
    }
    return theta_version_;
}

uint64_t FitSnapshot::amplitudeVersion() const
{
    requireEpoch("amplitudeVersion");
    if (state_->impl_->amp_version != amp_version_) {
        throw std::logic_error(
            "FitSnapshot::amplitudeVersion: amp_version changed without epoch bump");
    }
    return amp_version_;
}

uint64_t FitSnapshot::gramVersion() const
{
    requireEpoch("gramVersion");
    if (state_->impl_->gram_version != gram_version_) {
        throw std::logic_error(
            "FitSnapshot::gramVersion: gram_version changed without epoch bump");
    }
    return gram_version_;
}

uint64_t FitSnapshot::epoch() const
{
    requireEpoch("epoch");
    return epoch_;
}

const torch::Tensor& FitSnapshot::theta() const
{
    requireEpoch("theta");
    const AnalysisState::Impl& imp = *state_->impl_;
    if (!imp.theta_valid || imp.theta_version != theta_version_) {
        throw std::logic_error("FitSnapshot::theta: theta is not valid");
    }
    if (!imp.theta.defined()) {
        throw std::logic_error("FitSnapshot::theta: theta tensor is undefined");
    }
    return imp.theta;
}

const std::vector<double>& FitSnapshot::thetaHost() const
{
    requireEpoch("thetaHost");
    const AnalysisState::Impl& imp = *state_->impl_;
    if (!imp.theta_valid || imp.theta_version != theta_version_) {
        throw std::logic_error("FitSnapshot::thetaHost: theta is not valid");
    }
    return state_->thetaHost();
}

const AmplitudeCache& FitSnapshot::amplitudes() const
{
    requireEpoch("amplitudes");
    const AnalysisState::Impl& imp = *state_->impl_;
    if (!imp.amp_ready || imp.amp_version != amp_version_ || !imp.amps) {
        throw std::logic_error(
            "FitSnapshot::amplitudes: amplitudes are not ready for this snapshot");
    }
    return *imp.amps;
}

const GramCache& FitSnapshot::gram() const
{
    requireEpoch("gram");
    const AnalysisState::Impl& imp = *state_->impl_;
    if (!imp.gram_ready || imp.gram_version != gram_version_ || !imp.gram) {
        throw std::logic_error(
            "FitSnapshot::gram: phsp Gram is not ready for this snapshot");
    }
    return *imp.gram;
}

}  // namespace ctpwa
