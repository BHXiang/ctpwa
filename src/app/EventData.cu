// src/app/EventData.cu — 不可变数据侧状态（M2 / Phase 2B；见 include/app/EventData.h）
//
// 本翻译单元只做 host 侧所有权/布局/Σw 整理，不启动 kernel、不分配新设备缓冲；
// 权重由 loader（readWeightsFromFile）分配后交给 EventDataBuilder 接管，释放时
// 保留“上下文已销毁则只 disarm”的退出期约定。
#include <EventData.h>

#include <DeviceGuard.h>   // ctpwa::ensure_device

#include <cuda_runtime.h>  // cudaGetDevice / cudaFree（退出期上下文探针与权重释放）

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ctpwa {

namespace {

// 退出期探针：上下文仍可用才允许 cudaFree；否则调用方只 disarm/丢弃指针。
// 与 analysis::release() 的既有判断（cudaGetDevice + cudaFree(nullptr)）保持一致。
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

// 释放权重裸指针（每张卡按索引在对应设备上释放）。
//   * keep_* 非空时，出现在其中任一列表的指针不释放（setWeights 覆盖时防止
//     新旧列表共享同一指针导致二次释放）；
//   * 上下文不可用时仅清空列表（disarm），由驱动在上下文销毁时回收；
//   * 始终清空三个列表；noexcept（析构/异常收尾可安全调用）。
void release_weight_vectors(std::vector<double*>& data,
                            std::vector<double*>& phsp,
                            std::vector<double*>& bkg,
                            const std::vector<double*>* keep_data = nullptr,
                            const std::vector<double*>* keep_phsp = nullptr,
                            const std::vector<double*>* keep_bkg = nullptr) noexcept
{
    if (data.empty() && phsp.empty() && bkg.empty()) return;

    auto kept = [&](double* p) {
        if (!p) return true;
        auto in = [p](const std::vector<double*>* v) {
            return v != nullptr &&
                   std::find(v->begin(), v->end(), p) != v->end();
        };
        return in(keep_data) || in(keep_phsp) || in(keep_bkg);
    };

    // 只在确有需要释放的指针时才碰 CUDA（无权重/全 nullptr 时纯 host disarm）。
    bool need_free = false;
    for (const auto* vec : {&data, &phsp, &bkg}) {
        for (double* p : *vec) {
            if (!kept(p)) {
                need_free = true;
                break;
            }
        }
        if (need_free) break;
    }

    int saved_dev = 0;
    bool ctx_ok = false;
    if (need_free) ctx_ok = probe_context(&saved_dev);
    auto free_one = [&](std::vector<double*>& v) {
        if (ctx_ok) {
            for (std::size_t g = 0; g < v.size(); ++g) {
                double* p = v[g];
                if (!p || kept(p)) continue;
                ctpwa::ensure_device(static_cast<int>(g));
                ctpwa::dealloc(p);   // 后端释放原语（CUDA 下走 cudaFree，CPU 下走 free）
            }
        }
        v.clear();   // 上下文不可用：disarm（不 free）
    };
    free_one(data);
    free_one(phsp);
    free_one(bkg);
    if (need_free && ctx_ok) ctpwa::ensure_device(saved_dev);
}

// ---- 构造期校验（全部在移动/接管所有权之前完成）----

void validate_geometry(const AmplitudeLayout& g)
{
    if (g.n_amplitudes < 0)
        throw std::invalid_argument("EventDataBuilder: n_amplitudes must be >= 0");
    if (g.n_polar < 1)
        throw std::invalid_argument("EventDataBuilder: n_polar must be >= 1");
    if (g.n_polar_total < 1)
        throw std::invalid_argument("EventDataBuilder: n_polar_total must be >= 1");
    if (g.n_polar > g.n_polar_total)
        throw std::invalid_argument("EventDataBuilder: n_polar exceeds n_polar_total");

    long long sl_sum = 0;
    for (int n : g.nSLvectors) {
        if (n < 0)
            throw std::invalid_argument("EventDataBuilder: nSLvectors entries must be >= 0");
        sl_sum += n;
    }
    if (sl_sum != static_cast<long long>(g.n_amplitudes)) {
        throw std::invalid_argument(
            "EventDataBuilder: sum(nSLvectors)=" + std::to_string(sl_sum) +
            " != n_amplitudes=" + std::to_string(g.n_amplitudes));
    }

    if (g.polarization_map.empty()) {
        // 空 map = 未做 mask；此时有效极化数必须等于未 mask 的张量极化数。
        if (g.n_polar != g.n_polar_total) {
            throw std::invalid_argument(
                "EventDataBuilder: empty polarization_map requires n_polar == n_polar_total");
        }
    } else {
        if (static_cast<int>(g.polarization_map.size()) != g.n_polar) {
            throw std::invalid_argument(
                "EventDataBuilder: polarization_map size " +
                std::to_string(g.polarization_map.size()) +
                " != n_polar " + std::to_string(g.n_polar));
        }
        std::unordered_set<int> seen;
        seen.reserve(g.polarization_map.size());
        for (int idx : g.polarization_map) {
            if (idx < 0 || idx >= g.n_polar_total) {
                throw std::invalid_argument(
                    "EventDataBuilder: polarization_map entry " +
                    std::to_string(idx) + " out of range [0, " +
                    std::to_string(g.n_polar_total) + ")");
            }
            if (!seen.insert(idx).second) {
                throw std::invalid_argument(
                    "EventDataBuilder: polarization_map contains duplicate index " +
                    std::to_string(idx));
            }
        }
    }
}

void validate_events(const std::vector<std::vector<int>>& events)
{
    if (events.empty())
        throw std::invalid_argument("EventDataBuilder: events must not be empty");
    const std::size_t n_kinds = events.front().size();
    // 至少要有 phsp + data 两段（bkg 可选）；与 Initialize 的读取顺序一致。
    if (n_kinds < 2) {
        throw std::invalid_argument(
            "EventDataBuilder: events[gpu] must have at least {nPhsp, nData}");
    }
    for (std::size_t g = 0; g < events.size(); ++g) {
        if (events[g].size() != n_kinds) {
            throw std::invalid_argument(
                "EventDataBuilder: events[" + std::to_string(g) + "] has " +
                std::to_string(events[g].size()) +
                " event kinds, expected " + std::to_string(n_kinds));
        }
        for (std::size_t j = 0; j < n_kinds; ++j) {
            if (events[g][j] < 0) {
                throw std::invalid_argument(
                    "EventDataBuilder: negative event count in events[" +
                    std::to_string(g) + "][" + std::to_string(j) + "]");
            }
        }
    }
}

void validate_momenta(const EventData::Vp4All& momenta,
                      const std::vector<std::vector<int>>& events,
                      const std::vector<std::string>& data_order,
                      const std::vector<Particle>& particles)
{
    if (momenta.size() != events.size()) {
        throw std::invalid_argument(
            "EventDataBuilder: momenta size " + std::to_string(momenta.size()) +
            " != n_gpus " + std::to_string(events.size()));
    }

    if (!data_order.empty()) {
        for (const auto& name : data_order) {
            const auto it = std::find_if(particles.begin(), particles.end(),
                                         [&name](const Particle& p) { return p.name == name; });
            if (it == particles.end()) {
                throw std::invalid_argument(
                    "EventDataBuilder: Data.order particle '" + name +
                    "' is not present in Particles");
            }
        }
    }

    for (std::size_t g = 0; g < momenta.size(); ++g) {
        long long expected = 0;
        for (int n : events[g]) expected += n;
        const auto& table = momenta[g];

        if (expected > 0 && table.empty()) {
            throw std::invalid_argument(
                "EventDataBuilder: momenta for GPU " + std::to_string(g) +
                " are empty but " + std::to_string(expected) + " events are declared");
        }
        for (const auto& [name, vec] : table) {
            if (static_cast<long long>(vec.size()) != expected) {
                throw std::invalid_argument(
                    "EventDataBuilder: GPU " + std::to_string(g) + " particle '" +
                    name + "' has " + std::to_string(vec.size()) +
                    " events, expected " + std::to_string(expected));
            }
        }
        if (expected > 0) {
            for (const auto& name : data_order) {
                if (table.find(name) == table.end()) {
                    throw std::invalid_argument(
                        "EventDataBuilder: GPU " + std::to_string(g) +
                        " momenta missing Data.order particle '" + name + "'");
                }
            }
        }
    }
}

// 按 Initialize.cu 的既有规则从 events/geometry 计算 resident offsets。
EventLayout build_resident_layout(const std::vector<std::vector<int>>& events,
                                  const AmplitudeLayout& geom)
{
    EventLayout layout;
    layout.events = events;
    layout.n_gpus = static_cast<int>(events.size());
    const int per_event = geom.n_polar * geom.n_amplitudes;

    layout.events_offsets.reserve(events.size());
    layout.amp_offsets.reserve(events.size());
    for (const auto& row : events) {
        // 四动量/事件偏移：全样本累积 {0, N_phsp, N_phsp+N_data, ...}
        std::vector<int> ev_off;
        ev_off.reserve(row.size() + 1);
        int ev_sum = 0;
        ev_off.push_back(0);
        for (int n : row) {
            ev_sum += n;
            ev_off.push_back(ev_sum);
        }
        layout.events_offsets.push_back(std::move(ev_off));

        std::vector<int> amp_off;
        if (geom.phsp_freed) {
            // 主表相对约定：常驻表只含 data|bkg → {0, 0, N_data·PA, (N_data+N_bkg)·PA}
            amp_off.reserve(row.size() + 1);
            amp_off.push_back(0);
            amp_off.push_back(0);
            int amp_sum = 0;
            for (std::size_t j = 1; j < row.size(); ++j) {
                amp_sum += row[j] * per_event;
                amp_off.push_back(amp_sum);
            }
        } else {
            amp_off.reserve(row.size() + 1);
            amp_off.push_back(0);
            int amp_sum = 0;
            for (int n : row) {
                amp_sum += n * per_event;
                amp_off.push_back(amp_sum);
            }
        }
        layout.amp_offsets.push_back(std::move(amp_off));
    }
    return layout;
}

}  // namespace

// ============================================================================
// EventData::Impl
// ============================================================================

struct EventData::Impl {
    EventLayout layout;
    AmplitudeLayout amp_layout;
    Vp4All momenta;
    std::vector<std::string> data_order;
    std::vector<Particle> particles;
    std::map<std::string, std::vector<std::string>> data_files;

    // 权重设备指针所有权集中在这三组（build 后长度恒为 n_gpus）。
    std::vector<double*> data_weights;
    std::vector<double*> phsp_weights;
    std::vector<double*> bkg_weights;

    EventCounts counts;
    double data_total_weight = 0.0;
    double phsp_total_weight = 0.0;
    double bkg_integral = 0.0;
    bool released = false;

    // 生命周期令牌：由 Impl 拥有（随 Impl 一起析构/转移）；FitSnapshot 只持 weak_ptr。
    std::shared_ptr<EventDataEpoch> token;

    Impl() : token(std::make_shared<EventDataEpoch>()) { layout.n_gpus = 0; }
    ~Impl() { release(); }

    void release() noexcept
    {
        if (released) return;
        release_weight_vectors(data_weights, phsp_weights, bkg_weights);
        layout = EventLayout{};
        layout.n_gpus = 0;
        amp_layout = AmplitudeLayout{};
        momenta.clear();
        data_order.clear();
        particles.clear();
        data_files.clear();
        counts = EventCounts{};
        data_total_weight = 0.0;
        phsp_total_weight = 0.0;
        bkg_integral = 0.0;
        released = true;
        // 推进令牌 generation：已绑定 snapshot 的 events() 立即失效（与 released()
        // 检查双保险）；令牌本身保留到 Impl 析构，便于区分 released 与 destroyed。
        if (token) {
            token->generation++;
            token->state = EventDataEpoch::State::released;
        }
    }
};

namespace {

const EventLayout& empty_event_layout() noexcept
{
    static const EventLayout kEmpty = [] {
        EventLayout l;
        l.n_gpus = 0;
        return l;
    }();
    return kEmpty;
}

const AmplitudeLayout& empty_amplitude_layout() noexcept
{
    static const AmplitudeLayout kEmpty{};
    return kEmpty;
}

const std::vector<std::vector<int>>& empty_int_matrix() noexcept
{
    static const std::vector<std::vector<int>> kEmpty;
    return kEmpty;
}

const EventData::Vp4All& empty_momenta() noexcept
{
    static const EventData::Vp4All kEmpty;
    return kEmpty;
}

const std::vector<std::string>& empty_strings() noexcept
{
    static const std::vector<std::string> kEmpty;
    return kEmpty;
}

const std::vector<Particle>& empty_particles() noexcept
{
    static const std::vector<Particle> kEmpty;
    return kEmpty;
}

const std::map<std::string, std::vector<std::string>>& empty_data_files() noexcept
{
    static const std::map<std::string, std::vector<std::string>> kEmpty;
    return kEmpty;
}

const std::vector<double*>& empty_weights() noexcept
{
    static const std::vector<double*> kEmpty;
    return kEmpty;
}

}  // namespace

// ============================================================================
// EventData
// ============================================================================

EventData::EventData() : impl_(std::make_unique<Impl>()) {}
EventData::~EventData() = default;

EventData::EventData(EventData&& other) noexcept : impl_(std::move(other.impl_))
{
    // 令牌随 Impl 转移到新对象；推进 generation 使绑定到 moved-from 对象的旧
    // snapshot 立即失效（无需解引用源对象），目标对象持有效令牌。
    if (impl_ && impl_->token) {
        impl_->token->generation++;
        impl_->token->state = EventDataEpoch::State::moved_from;
    }
}

EventData& EventData::operator=(EventData&& other) noexcept
{
    if (this != &other) {
        if (impl_) impl_->release();
        // 旧 Impl（及其令牌）在 unique_ptr 赋值时销毁：绑定到本对象的旧 snapshot
        // 弱令牌过期（报 destroyed）；随后接收 other 的令牌并推进 generation。
        impl_ = std::move(other.impl_);
        if (impl_ && impl_->token) {
            impl_->token->generation++;
            impl_->token->state = EventDataEpoch::State::moved_from;
        }
    }
    return *this;
}

int EventData::nGpus() const
{
    return impl_ ? impl_->layout.n_gpus : 0;
}

const std::vector<std::vector<int>>& EventData::events() const
{
    return impl_ ? impl_->layout.events : empty_int_matrix();
}

const std::vector<std::vector<int>>& EventData::eventsOffsets() const
{
    return impl_ ? impl_->layout.events_offsets : empty_int_matrix();
}

const std::vector<std::vector<int>>& EventData::ampOffsets() const
{
    return impl_ ? impl_->layout.amp_offsets : empty_int_matrix();
}

const EventLayout& EventData::layout() const
{
    return impl_ ? impl_->layout : empty_event_layout();
}

const AmplitudeLayout& EventData::amplitudeLayout() const
{
    return impl_ ? impl_->amp_layout : empty_amplitude_layout();
}

EventCounts EventData::counts() const
{
    return impl_ ? impl_->counts : EventCounts{};
}

const EventData::Vp4All& EventData::momenta() const
{
    return impl_ ? impl_->momenta : empty_momenta();
}

const std::vector<std::string>& EventData::dataOrder() const
{
    return impl_ ? impl_->data_order : empty_strings();
}

const std::vector<Particle>& EventData::particles() const
{
    return impl_ ? impl_->particles : empty_particles();
}

const std::map<std::string, std::vector<std::string>>& EventData::dataFiles() const
{
    return impl_ ? impl_->data_files : empty_data_files();
}

const std::vector<double*>& EventData::dataWeights() const
{
    return impl_ ? impl_->data_weights : empty_weights();
}

const std::vector<double*>& EventData::phspWeights() const
{
    return impl_ ? impl_->phsp_weights : empty_weights();
}

const std::vector<double*>& EventData::bkgWeights() const
{
    return impl_ ? impl_->bkg_weights : empty_weights();
}

double EventData::dataTotalWeight() const
{
    return impl_ ? impl_->data_total_weight : 0.0;
}

double EventData::phspTotalWeight() const
{
    return impl_ ? impl_->phsp_total_weight : 0.0;
}

double EventData::bkgIntegral() const
{
    return impl_ ? impl_->bkg_integral : 0.0;
}

void EventData::release()
{
    if (impl_) impl_->release();
}

bool EventData::released() const
{
    return !impl_ || impl_->released;
}

std::weak_ptr<const EventDataEpoch> EventData::lifecycleToken() const noexcept
{
    if (!impl_ || !impl_->token) return {};
    return impl_->token;
}

// ============================================================================
// EventDataBuilder
// ============================================================================

EventDataBuilder::EventDataBuilder(const ConfigParser& config)
    : data_order_(config.getDataOrder()),
      particles_(config.getParticles()),
      data_files_(config.getDataFiles())
{
}

EventDataBuilder::~EventDataBuilder()
{
    releaseOwnedWeights();
}

EventDataBuilder::EventDataBuilder(EventDataBuilder&& other) noexcept
    : data_order_(std::move(other.data_order_)),
      particles_(std::move(other.particles_)),
      data_files_(std::move(other.data_files_)),
      geometry_(std::move(other.geometry_)),
      events_(std::move(other.events_)),
      has_layout_(other.has_layout_),
      momenta_(std::move(other.momenta_)),
      has_momenta_(other.has_momenta_),
      data_weights_(std::move(other.data_weights_)),
      phsp_weights_(std::move(other.phsp_weights_)),
      bkg_weights_(std::move(other.bkg_weights_)),
      built_(other.built_)
{
    // move 之后源对象可能仍持有裸指针条目（标准只保证 valid/unspecified）；
    // 清空源列表，确保两个 builder 不会重复释放同一批指针。
    other.data_weights_.clear();
    other.phsp_weights_.clear();
    other.bkg_weights_.clear();
}

EventDataBuilder& EventDataBuilder::operator=(EventDataBuilder&& other) noexcept
{
    if (this != &other) {
        releaseOwnedWeights();
        data_order_ = std::move(other.data_order_);
        particles_ = std::move(other.particles_);
        data_files_ = std::move(other.data_files_);
        geometry_ = std::move(other.geometry_);
        events_ = std::move(other.events_);
        has_layout_ = other.has_layout_;
        momenta_ = std::move(other.momenta_);
        has_momenta_ = other.has_momenta_;
        data_weights_ = std::move(other.data_weights_);
        phsp_weights_ = std::move(other.phsp_weights_);
        bkg_weights_ = std::move(other.bkg_weights_);
        built_ = other.built_;
        other.data_weights_.clear();
        other.phsp_weights_.clear();
        other.bkg_weights_.clear();
    }
    return *this;
}

EventDataBuilder& EventDataBuilder::setLayout(AmplitudeLayout geometry,
                                              std::vector<std::vector<int>> events)
{
    geometry_ = std::move(geometry);
    events_ = std::move(events);
    has_layout_ = true;
    return *this;
}

EventDataBuilder& EventDataBuilder::setMomenta(EventData::Vp4All momenta)
{
    momenta_ = std::move(momenta);
    has_momenta_ = true;
    return *this;
}

EventDataBuilder& EventDataBuilder::setWeights(std::vector<double*> data,
                                               std::vector<double*> phsp,
                                               std::vector<double*> bkg)
{
    // 覆盖旧权重：释放不在新列表中的旧指针（共享指针保持所有权）；上下文不可用
    // 时只 disarm 旧列表。
    release_weight_vectors(data_weights_, phsp_weights_, bkg_weights_,
                           &data, &phsp, &bkg);
    data_weights_ = std::move(data);
    phsp_weights_ = std::move(phsp);
    bkg_weights_ = std::move(bkg);
    return *this;
}

void EventDataBuilder::releaseOwnedWeights() noexcept
{
    release_weight_vectors(data_weights_, phsp_weights_, bkg_weights_);
}

EventData EventDataBuilder::build()
{
    if (built_) {
        throw std::logic_error(
            "EventDataBuilder::build: builder already produced an EventData");
    }
    if (!has_layout_) {
        throw std::invalid_argument(
            "EventDataBuilder::build: setLayout() must be called before build()");
    }
    if (!has_momenta_) {
        throw std::invalid_argument(
            "EventDataBuilder::build: setMomenta() must be called before build()");
    }

    // ---- 1) 校验（任何异常都不能改变所有权归属）----
    validate_geometry(geometry_);
    validate_events(events_);
    validate_momenta(momenta_, events_, data_order_, particles_);

    const std::size_t n_gpus = events_.size();
    auto normalize_weights = [n_gpus](const std::vector<double*>& src,
                                      const char* what) {
        if (src.empty()) return std::vector<double*>(n_gpus, nullptr);
        if (src.size() != n_gpus) {
            throw std::invalid_argument(
                std::string("EventDataBuilder::build: ") + what +
                " weights size " + std::to_string(src.size()) +
                " != n_gpus " + std::to_string(n_gpus));
        }
        return src;
    };
    const std::vector<double*> data_w = normalize_weights(data_weights_, "data");
    const std::vector<double*> phsp_w = normalize_weights(phsp_weights_, "phsp");
    const std::vector<double*> bkg_w = normalize_weights(bkg_weights_, "bkg");

    // ---- 2) 派生量（可能抛异常；此时所有权仍在 builder）----
    const EventLayout layout = build_resident_layout(events_, geometry_);
    const EventCounts counts = countEvents(events_);
    const double data_total = totalWeightSum(events_, data_w, 1);
    const double phsp_total = totalPhspWeight(events_, phsp_w);
    const double bkg_total = totalWeightSum(events_, bkg_w, 2);

    // ---- 3) 构造 Impl 并转移所有权（此后任何异常由 Impl 释放已转移的权重）----
    auto impl = std::make_unique<EventData::Impl>();
    impl->layout = layout;
    impl->amp_layout = geometry_;
    impl->momenta = std::move(momenta_);
    impl->data_order = std::move(data_order_);
    impl->particles = std::move(particles_);
    impl->data_files = std::move(data_files_);
    impl->counts = counts;
    impl->data_total_weight = data_total;
    impl->phsp_total_weight = phsp_total;
    impl->bkg_integral = bkg_total;

    // 非空来源：直接把所有权移入（move assignment noexcept），再 clear 源列表；
    // 空来源：写入规范化后的全 nullptr 列表（若分配失败，尚无所有权转移，安全）。
    if (data_weights_.empty()) {
        impl->data_weights = data_w;
    } else {
        impl->data_weights = std::move(data_weights_);
        data_weights_.clear();
    }
    if (phsp_weights_.empty()) {
        impl->phsp_weights = phsp_w;
    } else {
        impl->phsp_weights = std::move(phsp_weights_);
        phsp_weights_.clear();
    }
    if (bkg_weights_.empty()) {
        impl->bkg_weights = bkg_w;
    } else {
        impl->bkg_weights = std::move(bkg_weights_);
        bkg_weights_.clear();
    }

    EventData out;
    out.impl_ = std::move(impl);
    built_ = true;
    return out;
}

}  // namespace ctpwa
