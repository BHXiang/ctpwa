#include <AmpGen.cuh>
#include <FastSLAmp.cuh>
#include <SLAmpBudget.h>
#include "Backend.h"  // CTPWA_KERNEL / CTPWA_LAUNCH(_P) / 双后端
#include "DeviceGuard.h"  // ctpwa::ensure_device / DeviceGuard
#include <PermTopology.h>   // ctpwa::buildPermTopology（P3 抽出的纯 host 算法）
#include "PrecCpx.h"
#include <ComputeHessian.cuh>
#include <HessianContrib.h>  // Phase 2C 复审加固：reportTransientPeak（UH 瞬态峰值）
#include <CustomExpr.cuh>
#include <SymbolicDiff.cuh>  // Q0MassDep + buildModelAST（addBlock 构建符号微分 aux）
#include <ForwardAD.cuh>     // 模型专用 forward AD（Flatte）
#include <FactorPlan.h>     // 因子登记表（Step 1：登记 core/static，kernel 不变）
#include <KernelDump.h>    // CTPWA_DUMP_BLOCK：kernel 输入快照（独立 nvcc 测试用）
#include <ComputeNLL.cuh>
#include <Parameters.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <complex>
#include <cstddef>
#include <iostream>
#include <map>
#include <type_traits>

// ============================================================
// nPolar 分派（CTPWA_POL_MODE 调试覆盖）:
//   auto（默认）：按 nPolar 选最小满足的 A 档位（256/512/1024）；
//        > 1024 → B16 分块 fallback（正确性等价，速度略慢）
//    1 = A256   2 = A512   3 = A1024   4 = B8   5 = B16
// 实验结论（pol81/pol243，修复 slamp 竞态后重测）：
//   - A 全量最快：B8 慢 1.2–5.3×，B16 慢 1.2–2.1×（分块重算 F 因子 + 多 launch）
//   - A1024 栈 8KB/线程 spill，比 A256 慢 ~1.75× → 按 nPolar 分档选最小档
//   - 三路径 NLL 逐位一致（nPolar 间独立已验证）；分块保留作极端长链降级
// ============================================================
static int polMode()
{
    static int mode = -2;
    if (mode == -2) {
        const char* e = getenv("CTPWA_POL_MODE");
        mode = e ? atoi(e) : 0;  // 0 = auto
    }
    return mode;
}

// Phase 2C 复审加固：SL 批次 scratch 上限默认值（只在此处/构造期读 env 一次）。
// RuntimeContext 会用 plan.policy.sl_batch_bytes 覆盖（AmpCasDecay::setSlBatchBytes）。
static std::size_t envSlBatchBytes()
{
    std::size_t cap = (std::size_t)2 << 30;
    if (const char* e = getenv("CTPWA_SL_BATCH_MB")) {
        const int mb = atoi(e);
        if (mb > 0) cap = (std::size_t)mb << 20;
    }
    return cap;
}

// Amp2BD 类实现

// DeviceMomenta 成员函数实现
__device__ LorentzVector DeviceMomenta::getMomentum(int event_idx, int particle_idx) const
{
    if (event_idx >= 0 && event_idx < n_events && particle_idx >= 0 &&
        particle_idx < n_particles_per_event)
    {
        return momenta[event_idx * n_particles_per_event + particle_idx];
    }
    return LorentzVector();
}

// AmpCasDecay 类实现
AmpCasDecay::AmpCasDecay(const std::vector<Particle>& particles)
{
    for (const auto& p : particles)
    {
        desc_.addParticle(p.name, p.spin, p.parity, p.mass);
    }
    desc_.setNSLCombs(1);
    nPolarizations_total_ = 0;
    // 独立构造（非 RuntimeContext）：从 env 冻结一次，兼容旧测试/独立路径。
    sl_batch_bytes_ = envSlBatchBytes();
}

AmpCasDecay::~AmpCasDecay()
{
    // 退出 GC 阶段析构时 torch 已销毁 CUDA 上下文，裸 cudaFree 会段错误
    // （CUDA 上下文销毁会自动回收显存）。因此先探测上下文是否仍可用：
    // cudaFree(nullptr) 是安全的空操作，上下文失效时返回错误且无副作用。
    // ⚠ 必须这样做的原因：calculateAmplitudes 每次调用都为每个 (链×组合)
    //   make_shared<AmpCasDecay> 新建实例，用完即毁；旧析构不释放 → 每组
    //   设备表（slamp/mom/decayNodes/slCombination/…）与 momenta 缓冲
    //   （n_events×n_particles×16B）**永久泄漏**（issue #3 的根因）。
    //   持久实例（AmpCalc::cas_list_ 持有）只在分析销毁时走到这里，此时
    //   探测失败 → 跳过，行为与旧实现一致。
    if (cudaFree(nullptr) != cudaSuccess) {
        (void)cudaGetLastError();
        // 只丢指针，不 free（上下文已销毁，驱动会统一回收）
        disarmMomentaOwners();
        for (auto& b : d_slamp_tab_) b.disarm();
        for (auto& b : d_mom_tab_) b.disarm();
        for (auto& b : d_sign_tab_) b.disarm();
        for (auto& b : d_decayNodes_) b.disarm();
        for (auto& b : d_slCombination_) b.disarm();
        for (auto& b : d_polarization_map_) b.disarm();
        return;
    }
    // 六张表的所有权都在 DevBuffer 里，clear() 会在各自设备上释放。
    d_slamp_tab_.clear();
    d_mom_tab_.clear();
    d_sign_tab_.clear();
    d_decayNodes_.clear();
    d_slCombination_.clear();
    d_polarization_map_.clear();
    // 四动量缓冲：DevBuffer 析构会在**各自的设备**上释放，无需在这里切设备。
    d_mom_structs_.clear();
    d_mom_arrays_.clear();
}

void AmpCasDecay::addDecay(const Amp2BD& amp, const std::string& mother, const std::string& daug1, const std::string& daug2)
{
    desc_.addNode(DecayNodeHost{amp, mother, daug1, daug2}, amp.getSL().size());

    auto jvals = amp.getJValues();
    auto pars = amp.getParities();
    addParticleIfNotExists(mother, jvals[0], pars[0], -1.0);
    addParticleIfNotExists(daug1, jvals[1], pars[1], -1.0);
    addParticleIfNotExists(daug2, jvals[2], pars[2], -1.0);

}

void AmpCasDecay::setPolarizationMap(const std::vector<int>& map)
{
    h_polarization_map_ = map; // stored on host, uploaded to GPU in computeSLAmps
}

void AmpCasDecay::setIdenticalGroups(const std::vector<std::pair<std::vector<std::string>, bool>>& groups)
{
    identical_groups_ = groups;
}

void AmpCasDecay::checkPrecomputedSLCombinations() const
{
    if (!has_precomputed_sl_combinations_) return;
    const std::size_t n_nodes = desc_.nodes().size();
    for (std::size_t i = 0; i < precomputed_sl_combinations_.size(); ++i) {
        if (precomputed_sl_combinations_[i].size() != n_nodes) {
            throw std::runtime_error(
                "AmpCasDecay: precomputed SL combinations[" + std::to_string(i) +
                "] has " + std::to_string(precomputed_sl_combinations_[i].size()) +
                " steps != decay chain node count " + std::to_string(n_nodes));
        }
    }
}

void AmpCasDecay::setSLCombinations(std::vector<std::vector<SL>> combos)
{
    precomputed_sl_combinations_ = std::move(combos);
    has_precomputed_sl_combinations_ = true;
    // addDecay 已完成时立即校验；若在 addDecay 之前设置，则由 getSLCombinations()
    // 在节点注册后再次校验（形状不一致显式报错，不静默使用错位表）。
    if (!desc_.empty()) checkPrecomputedSLCombinations();
}

void AmpCasDecay::setPermTopology(
    std::map<std::string, int> index_space,
    std::vector<std::map<std::string, int>> maps,
    std::vector<double> signs,
    std::vector<std::pair<std::vector<std::string>, bool>> identical_groups)
{
    if (signs.empty() || signs[0] != 1.0) {
        throw std::runtime_error(
            "AmpCasDecay::setPermTopology: signs must be non-empty with signs[0] == +1");
    }
    if (signs.size() != maps.size() + 1) {
        throw std::runtime_error(
            "AmpCasDecay::setPermTopology: signs.size() (" +
            std::to_string(signs.size()) + ") != maps.size()+1 (" +
            std::to_string(maps.size() + 1) + ")");
    }
    // 索引空间契约：name→idx 按字母序连续 0..N-1（与 prepareModelIndices 的
    // std::set 遍历顺序一致）；否则运行期索引可能错位。
    int expected_idx = 0;
    for (const auto& kv : index_space) {
        if (kv.second != expected_idx) {
            throw std::runtime_error(
                "AmpCasDecay::setPermTopology: index_space for '" + kv.first +
                "' is " + std::to_string(kv.second) + ", expected " +
                std::to_string(expected_idx) + " (alphabetical contiguous 0..N-1)");
        }
        ++expected_idx;
    }
    for (std::size_t m = 0; m < maps.size(); ++m) {
        if (maps[m].size() != index_space.size()) {
            throw std::runtime_error(
                "AmpCasDecay::setPermTopology: maps[" + std::to_string(m) +
                "] has " + std::to_string(maps[m].size()) +
                " entries != index_space size " +
                std::to_string(index_space.size()));
        }
        for (const auto& kv : maps[m]) {
            auto it = index_space.find(kv.first);
            if (it == index_space.end()) {
                throw std::runtime_error(
                    "AmpCasDecay::setPermTopology: maps[" + std::to_string(m) +
                    "] key '" + kv.first + "' not in index_space");
            }
            if (kv.second < 0 ||
                kv.second >= static_cast<int>(index_space.size())) {
                throw std::runtime_error(
                    "AmpCasDecay::setPermTopology: maps[" + std::to_string(m) +
                    "] index for '" + kv.first + "' out of range: " +
                    std::to_string(kv.second));
            }
        }
    }
    precomputed_perm_index_space_ = std::move(index_space);
    precomputed_perm_maps_ = std::move(maps);
    precomputed_perm_signs_ = std::move(signs);
    precomputed_perm_identical_groups_ = std::move(identical_groups);
    has_precomputed_perm_topology_ = true;
}

// M2/2A：运行期 block 模板注册发生在 computeSLAmps 之前，此时还没有 SL 表。
// setNGpuTables 让 nGpuTables() 提前给出每卡表数量（AmpCalc::addBlock 用它决定
// 每卡持久缓冲）；computeSLAmps 仍按 finalMomenta.size() 建表并校验一致。
void AmpCasDecay::setNGpuTables(int n)
{
    if (n < 0)
        throw std::invalid_argument("AmpCasDecay::setNGpuTables: n must be >= 0");
    n_gpu_hint_ = n;
}

// Phase 2C 复审加固：SL 批次 scratch 上限由冻结策略传入；computeSLAmps 只消费成员。
void AmpCasDecay::setSlBatchBytes(std::size_t bytes)
{
    if (bytes == 0)
        throw std::invalid_argument("AmpCasDecay::setSlBatchBytes: bytes must be >= 1");
    sl_batch_bytes_ = bytes;
}

// M2/2A：无 momenta 时建立与 computeSLAmps 完全一致的粒子索引空间（字母序 union：
// 全部衰变节点粒子 ∪ final_state_order）并准备置换拓扑（优先消费 AmpProgram
// 预计算；未预计算/索引空间不一致时回退 buildPermTopologies()）。AmpCalc::addBlock
// 需要 getParticleIndex/getDaughterMassDep 立即可用，且它写入的 DeviceResonance.
// particle_idx 必须与之后 computeSLAmps 重建的索引空间一致——computeSLAmps 在
// model_indices_prepared_ 时校验本次 finalMomenta 的粒子集合，不一致显式抛错。
void AmpCasDecay::prepareModelIndices(const std::vector<std::string>& final_state_order)
{
    if (desc_.empty())
        throw std::runtime_error(
            "AmpCasDecay::prepareModelIndices: no decay nodes registered yet "
            "(call addDecay before prepareModelIndices)");
    std::set<std::string> allParticles;
    for (const auto& node : desc_.nodes()) {
        allParticles.insert(node.mother);
        allParticles.insert(node.daug1);
        allParticles.insert(node.daug2);
    }
    for (const auto& name : final_state_order) allParticles.insert(name);
    particleToIndex_.clear();
    int index = 0;
    for (const auto& name : allParticles) particleToIndex_[name] = index++;
    // INV-01：预计算拓扑可用则直接消费（不重算）；否则保持旧 host 推导 fallback。
    if (!applyPrecomputedPermTopology()) buildPermTopologies();
    model_indices_prepared_ = true;
}

// ============================================================================
// 全同粒子置换拓扑生成（coset of S_n / 稳定子）
//
// 对应文章中 "permutation amplitudes" PA = Σ_σ sgn(σ) A(σ)：
//   - σ 作用于链中同组全同粒子的槽位；同一子衰变内的交换由选择定则
//     (-1)^{L+S}=±1 自动满足（稳定子），不进求和；
//   - 若成员是中间态（有子衰变），置换必须整棵子树一起换（子结构相同）；
//   - 费米子带 sgn(σ)（换位乘积奇偶性），玻色子恒 +1；
//   - 多组 = 各组 coset 的笛卡尔积（槽位不相交，直接叠加）。
// ============================================================================
bool AmpCasDecay::applyPrecomputedPermTopology()
{
    if (!has_precomputed_perm_topology_) return false;
    // 只有索引空间与全同组都与预计算时完全一致才可复用；否则返回 false 回退
    // 旧推导，保证不因索引错位或组变化而改变物理语义。
    if (precomputed_perm_index_space_ != particleToIndex_) return false;
    if (precomputed_perm_identical_groups_ != identical_groups_) return false;
    // 已应用且内容一致时无需重复拷贝（computeSLAmps 每次都会走这里）。
    if (h_perm_maps_ != precomputed_perm_maps_ ||
        h_signs_ != precomputed_perm_signs_) {
        h_perm_maps_ = precomputed_perm_maps_;
        h_signs_ = precomputed_perm_signs_;
    }
    return true;
}

// 旧 host 推导 fallback（未设置预计算置换拓扑，或运行期索引空间/全同组不匹配时）。
void AmpCasDecay::buildPermTopologies()
{
    // P3：置换拓扑是**衰变描述**的性质，算法已移到 ctpwa::buildPermTopology
    // （include/PermTopology.h，纯 host、可脱离 GPU 单测）。这里只做接线。
    ctpwa::PermTopology topo = ctpwa::buildPermTopology(
        {desc_.nodes(), particleToIndex_, identical_groups_, chain_name_});
    h_perm_maps_ = std::move(topo.maps);
    h_signs_ = std::move(topo.signs);
}

// AmpCasDecay 私有方法实现
void AmpCasDecay::addParticleIfNotExists(const std::string& name, int spin, int parity, double mass)
{
    desc_.addParticle(name, spin, parity, mass);
}

// host 侧衰变节点（索引/质量/势垒因子已决议）—— 与 computeSLAmps 中
// 上传 device DecayNode 的构造逻辑一致（JIT 计划构建用）
std::vector<DecayNode> AmpCasDecay::getHostDecayNodes() const
{
    std::vector<DecayNode> host_decayNodes;
    for (const auto& node : desc_.nodes())
    {
        DecayNode indexed_node;
        indexed_node.mother_idx = particleToIndex_.at(node.mother);
        indexed_node.daug1_idx = particleToIndex_.at(node.daug1);
        indexed_node.daug2_idx = particleToIndex_.at(node.daug2);

        indexed_node.mass[0] = desc_.particles().at(node.mother).mass;
        indexed_node.mass[1] = desc_.particles().at(node.daug1).mass;
        indexed_node.mass[2] = desc_.particles().at(node.daug2).mass;

        // 势垒因子（三级作用域决议后的最终值，随 DecayNode 进入内核）
        indexed_node.has_bf = node.amp.getHasBf();
        indexed_node.bf_d = node.amp.getBfD();
        // 宽度约定 Lmin = 该节点 SL 列表的最小 L（BWR Γ 与波无关，恒用最低 L）
        indexed_node.l_min = getNodeLMin(node.mother);

        host_decayNodes.push_back(indexed_node);
    }
    return host_decayNodes;
}

// 宽度约定: Lmin = decay 顶点 SL 列表的最小 L（K1_1400: (0,2)→0 等）
int AmpCasDecay::getNodeLMin(const std::string& mother_name) const
{
    for (const auto& node : desc_.nodes()) {
        if (node.mother != mother_name) continue;
        int Lmin = -1;
        for (const auto& sl : node.amp.getSL()) {
            if (Lmin < 0 || sl.L < Lmin) Lmin = sl.L;
        }
        return (Lmin < 0) ? 0 : Lmin;
    }
    return -1;   // 未找到匹配节点（调用方退化: 块级 L）
}

bool AmpCasDecay::getDaughterMassDep(int mother_idx, int target_idx,
    Q0MassDep& md1_dep, double& md1_fixed,
    Q0MassDep& md2_dep, double& md2_fixed) const
{
    // mother_idx/target_idx 均为 particleToIndex_ 空间（字母序索引）——
    // 不能用 desc_.particleNames()（config 顺序索引）按名反查，两个索引空间不一致。
    // 直接按 particleToIndex_ 匹配 decay 节点。
    for (const auto& node : desc_.nodes()) {
        auto mit = particleToIndex_.find(node.mother);
        if (mit == particleToIndex_.end() || mit->second != mother_idx) continue;
        auto d1it = particleToIndex_.find(node.daug1);
        auto d2it = particleToIndex_.find(node.daug2);
        if (d1it == particleToIndex_.end() || d2it == particleToIndex_.end()) return false;
        // 质量依赖规则与 AD 版 kernel 的 q0 回退一致:
        //   固定质量(config 粒子表 mass>0) → FixedMass
        //   子粒子 = target（共振态，无固定质量）→ M0Param（= m0 参数）
        //   否则（事件质量）→ EventMass
        auto dep = [&](const std::string& dname, int d_idx) {
            auto it = desc_.particles().find(dname);
            double mass = (it != desc_.particles().end()) ? it->second.mass : -1.0;
            if (mass > 0) return std::make_pair(Q0MassDep::FixedMass, mass);
            if (d_idx == target_idx) return std::make_pair(Q0MassDep::M0Param, 0.0);
            return std::make_pair(Q0MassDep::EventMass, 0.0);
        };
        auto p1 = dep(node.daug1, d1it->second);
        auto p2 = dep(node.daug2, d2it->second);
        md1_dep = p1.first; md1_fixed = p1.second;
        md2_dep = p2.first; md2_fixed = p2.second;
        return true;
    }
    return false;
}

std::vector<std::vector<SL>> AmpCasDecay::getSLCombinations() const
{
    // INV-01：预计算优先（校验每个 combo 步数 == 节点数）；未设置时回退旧
    // host-only 笛卡尔积（与 Info.cu 共享同一实现，顺序/计数逐项一致）。
    if (has_precomputed_sl_combinations_) {
        checkPrecomputedSLCombinations();
        return precomputed_sl_combinations_;
    }
    return ::slCombinations(desc_.nodes());
}

// int AmpCasDecay::computeNPolarizations(const std::map<std::string, std::vector<LorentzVector>>& finalMomenta)
// {
//     int nPolar = 1;
//     // 母粒子极化态数
//     // if (!desc_.nodes().empty())
//     // {
//     //     const std::string &motherName = desc_.nodes()[0].mother;
//     //     int motherSpin = desc_.particles().at(motherName).spin;
//     //     nPolar *= (2 * motherSpin + 1);
//     // }
//     // 末态粒子极化态数
//     for (const auto& [name, _] : finalMomenta)
//     {
//         int particleSpin = desc_.particles().at(name).spin;
//         // nPolar *= (2 * particleSpin + 1);
//         nPolar *= particleSpin;
//     }

//     return nPolar;
// }

// 释放本实例此前分配的每-GPU 四动量缓冲。必须在**一批 computeSLAmps 的开头**
// 调用一次（而不是每次 convertToDeviceMomenta 里），原因见该函数注释。
void AmpCasDecay::releaseMomentaBuffers()
{
    d_mom_structs_.clear();   // 唯一所有者：DevBuffer 析构在各自设备上 free
    d_mom_arrays_.clear();
    d_mom_sigma_.clear();     // 视图一并失效（computeSLAmps 随后重建）
    d_momenta_.clear();
}

// 只释放 σ≥1 的置换动量：所有者向量的前 n_gpu 个是 σ=0，保留。
void AmpCasDecay::releasePermMomenta()
{
    const std::size_t keep = d_momenta_.size();
    if (d_mom_structs_.size() > keep) d_mom_structs_.resize(keep);
    if (d_mom_arrays_.size() > keep) d_mom_arrays_.resize(keep);
    if (d_mom_sigma_.size() > 1) d_mom_sigma_.resize(1);
}

void AmpCasDecay::disarmMomentaOwners() noexcept
{
    for (auto& b : d_mom_structs_) b.disarm();
    for (auto& b : d_mom_arrays_) b.disarm();
}

// ============================================================================
// Phase 2C（P2C.2）：AmpCasDecay 设备内存报告实现
//
// 只读、幂等、不调用任何设备 API。字节数直接来自各 DevBuffer::bytes()（分配时
// 记录的实际字节；0 长度也按 DevBuffer 约定计 1 元素）。d_mom_structs_/
// d_mom_arrays_ 按条目自己的 device() 归卡（σ 段按 [σ*n_gpu + gpu] 顺序追加，
// 不依赖固定步长）；其余表按 [gpu] 下标归卡。
// ============================================================================
namespace {

template <class T>
std::size_t cas_devbuf_bytes_at(const std::vector<ctpwa::DevBuffer<T>>& bufs,
                                std::size_t gpu)
{
    return gpu < bufs.size() ? bufs[gpu].bytes() : 0;
}

template <class T>
std::size_t cas_devbuf_bytes_on_device(
    const std::vector<ctpwa::DevBuffer<T>>& bufs, int gpu)
{
    std::size_t total = 0;
    for (const auto& b : bufs) {
        if (b.device() == gpu) total += b.bytes();
    }
    return total;
}

}  // namespace

std::vector<AmpCasDecay::DeviceBytesBreakdown>
AmpCasDecay::deviceBytesBreakdownPerGpu() const
{
    std::size_t ng = static_cast<std::size_t>(nGpuTables() > 0 ? nGpuTables() : 0);
    auto bump = [&ng](std::size_t n) {
        if (n > ng) ng = n;
    };
    bump(d_slamp_tab_.size());
    bump(d_sign_tab_.size());
    bump(d_mom_tab_.size());
    bump(d_slCombination_.size());
    bump(d_decayNodes_.size());
    bump(d_polarization_map_.size());
    for (const auto& b : d_mom_structs_) {
        if (b.device() >= 0) bump(static_cast<std::size_t>(b.device()) + 1);
    }
    for (const auto& b : d_mom_arrays_) {
        if (b.device() >= 0) bump(static_cast<std::size_t>(b.device()) + 1);
    }
    std::vector<DeviceBytesBreakdown> out(ng);
    for (std::size_t g = 0; g < ng; ++g) {
        DeviceBytesBreakdown& d = out[g];
        d.sl_amp_table = cas_devbuf_bytes_at(d_slamp_tab_, g);
        d.sign_table = cas_devbuf_bytes_at(d_sign_tab_, g);
        d.mom_table = cas_devbuf_bytes_at(d_mom_tab_, g);
        d.sl_combinations = cas_devbuf_bytes_at(d_slCombination_, g);
        d.decay_nodes = cas_devbuf_bytes_at(d_decayNodes_, g);
        d.polarization_map = cas_devbuf_bytes_at(d_polarization_map_, g);
        d.momenta_structs =
            cas_devbuf_bytes_on_device(d_mom_structs_, static_cast<int>(g));
        d.momenta_arrays =
            cas_devbuf_bytes_on_device(d_mom_arrays_, static_cast<int>(g));
    }
    return out;
}

std::vector<std::size_t> AmpCasDecay::currentDeviceBytesPerGpu() const
{
    const auto bd = deviceBytesBreakdownPerGpu();
    std::vector<std::size_t> out(bd.size(), 0);
    for (std::size_t g = 0; g < bd.size(); ++g) out[g] = bd[g].total();
    return out;
}

std::vector<std::size_t> AmpCasDecay::slTablePeakBytesPerGpu() const
{
    const auto bd = deviceBytesBreakdownPerGpu();
    const std::size_t ng = std::max(bd.size(), sl_table_peak_bytes_.size());
    std::vector<std::size_t> out(ng, 0);
    for (std::size_t g = 0; g < sl_table_peak_bytes_.size() && g < ng; ++g)
        out[g] = sl_table_peak_bytes_[g];
    for (std::size_t g = 0; g < bd.size() && g < ng; ++g)
        out[g] = std::max(out[g], bd[g].sl_amp_table);
    return out;
}

std::vector<std::size_t> AmpCasDecay::slTableAuxPeakBytesPerGpu() const
{
    const auto bd = deviceBytesBreakdownPerGpu();
    const std::size_t ng = std::max(bd.size(), aux_peak_bytes_.size());
    std::vector<std::size_t> out(ng, 0);
    for (std::size_t g = 0; g < aux_peak_bytes_.size() && g < ng; ++g)
        out[g] = aux_peak_bytes_[g];
    for (std::size_t g = 0; g < bd.size() && g < ng; ++g)
        out[g] = std::max(out[g], bd[g].auxTotal());
    return out;
}

std::vector<std::size_t> AmpCasDecay::devicePeakBytesPerGpu() const
{
    const auto bd = deviceBytesBreakdownPerGpu();
    const std::size_t ng = std::max(bd.size(), device_peak_bytes_.size());
    std::vector<std::size_t> out(ng, 0);
    for (std::size_t g = 0; g < device_peak_bytes_.size() && g < ng; ++g)
        out[g] = device_peak_bytes_[g];
    for (std::size_t g = 0; g < bd.size() && g < ng; ++g)
        out[g] = std::max(out[g], bd[g].total());
    return out;
}

std::vector<std::size_t> AmpCasDecay::slScratchPeakBytesPerGpu() const
{
    const auto bd = deviceBytesBreakdownPerGpu();
    const std::size_t ng = std::max(bd.size(), sl_scratch_peak_bytes_.size());
    std::vector<std::size_t> out(ng, 0);
    for (std::size_t g = 0; g < sl_scratch_peak_bytes_.size() && g < ng; ++g)
        out[g] = sl_scratch_peak_bytes_[g];
    return out;
}

void AmpCasDecay::updateMemoryPeaks()
{
    const auto bd = deviceBytesBreakdownPerGpu();
    const std::size_t ng = bd.size();
    auto ensure = [ng](std::vector<std::size_t>& v) {
        if (v.size() < ng) v.resize(ng, 0);
    };
    ensure(sl_table_peak_bytes_);
    ensure(aux_peak_bytes_);
    ensure(device_peak_bytes_);
    ensure(sl_scratch_peak_bytes_);
    for (std::size_t g = 0; g < ng; ++g) {
        sl_table_peak_bytes_[g] =
            std::max(sl_table_peak_bytes_[g], bd[g].sl_amp_table);
        aux_peak_bytes_[g] = std::max(aux_peak_bytes_[g], bd[g].auxTotal());
        device_peak_bytes_[g] = std::max(device_peak_bytes_[g], bd[g].total());
    }
}

std::vector<DeviceMomenta*> AmpCasDecay::convertToDeviceMomenta(
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>& finalMomenta,
    const std::map<std::string, int>& particleToIndex,
    const std::vector<DecayNodeHost>& decayChain)
{
    // ⚠ 这里**不再**释放上一批缓冲：同一次 computeSLAmps 会为 σ=0 与每个置换
    // 拓扑各调一次本函数，若在此处释放，则 σ=0 及 σ<n-1 的缓冲会在仍被
    // d_momenta_/d_mom_sigma_ 引用时被释放（use-after-free）。cudaMalloc 通常
    // 复用刚释放的块 → 所有 σ 别名到最后一个置换 → 全同粒子求和退化成单拓扑、
    // 交换标签后 NLL 不再不变（tests/test_identical.py::test_nll_symmetric_under_swap[ident2]）。
    // 本批所有缓冲由下次 computeSLAmps 开头的 releaseMomentaBuffers() 统一释放。

    std::vector<DeviceMomenta*> d_momenta(finalMomenta.size(), nullptr);
    // cudaMalloc(&d_momenta, sizeof(DeviceMomenta));
    // for (size_t i = 0; i < finalMomenta.size(); ++i)
    // {
    //     DeviceMomenta* d_momenta_i;
    //     cudaMalloc(&d_momenta_i, sizeof(DeviceMomenta));
    //     d_momenta.push_back(d_momenta_i);
    // }

    for (size_t i = 0; i < finalMomenta.size(); ++i)
    {
        ctpwa::ensure_device(i);

        // 获取事件数量和粒子数量
        int n_events = finalMomenta[i].begin()->second.size();
        int n_particles = particleToIndex.size();

        // 在主机端分配所有粒子的四动量数组
        std::vector<LorentzVector> host_momenta(n_events * n_particles);
        std::fill(host_momenta.begin(), host_momenta.end(), LorentzVector());

        // 创建粒子计算状态标记
        std::vector<bool> particle_calculated(n_particles, false);

        // 第一步：将末态粒子的四动量复制到对应位置
        for (const auto& particle_momenta : finalMomenta[i])
        {
            const std::string& particle_name = particle_momenta.first;
            const std::vector<LorentzVector>& momenta_vec = particle_momenta.second;

            auto it = particleToIndex.find(particle_name);
            if (it != particleToIndex.end())
            {
                int particle_idx = it->second;
                for (int event_idx = 0; event_idx < n_events; ++event_idx)
                {
                    host_momenta[event_idx * n_particles + particle_idx] = momenta_vec[event_idx];
                }
                particle_calculated[particle_idx] = true;
            }
        }

        // 第二步：根据衰变链逐级计算中间态和初态粒子的四动量
        // 注意：重建索引必须用【原始】索引空间（成员 particleToIndex_）——
        // σ 拓扑时传入的 mapping 是"动量→槽位"的放置映射，而 kernel 按节点
        // 原始索引读动量；中间态动量 = 其子树内（已按 σ 放置的）末态动量之和。
        bool changed = true;
        int max_iterations = decayChain.size() + 1;
        int iteration = 0;

        while (changed && iteration < max_iterations)
        {
            changed = false;

            for (const auto& decay_node : decayChain)
            {
                const std::string& mother = decay_node.mother;
                const std::string& daug1 = decay_node.daug1;
                const std::string& daug2 = decay_node.daug2;

                auto mother_it = particleToIndex_.find(mother);
                auto daug1_it = particleToIndex_.find(daug1);
                auto daug2_it = particleToIndex_.find(daug2);

                if (mother_it == particleToIndex.end() ||
                    daug1_it == particleToIndex.end() ||
                    daug2_it == particleToIndex.end())
                {
                    continue;
                }

                int mother_idx = mother_it->second;
                int daug1_idx = daug1_it->second;
                int daug2_idx = daug2_it->second;

                if (!particle_calculated[mother_idx] &&
                    particle_calculated[daug1_idx] &&
                    particle_calculated[daug2_idx])
                {
                    // 计算所有事件的母粒子四动量
                    for (int event_idx = 0; event_idx < n_events; ++event_idx)
                    {
                        const LorentzVector& daug1_momentum = host_momenta[event_idx * n_particles + daug1_idx];
                        const LorentzVector& daug2_momentum = host_momenta[event_idx * n_particles + daug2_idx];
                        LorentzVector mother_momentum = daug1_momentum + daug2_momentum;
                        host_momenta[event_idx * n_particles + mother_idx] = mother_momentum;
                    }

                    particle_calculated[mother_idx] = true;
                    changed = true;
                }
            }
            iteration++;
        }

        // 第三步：将数据复制到设备
        // 所有权进 DevBuffer（单一所有者），下面只用它的 data() 视图
        d_mom_structs_.emplace_back(static_cast<int>(i), std::size_t{1});
        DeviceMomenta* d_momenta_i = d_mom_structs_.back().data();

        // 在设备端分配四动量数组
        d_mom_arrays_.emplace_back(static_cast<int>(i), host_momenta.size());
        LorentzVector* d_momenta_array = d_mom_arrays_.back().data();
        cudaMemcpy(d_momenta_array, host_momenta.data(), host_momenta.size() * sizeof(LorentzVector), cudaMemcpyHostToDevice);

        // 设置设备端结构体参数
        DeviceMomenta h_momenta;
        h_momenta.momenta = d_momenta_array;
        h_momenta.n_events = n_events;
        h_momenta.n_particles_per_event = n_particles;

        // 将结构体复制到设备
        cudaMemcpy(d_momenta_i, &h_momenta, sizeof(DeviceMomenta), cudaMemcpyHostToDevice);

        d_momenta[i] = d_momenta_i;   // 视图（所有权在 d_mom_structs_ 尾部）
    }

    return d_momenta;
}

// 设备端末态动量展开：由 viewer 提供的末态动量（device）填充每 cas 的粒子槽位，
// 再按拓扑序重建中间态/初态动量。与 host convertToDeviceMomenta 的迭代求和等价
// （拓扑序在 host 预计算，kernel 内无依赖）。
static std::vector<int> buildMomentaTopoOrder(const std::vector<DecayNode>& nodes,
                                              int n_particles)
{
    std::vector<char> is_mother(n_particles, 0), done(n_particles, 0);
    std::vector<char> used(nodes.size(), 0);
    for (const auto& nd : nodes) {
        if (nd.mother_idx < 0 || nd.mother_idx >= n_particles) continue;
        is_mother[nd.mother_idx] = 1;
    }
    for (int p = 0; p < n_particles; ++p)
        if (!is_mother[p]) done[p] = 1;
    std::vector<int> order;
    order.reserve(nodes.size());
    for (size_t iter = 0; iter < nodes.size(); ++iter) {
        bool progressed = false;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (used[i]) continue;
            const DecayNode& nd = nodes[i];
            if (nd.mother_idx < 0 || nd.mother_idx >= n_particles ||
                nd.daug1_idx < 0 || nd.daug1_idx >= n_particles ||
                nd.daug2_idx < 0 || nd.daug2_idx >= n_particles)
                throw std::runtime_error(
                    "AmpCasDecay: device momenta expansion has out-of-range node indices");
            if (done[nd.daug1_idx] && done[nd.daug2_idx] && !done[nd.mother_idx]) {
                used[i] = 1;
                done[nd.mother_idx] = 1;
                order.push_back(static_cast<int>(i));
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    if (order.size() != nodes.size())
        throw std::runtime_error(
            "AmpCasDecay: device momenta expansion cannot topologically order decay nodes");
    return order;
}

CTPWA_KERNEL void expandDeviceMomentaKernel(
    LorentzVector* d_out, int n_events, int n_particles,
    const double* d_final, int n_final, const int* d_final_slots,
    const DecayNode* d_nodes, const int* d_node_order, int n_nodes)
{
    const int event = CTPWA_TID();
    if (event >= n_events) return;
    LorentzVector* row = d_out + static_cast<size_t>(event) * n_particles;
    for (int p = 0; p < n_particles; ++p) row[p] = LorentzVector();
    for (int f = 0; f < n_final; ++f) {
        const int slot = d_final_slots[f];
        if (slot < 0 || slot >= n_particles) continue;
        const double* q = d_final + (static_cast<size_t>(event) * n_final + f) * 4;
        row[slot] = LorentzVector(q[0], q[1], q[2], q[3]);   // E,px,py,pz
    }
    for (int oi = 0; oi < n_nodes; ++oi) {
        const DecayNode& nd = d_nodes[d_node_order[oi]];
        row[nd.mother_idx] = row[nd.daug1_idx] + row[nd.daug2_idx];
    }
}

std::vector<DeviceMomenta*> AmpCasDecay::convertToDeviceMomentaFromDevice(
    const DeviceFinalMomentaView& view,
    const std::map<std::string, int>& placement_map,
    const std::vector<DecayNodeHost>& /*decayChain*/)
{
    if (view.device != 0)
        throw std::runtime_error(
            "AmpCasDecay::convertToDeviceMomentaFromDevice: only device 0 supported");
    if (!view.data)
        throw std::runtime_error(
            "AmpCasDecay::convertToDeviceMomentaFromDevice: null device momenta");
    const int n_events = view.n_events;
    const int n_final = view.n_final;
    const int n_particles = static_cast<int>(particleToIndex_.size());
    if (n_final != static_cast<int>(view.final_state_order.size()))
        throw std::runtime_error(
            "AmpCasDecay::convertToDeviceMomentaFromDevice: n_final (" +
            std::to_string(n_final) + ") != final_state_order size (" +
            std::to_string(view.final_state_order.size()) + ")");

    std::vector<int> final_slots(static_cast<std::size_t>(n_final), -1);
    for (int f = 0; f < n_final; ++f) {
        const std::string& name = view.final_state_order[static_cast<std::size_t>(f)];
        auto it = placement_map.find(name);
        if (it == placement_map.end())
            throw std::runtime_error(
                "AmpCasDecay::convertToDeviceMomentaFromDevice: final state '" + name +
                "' missing from placement map");
        if (it->second < 0 || it->second >= n_particles)
            throw std::runtime_error(
                "AmpCasDecay::convertToDeviceMomentaFromDevice: final state '" + name +
                "' slot out of range");
        final_slots[static_cast<std::size_t>(f)] = it->second;
    }

    const std::vector<DecayNode> h_nodes = getHostDecayNodes();
    const std::vector<int> topo = buildMomentaTopoOrder(h_nodes, n_particles);

    ctpwa::ensure_device(0);
    d_mom_structs_.emplace_back(0, std::size_t{1});
    DeviceMomenta* d_momenta_i = d_mom_structs_.back().data();
    d_mom_arrays_.emplace_back(0, static_cast<std::size_t>(n_events) *
                                      static_cast<std::size_t>(n_particles));
    LorentzVector* d_array = d_mom_arrays_.back().data();

    // slots 与 topo 序共用一块临时 int 缓冲（n_final + n_nodes 个）。
    ctpwa::DevBuffer<int> d_pack;
    d_pack.allocate(0, static_cast<std::size_t>(n_final) + topo.size());
    if (n_final > 0)
        cudaMemcpy(d_pack.data(), final_slots.data(),
                   static_cast<std::size_t>(n_final) * sizeof(int), cudaMemcpyHostToDevice);
    if (!topo.empty())
        cudaMemcpy(d_pack.data() + n_final, topo.data(),
                   topo.size() * sizeof(int), cudaMemcpyHostToDevice);
    ctpwa::DevBuffer<DecayNode> d_nodes;
    d_nodes.allocate(0, std::max<std::size_t>(1, h_nodes.size()));
    if (!h_nodes.empty())
        cudaMemcpy(d_nodes.data(), h_nodes.data(),
                   h_nodes.size() * sizeof(DecayNode), cudaMemcpyHostToDevice);

    if (n_events > 0) {
        const int blockSize = 128;
        const int grid = (n_events + blockSize - 1) / blockSize;
        CTPWA_LAUNCH(expandDeviceMomentaKernel, grid, blockSize, 0,
            d_array, n_events, n_particles, view.data, n_final,
            d_pack.data(), d_nodes.data(), d_pack.data() + n_final,
            static_cast<int>(topo.size()));
        cudaError_t e = cudaDeviceSynchronize();
        if (e == cudaSuccess) e = cudaGetLastError();
        if (e != cudaSuccess) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "AmpCasDecay::convertToDeviceMomentaFromDevice: kernel failed: %s",
                     cudaGetErrorString(e));
            throw std::runtime_error(buf);
        }
    }

    DeviceMomenta h;
    h.momenta = d_array;
    h.n_events = n_events;
    h.n_particles_per_event = n_particles;
    cudaMemcpy(d_momenta_i, &h, sizeof(DeviceMomenta), cudaMemcpyHostToDevice);
    return { d_momenta_i };
}

void AmpCasDecay::computeSLAmps(const std::vector<std::map<std::string, std::vector<LorentzVector>>>& finalMomenta)
{
    computeSLAmpsImpl(&finalMomenta, nullptr);
}

void AmpCasDecay::computeSLAmpsFromDevice(const DeviceFinalMomentaView& view)
{
    computeSLAmpsImpl(nullptr, &view);
}

void AmpCasDecay::computeSLAmpsImpl(
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>* finalMomenta,
    const DeviceFinalMomentaView* device_view)
{
    // M2/2A：运行期会多次复用同一 cas（每次 evaluate 一批新 momenta）。先校验输入，
    // 避免半途抛错留下不一致的表；nEvents_ 必须按本次调用清空重建（旧实现只
    // push_back，复用 cas 时会累积陈旧事件数）。
    const int n_gpu = device_view ? 1 : static_cast<int>(finalMomenta->size());
    if (n_gpu <= 0)
        throw std::runtime_error("AmpCasDecay::computeSLAmps: finalMomenta is empty");
    // Phase 2C 复审加固（Runtime 单 scan context，k≤cap 复用）：允许本批 GPU 数
    // finalMomenta.size() ≤ n_gpu_hint_（cap）；表按本次实际 k 重建，getAmps/
    // reComputeAmps 以调用方 A_ptrs.size()=k 为准。超过 cap 仍显式报错。
    if (n_gpu_hint_ > 0 && n_gpu > n_gpu_hint_)
        throw std::runtime_error(
            "AmpCasDecay::computeSLAmps: finalMomenta size (" +
            std::to_string(n_gpu) + ") > nGpuTables hint (" +
            std::to_string(n_gpu_hint_) + ")");
    if (device_view) {
        if (!device_view->data)
            throw std::runtime_error(
                "AmpCasDecay::computeSLAmps: device momenta data is null");
        if (device_view->device != 0)
            throw std::runtime_error(
                "AmpCasDecay::computeSLAmps: device momenta only supports device 0");
        if (device_view->n_events < 0 ||
            device_view->n_final != static_cast<int>(device_view->final_state_order.size()))
            throw std::runtime_error(
                "AmpCasDecay::computeSLAmps: invalid device momenta view shape");
    } else {
        for (size_t i = 0; i < finalMomenta->size(); ++i) {
            if ((*finalMomenta)[i].empty())
                throw std::runtime_error(
                    "AmpCasDecay::computeSLAmps: finalMomenta[" + std::to_string(i) +
                    "] is empty (expected at least one entry per final-state particle)");
        }
    }
    nEvents_.clear();
    // ⚠ 释放上一次调用留下的表：下面是"resize 后直接 cudaMalloc 覆盖成员指针"的写法，
    //   旧分配只在析构函数里释放 → 每调用一次就泄漏一整组表（issue #3 的根因：
    //   getFitFractions/getEfficiency 每个 batch 调用一次 computeSLAmps，
    //   实测每调用泄漏 ~1.5-2.2 GB，两次调用就把卡吃干 → cudaMalloc 失败 →
    //   旧代码不检查返回值 → nullptr 进 kernel → illegal memory access）。
    // 本轮表的所有权都在 DevBuffer 里：clear() 即在各自设备上释放（无需切设备），
    // 随后按 GPU 数重建空槽，下面逐 GPU 分配。
    d_slamp_tab_.clear();
    d_mom_tab_.clear();
    d_sign_tab_.clear();
    d_decayNodes_.clear();
    d_slCombination_.clear();
    d_polarization_map_.clear();
    d_slamp_tab_.resize(static_cast<std::size_t>(n_gpu));
    d_mom_tab_.resize(static_cast<std::size_t>(n_gpu));
    d_sign_tab_.resize(static_cast<std::size_t>(n_gpu));
    d_decayNodes_.resize(static_cast<std::size_t>(n_gpu));
    d_slCombination_.resize(static_cast<std::size_t>(n_gpu));
    d_polarization_map_.resize(static_cast<std::size_t>(n_gpu));

    // 所有粒子及其索引
    std::set<std::string> allParticles;
    for (const auto& node : desc_.nodes())
    {
        allParticles.insert(node.mother);
        allParticles.insert(node.daug1);
        allParticles.insert(node.daug2);
    }
    if (device_view) {
        for (const auto& name : device_view->final_state_order)
            allParticles.insert(name);
    } else {
        for (const auto& pair : (*finalMomenta)[0])
            allParticles.insert(pair.first);
    }
    if (model_indices_prepared_) {
        // 与 prepareModelIndices 建立的权威索引空间逐项核对：addBlock 已按那份
        // 索引写入 DeviceResonance.particle_idx，若这里悄悄改序会造成运行期错位。
        std::map<std::string, int> check;
        int index = 0;
        for (const auto& name : allParticles) check[name] = index++;
        if (check != particleToIndex_) {
            throw std::runtime_error(
                "AmpCasDecay::computeSLAmps: final momenta particle set/order does "
                "not match prepareModelIndices() index space (pass the same "
                "final-state order used for prepareModelIndices)");
        }
    } else {
        int index = 0;
        for (const auto& name : allParticles)
        {
            particleToIndex_[name] = index++;
        }
    }
    if (!device_view) {
        const auto& f0 = (*finalMomenta)[0];
        auto it1 = f0.find("pi01");
        if (it1 != f0.end() && it1->second.size() > 8000) {
            const auto& p = it1->second[8000];
        }
    }
    // 全同粒子置换拓扑（在权威 index 空间内）：预计算可用则直接消费（INV-01），
    // 否则回退旧 buildPermTopologies。
    if (!applyPrecomputedPermTopology()) buildPermTopologies();
    int nSigma = static_cast<int>(h_signs_.size());
    // 本批开始：释放上一批遗留的每-σ 四动量缓冲（见 releaseMomentaBuffers 注释）
    releaseMomentaBuffers();
    // SL 组合：预计算优先（不重做笛卡尔积），否则 fallback 计算一次；不再逐 GPU 重复。
    const auto slCombinations = getSLCombinations();
    desc_.setNSLCombs(slCombinations.size());
    // 所有四动量都入设备端
    if (device_view) {
        d_momenta_ = convertToDeviceMomentaFromDevice(
            *device_view, particleToIndex_, desc_.nodes());
    } else {
        d_momenta_ = convertToDeviceMomenta(*finalMomenta, particleToIndex_, desc_.nodes());
    }
    // 每 σ 拓扑的重建四动量（σ=0 复用 d_momenta_；σ≥1 用交换映射重建——
    // 中间态动量随末态交换重新求和，这是置换正确性的关键）
    d_mom_sigma_.clear();
    d_mom_sigma_.push_back(d_momenta_);
    for (size_t m = 0; m < h_perm_maps_.size(); ++m) {
        if (device_view)
            d_mom_sigma_.push_back(convertToDeviceMomentaFromDevice(
                *device_view, h_perm_maps_[m], desc_.nodes()));
        else
            d_mom_sigma_.push_back(convertToDeviceMomenta(
                *finalMomenta, h_perm_maps_[m], desc_.nodes()));
    }

    for (size_t i = 0; i < static_cast<size_t>(n_gpu); ++i)
    {
        ctpwa::ensure_device(i);

        // 计算事件数和极化态数
        if (device_view)
            nEvents_.push_back(static_cast<size_t>(device_view->n_events));
        else
            nEvents_.push_back((*finalMomenta)[i].begin()->second.size());

        // 准备使用索引的衰变节点
        std::vector<DecayNode> host_decayNodes = getHostDecayNodes();

        // 准备衰变链信息
        std::vector<int> host_dj, host_dj1, host_dj2;
        for (size_t i = 0; i < desc_.nodes().size(); ++i)
        {
            const auto& node = desc_.nodes()[i];
            auto jvals = node.amp.getJValues();
            host_dj.push_back(std::get<0>(jvals));  // dj
            host_dj1.push_back(std::get<1>(jvals)); // dj1
            host_dj2.push_back(std::get<2>(jvals)); // dj2
        }

        // 分配 SL 振幅 tab（nSigma 行：σ=0 恒等 + 置换拓扑）
        // 显存硬检查（初始化时执行，per-GPU 按分摊后事件数）：
        // nPolar/链长大时 slamp 表是最易爆的 buffer，提前明确报错
        // （Analysis::checkCapacity 的预检拿不到 nSigma，这里是精确值）
        size_t slamp_row = (size_t)nEvents_[i] * nPolarizations_ * desc_.nSLCombs();
        size_t slamp_bytes = (size_t)nSigma * slamp_row * sizeof(thrust::complex<double>);
        {
            size_t free_b = 0, total_b = 0;
            // Phase 2C（P2C.3）：统一走后端查询原语；失败显式报错，绝不以
            // total_memory 兜底（旧实现失败时 free_b=0，会被误报成 0 MiB）。
            if (!ctpwa::query_device_memory(static_cast<int>(i), &free_b, &total_b)) {
                // free_b 在调用失败时仍是初始值 0；不能把此前的 CUDA 错误
                // 误报成"实际显存只剩 0 MiB"。保留真正的错误原因。
                std::cerr << "ERROR: query_device_memory 在 GPU " << i << " 上失败"
                          << "（这不是显存为 0；请检查此前的 kernel/指针错误）"
                          << std::endl;
                throw std::runtime_error(
                    std::string("query_device_memory failed on GPU ") + std::to_string(i));
            }
            if (slamp_bytes > free_b) {
                std::cerr << "ERROR: 显存不足——GPU " << i << " 的 slamp 表需要 "
                          << slamp_bytes / 1e6 << " MiB，仅剩 " << free_b / 1e6
                          << " MiB（nSL=" << desc_.nSLCombs() << " nEv=" << nEvents_[i]
                          << " nPol=" << nPolarizations_ << " nSigma=" << nSigma
                          << "）。请减少事件数、缩短衰变链或使用多 GPU 分摊。" << std::endl;
                throw std::runtime_error("slamp table exceeds device memory");
            }
        }
        d_slamp_tab_[i].allocate(static_cast<int>(i),
                                 slamp_bytes / sizeof(thrust::complex<double>));
        if (!d_slamp_tab_[i].data()) {
            std::cerr << "ERROR: slamp 表分配失败（需要 " << slamp_bytes / 1e6
                      << " MiB）" << std::endl;
            throw std::runtime_error("slamp table allocation failed");
        }
        if (nSigma > 1) {
            d_sign_tab_[i].allocate(static_cast<int>(i), (size_t)nSigma);
            cudaMemcpy(d_sign_tab_[i].data(), h_signs_.data(),
                       (size_t)nSigma * sizeof(double), cudaMemcpyHostToDevice);
            // σ 动量数组（DeviceMomenta 值拷贝，每项含各自的 momenta 指针）
            // σ 动量数组：DeviceMomenta 结构体在设备端，须 D2H 拷贝取值
            std::vector<DeviceMomenta> h_mom_arr(nSigma);
            for (int s = 0; s < nSigma; ++s)
                cudaMemcpy(&h_mom_arr[s], d_mom_sigma_[s][i],
                           sizeof(DeviceMomenta), cudaMemcpyDeviceToHost);
            d_mom_tab_[i].allocate(static_cast<int>(i), (size_t)nSigma);
            cudaMemcpy(d_mom_tab_[i].data(), h_mom_arr.data(),
                       (size_t)nSigma * sizeof(DeviceMomenta), cudaMemcpyHostToDevice);
        }

        // 准备设备端的衰变链信息（FastSLAmp 是唯一 SL 振幅核；旧 computeSLAmpKernel
        // 路径与 CTPWA_FAST_SLAMP 开关已移除，CUDA/CPU 共用同一实现）。
        d_decayNodes_[i].allocate(static_cast<int>(i), desc_.nodes().size());
        cudaMemcpy(d_decayNodes_[i].data(), host_decayNodes.data(),
                   desc_.nodes().size() * sizeof(DecayNode), cudaMemcpyHostToDevice);

        // 准备设备端的 SL 组合（combo-major / node-minor 扁平布局，FastPlan 契约）。
        std::vector<SL> host_slCombinations;
        host_slCombinations.reserve(desc_.nSLCombs() * desc_.nodes().size());
        for (size_t slIdx = 0; slIdx < slCombinations.size(); ++slIdx)
        {
            for (const auto& sl : slCombinations[slIdx])
            {
                host_slCombinations.push_back(sl);
            }
        }

        d_slCombination_[i].allocate(static_cast<int>(i), host_slCombinations.size());
        cudaMemcpy(d_slCombination_[i].data(), host_slCombinations.data(),
                   host_slCombinations.size() * sizeof(SL), cudaMemcpyHostToDevice);

        // 上传极化 mask 到设备
        if (!h_polarization_map_.empty()) {
            d_polarization_map_[i].allocate(static_cast<int>(i), h_polarization_map_.size());
            cudaMemcpy(d_polarization_map_[i].data(), h_polarization_map_.data(),
                h_polarization_map_.size() * sizeof(int), cudaMemcpyHostToDevice);
        }

        // 无事件或空 SL 表：不建表、不分配 SL scratch；保持与计划一致的 0 峰值。
        if (nEvents_[i] == 0 || desc_.nSLCombs() == 0 || host_slCombinations.empty())
            continue;

        // ---- FastSLAmp 计划 + 预算（与 ExecutionPlan 共享 SLAmpBudget.h）----
        FastPlan fast_plan = build_fast_plan((int)desc_.nSLCombs(), host_decayNodes,
            host_dj, host_dj1, host_dj2, host_slCombinations);
        if (fast_plan.nSL <= 0 || fast_plan.maxAmp <= 0 || fast_plan.transT <= 0)
            throw std::runtime_error("FastSLAmp: invalid plan");

        std::vector<int> budget_sl_L;
        budget_sl_L.reserve(host_slCombinations.size());
        for (const auto& sl : host_slCombinations) budget_sl_L.push_back(sl.L);
        std::vector<std::string> budget_mother, budget_daug1, budget_daug2;
        budget_mother.reserve(host_decayNodes.size());
        budget_daug1.reserve(host_decayNodes.size());
        budget_daug2.reserve(host_decayNodes.size());
        for (const auto& nd : desc_.nodes()) {
            budget_mother.push_back(nd.mother);
            budget_daug1.push_back(nd.daug1);
            budget_daug2.push_back(nd.daug2);
        }
        const ctpwa::FastSLAmpBudget fast_budget =
            ctpwa::fast_slamp_budget_from_arrays(
                host_dj, host_dj1, host_dj2,
                budget_mother, budget_daug1, budget_daug2, budget_sl_L);
        const std::size_t fast_scratch_per_ev = fast_budget.scratch_per_sl;
        if (fast_scratch_per_ev == 0 ||
            fast_scratch_per_ev !=
                static_cast<std::size_t>(3 * fast_plan.maxAmp + fast_plan.transT)) {
            throw std::runtime_error("FastSLAmp: budget/plan scratch mismatch");
        }
        const std::size_t ttab_elems =
            (std::size_t)(FT_MAXD + 1) * FT_MAXD * FT_MAXD * FT_MAXTERMS;
        const std::size_t table_bytes =
            (fast_plan.dims.size() + fast_plan.desc.size() +
             fast_plan.cgOff.size() + fast_plan.sphOff.size()) * sizeof(int) +
            (2 * static_cast<std::size_t>(fast_plan.slCgStride) +
             static_cast<std::size_t>(fast_plan.slSphStride)) * sizeof(double) +
            ttab_elems * sizeof(FTEntry);
        if (table_bytes != fast_budget.table_bytes) {
            throw std::runtime_error("FastSLAmp: budget/plan table mismatch");
        }

        // 批次大小按 FastSLAmp 每事件 scratch 上界（默认 ≤ 1M 事件/批；可用
        // CTPWA_SL_BATCH_MB 调低）。计划层 sl_scratch_peak_for_gpu 使用同一公式。
        int batch_size = 1000000;
        {
            const std::size_t elem_bytes = sizeof(thrust::complex<double>);
            const std::size_t per_batch =
                static_cast<std::size_t>(batch_size) * fast_scratch_per_ev * elem_bytes;
            const std::size_t cap = sl_batch_bytes_;
            if (per_batch > cap && fast_scratch_per_ev > 0) {
                batch_size = std::max(1, static_cast<int>(
                    cap / (fast_scratch_per_ev * elem_bytes)));
            }
        }
        const int blockSize = 256;

        // ---- 驻留表（per-call，调用结束释放；内存计入 sl_scratch_peak）----
        // int 表与 double 表各打成一个连续缓冲（减少设备分配次数；指针偏移与
        // FastPlan/SLAmpBudget 的 table_bytes 口径一致）。
        ctpwa::DevBuffer<int> fast_ints;
        ctpwa::DevBuffer<double> fast_doubles;
        ctpwa::DevBuffer<FTEntry> fast_ttab;
        auto alloc_dev = [&](auto& buf, std::size_t n) {
            buf.allocate(static_cast<int>(i), n);
            if (!buf.data())
                throw std::runtime_error("FastSLAmp 设备缓冲分配失败");
        };
        auto copy_to = [&](auto* dst, const auto& v) {
            if (v.empty()) return;
            const cudaError_t e = cudaMemcpy(dst, v.data(),
                v.size() * sizeof(v[0]), cudaMemcpyHostToDevice);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("FastSLAmp H2D 失败: ") +
                                         cudaGetErrorString(e));
        };
        const std::size_t n_dims = fast_plan.dims.size();
        const std::size_t n_desc = fast_plan.desc.size();
        const std::size_t n_cgoff = fast_plan.cgOff.size();
        const std::size_t n_sphoff = fast_plan.sphOff.size();
        const std::size_t n_ints = n_dims + n_desc + n_cgoff + n_sphoff;
        const std::size_t n_doubles =
            2u * static_cast<std::size_t>(fast_plan.slCgStride) +
            static_cast<std::size_t>(fast_plan.slSphStride);
        alloc_dev(fast_ints, n_ints);
        alloc_dev(fast_doubles, n_doubles);
        alloc_dev(fast_ttab, ttab_elems);
        int* fast_dims = fast_ints.data();
        int* fast_desc = fast_dims + n_dims;
        int* fast_cgoff = fast_desc + n_desc;
        int* fast_sphoff = fast_cgoff + n_cgoff;
        double* fast_cg1 = fast_doubles.data();
        double* fast_cg2 = fast_cg1 + fast_plan.slCgStride;
        double* fast_sph = fast_cg2 + fast_plan.slCgStride;
        copy_to(fast_dims, fast_plan.dims);
        copy_to(fast_desc, fast_plan.desc);
        copy_to(fast_cgoff, fast_plan.cgOff);
        copy_to(fast_sphoff, fast_plan.sphOff);

        // 事件无关表：Wigner-D 项表 + CG/球谐归一化。CUDA/CPU 共用同一 kernel。
        const int total_tt = (FT_MAXD + 1) * FT_MAXD * FT_MAXD;
        CTPWA_LAUNCH(k_prep_trans_table, (total_tt + 63) / 64, 64, 0,
            fast_ttab.data(), FT_MAXD + 1);
        const int total_tab = fast_plan.nSL * fast_plan.nNodes;
        CTPWA_LAUNCH(k_prep_fast_tables, (total_tab + 63) / 64, 64, 0,
            d_slCombination_[i].data(), fast_dims,
            fast_plan.nNodes, fast_plan.nSL,
            fast_cgoff, fast_sphoff,
            fast_cg1, fast_cg2, fast_sph);
        cudaDeviceSynchronize();
        {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("FastSLAmp 预计算失败: ") +
                                         cudaGetErrorString(e));
        }

        // Phase 2C：记录 computeSLAmps 内临时 kernel scratch 峰值（FastSLAmp
        // 单批 n_events*fast_scratch_per_ev*16B + 表；与 ExecutionPlan 公式一致）。
        {
            std::size_t batch_bytes = 0;
            for (int start = 0; start < nEvents_[i]; start += batch_size) {
                const int n_events =
                    (start + batch_size <= nEvents_[i])
                        ? batch_size
                        : static_cast<int>(nEvents_[i]) - start;
                batch_bytes = std::max(
                    batch_bytes,
                    static_cast<std::size_t>(n_events) * fast_scratch_per_ev *
                        sizeof(thrust::complex<double>));
            }
            if (sl_scratch_peak_bytes_.size() <= i)
                sl_scratch_peak_bytes_.resize(static_cast<std::size_t>(i) + 1, 0);
            sl_scratch_peak_bytes_[i] =
                std::max(sl_scratch_peak_bytes_[i], batch_bytes + table_bytes);
        }

        // 逐 σ 计算 SL 振幅（σ=0 恒等；σ≥1 用重建动量）；每批 scratch 在批末释放。
        for (int s = 0; s < nSigma; ++s)
        {
            thrust::complex<double>* target =
                d_slamp_tab_[i].data() + (size_t)s * slamp_row;
            const DeviceMomenta* dm = d_mom_sigma_[s][i];
            for (int start = 0; start < nEvents_[i]; start += batch_size)
            {
                const int n_events =
                    (start + batch_size <= nEvents_[i])
                        ? batch_size
                        : static_cast<int>(nEvents_[i]) - start;
                ctpwa::DevBuffer<thrust::complex<double>> fscratch(
                    static_cast<int>(i),
                    (std::size_t)n_events * 3u * (std::size_t)fast_plan.maxAmp);
                ctpwa::DevBuffer<thrust::complex<double>> ftrans(
                    static_cast<int>(i),
                    (std::size_t)n_events * (std::size_t)fast_plan.transT);
                if (!fscratch.data() || !ftrans.data())
                    throw std::runtime_error("FastSLAmp 每批 scratch 分配失败");
                const int grid = (n_events + blockSize - 1) / blockSize;
                CTPWA_LAUNCH_P((&computeSLAmpKernelFast<0>), grid, blockSize, 0,
                    target, fscratch.data(), ftrans.data(), dm,
                    d_decayNodes_[i].data(), fast_dims,
                    d_slCombination_[i].data(), fast_plan.nSL, n_events,
                    nPolarizations_, (int)desc_.nodes().size(),
                    fast_desc, fast_cgoff, fast_sphoff,
                    fast_cg1, fast_cg2, fast_sph,
                    fast_ttab.data(), fast_plan.maxAmp, fast_plan.transT,
                    (size_t)0, (size_t)0,
                    d_polarization_map_.empty() ? nullptr
                                                : d_polarization_map_[i].data(),
                    nPolarizations_total_, (int)nEvents_[i], start);
                cudaDeviceSynchronize();
                const cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess)
                    throw std::runtime_error(
                        std::string("CUDA error in computeSLAmpFast: ") +
                        cudaGetErrorString(err));
            }
        }

        // 注意: 这里**不能**释放本次分配的 momenta 缓冲——d_momenta_/d_mom_sigma_ 是
        // 成员，后续路径（reComputeAmps 等）仍会引用；实测在函数末尾 cudaFree 会让
        // 上下文出现非法访问（后续设备显存查询返回 0）。释放只能发生在
        // "确定该实例不再被使用"时（见 convertToDeviceMomenta 开头的上一轮释放）。
    }
    // Phase 2C：本批表分配完成后更新 cas 持有量峰值（主表/辅助表分别记录）。
    updateMemoryPeaks();
}

void AmpCasDecay::getAmps(std::vector<ctComplex*>& d_amplitudes,
    const std::vector<const DeviceResonance*>& d_resonances,
    const std::vector<const double*>& d_all_params,
    const std::vector<const double*>& d_all_channels,
    const std::vector<const int*>& d_amp_offsets,
    const std::vector<const int*>& d_event_offsets,
    const std::vector<int>& num_offsets,
    int resonance_count,
    const int site,
    const int n_amplitudes,
    bool out_float)
{
    // 复审阻断②（task-36）：所有设备指针来自 AmpCalc 持久缓冲（block metadata +
    // offset cache）；本函数只切设备/发射 kernel/同步与错误检查，不做任何瞬态
    // 设备分配、host 元数据构建或 H2D 上传。
    const std::size_t k = d_amplitudes.size();
    if (k == 0) return;
    auto require_rows = [k](std::size_t n, const char* what) {
        if (n < k)
            throw std::runtime_error(
                std::string("AmpCasDecay::getAmps: ") + what + " rows (" +
                std::to_string(n) + ") < active GPUs (" + std::to_string(k) + ")");
    };
    require_rows(d_resonances.size(), "d_resonances");
    require_rows(d_all_params.size(), "d_all_params");
    require_rows(d_all_channels.size(), "d_all_channels");
    require_rows(d_amp_offsets.size(), "d_amp_offsets");
    require_rows(d_event_offsets.size(), "d_event_offsets");
    if (num_offsets.size() < k)
        throw std::runtime_error(
            "AmpCasDecay::getAmps: num_offsets rows (" +
            std::to_string(num_offsets.size()) + ") < active GPUs (" +
            std::to_string(k) + ")");
    // SL/动量/节点表由 computeSLAmps 按本次活性 k 建立；显式校验活性行存在。
    require_rows(d_momenta_.size(), "d_momenta_");
    require_rows(d_slamp_tab_.size(), "d_slamp_tab_");
    require_rows(d_slCombination_.size(), "d_slCombination_");
    require_rows(d_mom_tab_.size(), "d_mom_tab_");
    require_rows(d_sign_tab_.size(), "d_sign_tab_");
    require_rows(d_decayNodes_.size(), "d_decayNodes_");

    for (size_t i = 0; i < k; ++i)
    {
        ctpwa::ensure_device(i);

        // skip empty calls (no SL combos or no resonances for this combination)
        if (nEvents_[i] == 0 || desc_.nSLCombs() == 0 || resonance_count == 0) {
            continue;
        }
        const int num_offsets_i = num_offsets[i];
        if (!d_resonances[i] || !d_amp_offsets[i] || !d_event_offsets[i]) {
            throw std::runtime_error(
                "AmpCasDecay::getAmps: null persistent metadata/offset pointer on GPU " +
                std::to_string(i) + " (resonance_count=" +
                std::to_string(resonance_count) + ", num_offsets=" +
                std::to_string(num_offsets_i) + ")");
        }

        // 设置核函数配置
        dim3 blockDim(256);
        // 一维化：工作项数 = SL 组合数 × 事件数（kernel 内用 tid/nEvents 还原二维下标）
        dim3 gridDim((static_cast<size_t>(desc_.nSLCombs()) * nEvents_[i] + blockDim.x - 1) /
                     blockDim.x);

        // 调用核函数计算振幅（nPolar 分派见 polMode）
        int nPol_here = (int)nPolarizations_;
        int m = polMode();
        if (m == 0) {  // auto：选最小满足的 A 档位，>1024 降级 B16
            m = 1;
            if (nPol_here > 256) m = 2;
            if (nPol_here > 512) m = 3;
            if (nPol_here > 1024) m = 5;
        }
        // 输出精度由第一实参推导（ctComplex*/float2*）——switch 只写一份，双实例化
        auto launchAmps = [&](auto* out_amp) {
            // 模板实参 Out 原本由实参推导；CTPWA_LAUNCH_P 取函数指针后无法推导，
            // 因此这里显式给出（float2* → float2，ctComplex* → ctComplex）。
            using OutA = std::remove_pointer_t<decltype(out_amp)>;
            switch (m) {
            case 2:
                CTPWA_LAUNCH_P((&computeAmpsKernelT<0, 512, OutA>), gridDim, blockDim, 0, 
                    out_amp, d_momenta_[i], d_slCombination_[i].data(),
                    d_slamp_tab_[i].data(), getNSigma(), d_mom_tab_[i].data(), d_sign_tab_[i].data(),
                    d_resonances[i], resonance_count, d_all_params[i], d_all_channels[i],
                    d_decayNodes_[i].data(), desc_.nodes().size(), nEvents_[i], desc_.nSLCombs(),
                    nPolarizations_, d_amp_offsets[i], d_event_offsets[i], num_offsets_i,
                    n_amplitudes, site, 0);
                break;
            case 3:
                CTPWA_LAUNCH_P((&computeAmpsKernelT<0, 1024, OutA>), gridDim, blockDim, 0, 
                    out_amp, d_momenta_[i], d_slCombination_[i].data(),
                    d_slamp_tab_[i].data(), getNSigma(), d_mom_tab_[i].data(), d_sign_tab_[i].data(),
                    d_resonances[i], resonance_count, d_all_params[i], d_all_channels[i],
                    d_decayNodes_[i].data(), desc_.nodes().size(), nEvents_[i], desc_.nSLCombs(),
                    nPolarizations_, d_amp_offsets[i], d_event_offsets[i], num_offsets_i,
                    n_amplitudes, site, 0);
                break;
            case 4:
                for (int k0 = 0; k0 < nPol_here; k0 += 8)
                    CTPWA_LAUNCH_P((&computeAmpsKernelT<8, 8, OutA>), gridDim, blockDim, 0, 
                        out_amp, d_momenta_[i], d_slCombination_[i].data(),
                        d_slamp_tab_[i].data(), getNSigma(), d_mom_tab_[i].data(), d_sign_tab_[i].data(),
                        d_resonances[i], resonance_count, d_all_params[i], d_all_channels[i],
                        d_decayNodes_[i].data(), desc_.nodes().size(), nEvents_[i], desc_.nSLCombs(),
                        nPolarizations_, d_amp_offsets[i], d_event_offsets[i], num_offsets_i,
                        n_amplitudes, site, k0);
                break;
            case 5:
                for (int k0 = 0; k0 < nPol_here; k0 += 16)
                    CTPWA_LAUNCH_P((&computeAmpsKernelT<16, 16, OutA>), gridDim, blockDim, 0, 
                        out_amp, d_momenta_[i], d_slCombination_[i].data(),
                        d_slamp_tab_[i].data(), getNSigma(), d_mom_tab_[i].data(), d_sign_tab_[i].data(),
                        d_resonances[i], resonance_count, d_all_params[i], d_all_channels[i],
                        d_decayNodes_[i].data(), desc_.nodes().size(), nEvents_[i], desc_.nSLCombs(),
                        nPolarizations_, d_amp_offsets[i], d_event_offsets[i], num_offsets_i,
                        n_amplitudes, site, 0);
                break;
            default:  // 1 = A256：全量单 launch
                CTPWA_LAUNCH_P((&computeAmpsKernelT<0, 256, OutA>), gridDim, blockDim, 0, 
                    out_amp, d_momenta_[i], d_slCombination_[i].data(),
                    d_slamp_tab_[i].data(), getNSigma(), d_mom_tab_[i].data(), d_sign_tab_[i].data(),
                    d_resonances[i], resonance_count, d_all_params[i], d_all_channels[i],
                    d_decayNodes_[i].data(), desc_.nodes().size(), nEvents_[i], desc_.nSLCombs(),
                    nPolarizations_, d_amp_offsets[i], d_event_offsets[i], num_offsets_i,
                    n_amplitudes, site, 0);
                break;
            }
        };
        if (out_float)
            launchAmps(reinterpret_cast<float2*>(d_amplitudes[i]));
        else
            launchAmps(d_amplitudes[i]);

        cudaDeviceSynchronize();

        // 检查CUDA错误
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::cerr << "CUDA error in computeAmps: " << cudaGetErrorString(err)
                << std::endl;
        }
    }
}

void AmpCasDecay::releaseStaticData()
{
    if (slamp_released_) return;
    // Phase 2C：释放前先把当前持有量计入峰值（之后被释放的表仍保留峰值报告，
    // 供 FitExecutionPlan sl_table_peak 对账；current 则随释放下降）。
    updateMemoryPeaks();
    // 释放 slamp 表（nSigma×nSL×nEv×nPol，本 cas 最大的常驻块）与 σ 相关表。
    // σ=0 恒等动量 d_momenta_ 保留（体积小；本轮只释放大表）。
    for (size_t g = 0; g < d_slamp_tab_.size(); ++g) {
        d_slamp_tab_[g].reset();      // 在各自设备上释放，无需切设备
        if (g < d_mom_tab_.size()) d_mom_tab_[g].reset();
        if (g < d_sign_tab_.size()) d_sign_tab_[g].reset();
    }
    // σ≥1 的全同粒子置换重建动量（仅 nSigma>1 的 cas 分配）。
    // P2：所有权唯一（d_mom_structs_/d_mom_arrays_ 的尾部），这里只把所有者
    // 向量 resize 回 n_gpu（σ=0 段）——DevBuffer 析构自动在各自设备上释放，
    // 不再需要"按指针匹配把条目从另一张登记表里摘掉"那套补偿逻辑。
    releasePermMomenta();
    slamp_released_ = true;
    // 逐链释放日志注释掉（真实分析每 ctor 刷屏）; 诊断时取消注释
    // fprintf(stderr, "[ctpwa] releaseStaticData: 链 %s 无自由参数，静态 SL 表已释放\n",
    //         chain_name_.c_str());
}

// 振幅输出写入辅助: 计算恒在 double, 输出按 Out 存 float2(混合精度省显存)或 ctComplex(原生)
template<typename Out>
__device__ inline Out cplxOut(double re, double im) {
    if constexpr (std::is_same_v<Out, ctComplex>) {
        return ctMake(re, im);
    } else {
        return make_float2((float)re, (float)im);  // Out = float2（仅 double .so 的 float 存储用）
    }
}

// nPolar 分块实验变体（与 computeCustomAmpsKernelT 同语义；CTPWA_POL_MODE 分派）
template<int CHUNK, int MAXPOL, typename Out>
CTPWA_KERNEL void
computeAmpsKernelT(Out* amplitudes,                      // 输出振幅
    const DeviceMomenta* d_momenta,        // 所有事件的四动量数据
    const SL* slCombinations,              // SL组合数据
    const thrust::complex<double>* slamp_tab, // SL振幅 [nSigma × nSL×nPol×nEv]
    int nSigma,                            // 置换拓扑数（含恒等）
    const DeviceMomenta* d_mom_tab,        // [nSigma] 重建动量数组
    const double* d_sign_tab,              // [nSigma]
    const DeviceResonance* resonances,     // 共振态数组
    int resonance_count,                   // 共振态数量
    const double* d_all_params,            // 所有共振态的自由参数（flat）
    const double* d_all_channels,          // Flatte channel masses（flat）
    const DecayNode* decayChain,           // 衰变链信息
    int decayChain_size, int nEvents, int nSLComb, int nPolar,
    const int* amp_offsets, const int* event_offsets,
    int num_offsets, int n_amplitudes, int site, int k_start)
{
    // (sl, event) 二维网格 → 一维工作项：启动配置已改为 1D，
    // CPU / CUDA 共用同一套索引（见 CTPWA_LAUNCH 的 grid_threads）。
    const int tid = CTPWA_TID();
    const int sl_idx = tid / nEvents;
    const int event_idx = tid - sl_idx * nEvents;

    if (sl_idx >= nSLComb || event_idx >= nEvents)
    {
        return;
    }

    // event_idx处于event_offsets哪个位置
    int offset_idx = 0;
    for (size_t i = 0; i < num_offsets - 1; ++i)
    {
        if (event_idx < event_offsets[i + 1])
        {
            offset_idx = i;
            break;
        }
    }
    // printf("Event %d, SL %d: Offset index = %d, event_offsets = %d,
    // amp_offsets = %d\n", event_idx, sl_idx, offset_idx,
    // event_offsets[offset_idx], amp_offsets[offset_idx]);

    // 全同粒子置换求和：A = Σ_σ sgn(σ) · resAmp(σ) · slamp(σ)
    // （resAmp 随 σ 变化：置换改变了中间态不变质量 → F 因子必须参与求和）
    size_t slamp_row = (size_t)nSLComb * nPolar * nEvents;
    const int MAX_POL = MAXPOL;
    if (CHUNK == 0 && nPolar > MAX_POL) {
        // auto 分派保证不触发；触发即档位选择错误（调试覆盖 CTPWA_POL_MODE）
        if (tid == 0)
            printf("[ctpwa] computeAmpsKernel: nPolar=%d > MAXPOL=%d —— 档位选择错误\n",
                   nPolar, MAX_POL);
        return;
    }
    // 分块区间 [k0, k1)：CHUNK=0 → 全部；CHUNK>0 → 本 launch 的子区间
    int k0 = k_start;
    int k1 = (CHUNK > 0) ? ((k_start + CHUNK < nPolar) ? k_start + CHUNK : nPolar)
                         : nPolar;
    ctResAmp A_tot[MAX_POL];
    for (int k = k0; k < k1; ++k) A_tot[k - k0] = ctResAmp(0.0, 0.0);

    for (int s = 0; s < nSigma; ++s)
    {
        const DeviceMomenta* dm = (s == 0 || !d_mom_tab) ? d_momenta : &d_mom_tab[s];
        double sg = (s == 0) ? 1.0 : d_sign_tab[s];
        const thrust::complex<double>* slamps = slamp_tab + (size_t)s * slamp_row;

        ctResAmp resAmp(1.0, 0.0);

    // 遍历衰变链中的每个节点
    for (int nodeIdx = 0; nodeIdx < decayChain_size; ++nodeIdx)
    {
        const DecayNode& node = decayChain[nodeIdx];
        const SL& sl = slCombinations[nodeIdx + sl_idx * decayChain_size];

        // 获取母粒子四动量（σ 拓扑用重建动量）
        LorentzVector pMother = dm->getMomentum(event_idx, node.mother_idx);
        LorentzVector pDaug1 = dm->getMomentum(event_idx, node.daug1_idx);
        LorentzVector pDaug2 = dm->getMomentum(event_idx, node.daug2_idx);

        double mm = pMother.M();
        double qq = std::sqrt((mm * mm - std::pow(pDaug1.M() + pDaug2.M(), 2)) *
                (mm * mm - std::pow(pDaug1.M() - pDaug2.M(), 2))) / 2 / mm;

        double mass_mother = decayChain[nodeIdx].mass[0];
        double mass_daug1 = decayChain[nodeIdx].mass[1];
        double mass_daug2 = decayChain[nodeIdx].mass[2];

        // 检查当前节点是否对应某个共振态
        bool is_resonance_node = false;
        DeviceResonance current_res;

        for (int i = 0; i < resonance_count; ++i)
        {
            if (decayChain[nodeIdx].mother_idx == resonances[i].particle_idx)
            {
                is_resonance_node = true;
                current_res = resonances[i];
                break;
            }
        }

        // 更新质量参数
        if (mass_mother == -1 && is_resonance_node)
        {
            // 无参数模型（Hist）用默认质量，避免读空的 d_all_params
            mass_mother = (current_res.param_count > 0)
                ? d_all_params[current_res.param_offset] : 1.0;
        }
        if (mass_daug1 == -1)
        {
            for (int i = 0; i < resonance_count; ++i)
            {
                if (decayChain[nodeIdx].daug1_idx == resonances[i].particle_idx)
                {
                    mass_daug1 = (resonances[i].param_count > 0)
                        ? d_all_params[resonances[i].param_offset] : 1.0;
                    break;
                }
            }
        }
        if (mass_daug2 == -1)
        {
            for (int i = 0; i < resonance_count; ++i)
            {
                if (decayChain[nodeIdx].daug2_idx == resonances[i].particle_idx)
                {
                    mass_daug2 = (resonances[i].param_count > 0)
                        ? d_all_params[resonances[i].param_offset] : 1.0;
                    break;
                }
            }
        }

        // q0 用 computeQ0AD（子粒子质量和 > 母质量时钳到 0, 不产生 sqrt(负) 的 NaN）,
        // 与 buildModelAST 的 MODEL_BREAKUP_Q0 路径同源；否则自由质量扫到阈值
        // 以下、或 ONE 占位质量写得偏小, 都会让 Bf 变 NaN。
        double q0 = computeQ0AD<double>(mass_mother, mass_daug1, mass_daug2);

        if (nodeIdx == 0)
        {
            // 第一个节点特殊处理（Bf 按节点门控: node.has_bf / node.bf_d）
            // resAmp *= BlattWeisskopf(sl.L, qq, q0);
            if (node.has_bf) {
                double bf = Bf<double>(sl.L, qq, q0, node.bf_d);
                resAmp *= bf;
            }

            continue;
        }

        // 如果是共振态节点，计算相应的振幅因子
        if (is_resonance_node)
        {
            const double* p = d_all_params + current_res.param_offset;
            if (current_res.type == ResModelType::Custom) {
                // Custom 值路径：完整参数表 + 极角变量（旧 computeNodeFactor
                // 分支只传 ≤3 个参数且极角为 0，forward-only 会错）。
                const double* aux = d_all_channels + current_res.aux_offset;
                const double* seg = aux + customSegOffset(aux, 0);
                const int n_instr = (int)seg[0];
                double p1_P = pDaug1.P(), p1_E = pDaug1.E;
                double p1_ct = (p1_P > 0) ? pDaug1.Pz / p1_P : 0.0;
                double p1_phi = atan2(pDaug1.Py, pDaug1.Px);
                double p2_P = pDaug2.P(), p2_E = pDaug2.E;
                double p2_ct = (p2_P > 0) ? pDaug2.Pz / p2_P : 0.0;
                double p2_phi = atan2(pDaug2.Py, pDaug2.Px);
                double out[2] = {0.0, 0.0};
                evalCustomSeg(seg + 1, n_instr, mm, qq, q0, sl.L, node.bf_d,
                    mass_daug1, mass_daug2,
                    p1_P, p1_E, p1_ct, p1_phi,
                    p2_P, p2_E, p2_ct, p2_phi,
                    p, out);
                resAmp *= ctResAmp(out[0], out[1]);
            } else {
                const double* ch = (current_res.type == ResModelType::Flatte ||
                                    current_res.type == ResModelType::GS)
                    ? d_all_channels + current_res.channel_offset : nullptr;
                // 宽度约定 Lmin: BWR Γ(L) 与波无关，恒用节点 SL 列表的最小 L；
                // 顶点 Bf 仍用逐波 sl.L
                int width_L = node.l_min;
                auto nf = computeNodeFactor<double>(sl.L, width_L, mm, qq, q0,
                    p, current_res.param_count, current_res.type,
                    ch, current_res.n_channels,
                    d_all_channels, current_res.aux_offset, node.bf_d, node.has_bf);
                resAmp *= nf;
            }
        }
    }

    // 计算极化相关的振幅（σ 内累加；amp_idx 在循环外统一计算）
    for (int k = k0; k < k1; ++k)
    {
        int idx = sl_idx * nPolar * nEvents + event_idx * nPolar + k;

        ctResAmp temp = resAmp * slamps[idx];
        A_tot[k - k0] += sg * temp;
    }
    }  // σ 循环结束

    // 输出对称化振幅（分块模式: 只写本 launch 负责的 [k0, k1)）
    for (int k = k0; k < k1; ++k)
    {
        int idx = sl_idx * nPolar * nEvents + event_idx * nPolar + k;
        int amp_idx = 0;
        if (offset_idx < num_offsets)
        {
            amp_idx = amp_offsets[offset_idx] + (event_idx - event_offsets[offset_idx]) * n_amplitudes * nPolar + k * n_amplitudes + sl_idx + site;
        }
        else
        {
            return;
        }
        amplitudes[amp_idx] = cplxOut<Out>(A_tot[k - k0].real(), A_tot[k - k0].imag());
    }
}

// nPolar 分派 kernel 变体（见 polMode）:
//   CHUNK == 0: 一次 launch 算全部 nPolar（A 变体；MAXPOL = 栈数组大小，
//                nPolar > MAXPOL 时 guard 报错返回 —— auto 分派保证不触发）
//   CHUNK  > 0: 每次 launch 只算 [k_start, k_start+CHUNK) 的 polar（B 变体）。
//               输出按全局 k 覆盖写，无跨 launch 依赖；F 因子每 launch 重算，
//               开销即实验量化的分块代价（B8/B16 均慢于 A）。
// ABL: 性能消融用编译期开关（非 0 时数值结果不保证，只用于计时）
//   0=基线  1=dln 数组 64→8（保留动态下标）  2=不写 dF（dln 随之死代码）
//   3=跳过模型/导数（动量+q0 保留）          4=1+2
template<int CHUNK, int MAXPOL, typename Out = ctComplex, typename OutF = Out, int ABL = 0>
CTPWA_KERNEL void computeCustomAmpsKernelT(
    Out* amplitudes,
    const ADBlockDesc* desc, int nblocks, int nSL_total, int n_evt_max,
    const int* amp_offsets, const int* event_offsets, int num_offsets,
    int n_amplitudes, int k_start)
{
    const int tid = CTPWA_TID();
    const int slg = tid / n_evt_max;
    const int event_idx = tid - slg * n_evt_max;

    int bi = 0;
    while (bi + 1 < nblocks && desc[bi + 1].sl_start <= slg) ++bi;
    const ADBlockDesc& B = desc[bi];
    int sl_idx = slg - B.sl_start;
    if (sl_idx >= B.nSL || event_idx >= B.nEvents) return;

    int offset_idx = 0;
    for (size_t i = 0; i < (size_t)num_offsets - 1; ++i)
        if (event_idx < event_offsets[i + 1]) { offset_idx = i; break; }

    int R = B.resonance_count;
    if (R > 8) R = 8;
    const double* all_params = B.d_all_params;
    const double* aux = B.d_all_channels;

    // Nfree-based d_dF 布局（R==1 与 R>1 统一，与分配/消费端一致）：
    // Nfree = 本 block 自由参数条目数 = B.nFree —— 消费端
    // (resonanceGradientKernelRuntime) 的 Nlocal 就是 block.nFree，两者必须相同。
    // 对 conjugate (trans) 块，res_dF_count 为 0 但 nFree = owner 的条目数
    // （reComputeAmps 复制）；var_equal ghost 也计入 res_dF_count/nFree。
    int Nfree = B.nFree;
    if (Nfree < 1) Nfree = 1;
    if (Nfree > 64) Nfree = 64;

    size_t slamp_row = (size_t)B.nSL * B.nPolar * B.nEvents;
    const int MAX_POL = MAXPOL;
    if (CHUNK == 0 && B.nPolar > MAX_POL) {
        // auto 分派保证不触发；触发即档位选择错误（调试覆盖 CTPWA_POL_MODE）
        if (tid == 0)
            printf("[ctpwa] computeCustomAmpsKernel: nPolar=%d > MAXPOL=%d —— 档位选择错误\n",
                   B.nPolar, MAX_POL);
        return;
    }
    // 分块区间 [k0, k1)：CHUNK=0 → 全部；CHUNK>0 → 本 launch 的子区间
    int k0 = k_start;
    int k1 = (CHUNK > 0) ? ((k_start + CHUNK < B.nPolar) ? k_start + CHUNK : B.nPolar)
                         : B.nPolar;
    double R_re[MAX_POL], R_im[MAX_POL];
    for (int k = k0; k < k1; ++k) { R_re[k - k0] = 0.0; R_im[k - k0] = 0.0; }

    for (int s = 0; s < B.nSigma; ++s) {
        const DeviceMomenta* dm = (s == 0 || !B.d_mom_tab) ? B.d_momenta : &B.d_mom_tab[s];
        double sg = (s == 0) ? 1.0 : B.d_sign_tab[s];
        const thrust::complex<double>* slam = B.d_slamp_tab + (size_t)s * slamp_row;

        // ================================================================
        // R == 1: 与 P4a 单共振态逻辑逐字一致（保持兼容）
        // ================================================================
        if (R == 1) {
            const DeviceResonance& target_res = B.d_res[0];
            const double* target_rp = all_params + target_res.param_offset;
            int P = target_res.param_count;
            if (P < 1) P = 1;
            if (P > kCustomMaxParams) P = kCustomMaxParams;

            double Or = 1.0, Oi = 0.0;
            double dlnO_dm0 = 0.0;
            double Fr = 1.0, Fi = 0.0;
            double dFr[kCustomMaxParams], dFi[kCustomMaxParams], d2Fr[1], d2Fi[1];
            bool custom_eval = false;

            for (int nodeIdx = 0; nodeIdx < B.decayChain_size; ++nodeIdx) {
                // 固定节点预算：静态节点因子已折进 d_static，热循环只跑自由节点
                if (B.d_static && !((B.node_free_mask >> nodeIdx) & 1u)) continue;
                const DecayNode& node = B.d_decayNodes[nodeIdx];
                const SL& sl = B.d_slComb[nodeIdx + sl_idx * B.decayChain_size];
                int L = sl.L;

                bool is_target = (node.mother_idx == target_res.particle_idx && node.mass[0] <= 0);
                // 运动学标量：有表读表（θ 无关，每 (node,evt) 一次），否则现算
                const bool need_mom1 = is_target && !target_res.bwr_flag;
                double mm, qq, md1, md2;
                LorentzVector pD1, pD2;
                const double* kp1 = B.d_kin
                    ? (B.d_kin + (((size_t)s * B.nEvents + event_idx) * B.kin_nNodes + nodeIdx) * 4)
                    : nullptr;
                if (kp1) {
                    mm = kp1[0]; qq = kp1[1]; md1 = kp1[2]; md2 = kp1[3];
                    if (need_mom1) {
                        pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                        pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    }
                } else {
                    LorentzVector pM = dm->getMomentum(event_idx, node.mother_idx);
                    pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                    pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    mm = pM.M();
                    qq = breakup_momentum(mm, pD1.M(), pD2.M());
                    md1 = pD1.M(); md2 = pD2.M();
                }

                double m0_q0 = is_target
                    ? ((target_res.param_count > 0) ? target_rp[0] : 1.0)
                    : ((node.mass[0] > 0) ? node.mass[0] : 1.0);
                double md1_q0 = (node.mass[1] > 0) ? node.mass[1]
                    : ((node.daug1_idx == target_res.particle_idx && target_res.param_count > 0)
                           ? target_rp[0] : md1);
                double md2_q0 = (node.mass[2] > 0) ? node.mass[2]
                    : ((node.daug2_idx == target_res.particle_idx && target_res.param_count > 0)
                           ? target_rp[0] : md2);
                double q0 = breakup_momentum(m0_q0, md1_q0, md2_q0);

                if constexpr (ABL == 3) { continue; }   // 消融：跳过模型/导数（动量+q0 保留）
                if (is_target) {
                    if (!custom_eval) {
                        // SL 复用：读传播子表（每事例每共振态只算一次），
                        // 本 SL 只补顶点 Bv/lB —— 与下面的闭式逐项同源。
                        if (target_res.bwr_flag && target_res.param_count == 2
                            && B.d_prop6 && B.nPropRes > 0) {
                            const double* p8 = B.d_prop6
                                + ((((size_t)0 * B.nSigma + s) * B.nEvents
                                    + event_idx) * 8);
                            double q0v, q0pv, q0ppv;
                            bwrQ0Derivs(m0_q0, md1_q0, md2_q0, q0v, q0pv, q0ppv);
                            double Bv, lB, lBp;
                            if constexpr (ABL == 7) {
                                const double* vp = B.d_vtx + (((size_t)nodeIdx * B.nSL + sl_idx) * B.nEvents + event_idx) * 2;
                                Bv = vp[0]; lB = vp[1]; lBp = 0.0;
                            } else {
                                bwrVertexBv(L, qq, q0v, q0pv, q0ppv, target_res.bwr_d,
                                            target_res.bwr_has_bf != 0, Bv, lB, lBp);
                            }
                            Fr = p8[0] * Bv;
                            Fi = p8[1] * Bv;
                            dFr[0] = (p8[2] + p8[0] * lB) * Bv;
                            dFi[0] = (p8[3] + p8[1] * lB) * Bv;
                            dFr[1] = p8[4] * Bv;
                            dFi[1] = p8[5] * Bv;
                        } else if (target_res.type == ResModelType::Interp) {
                            for (int j = 0; j < 256; ++j) d2Fr[j] = d2Fi[j] = 0.0;
                            interpEval(aux + target_res.aux_offset, mm,
                                       Fr, Fi, dFr, dFi, P);
                        } else if (target_res.bwr_flag && target_res.param_count == 2) {
                            // BWR 解析快路径：原生函数代替字节码解释器（math 与
                            // buildModelAST 逐项一致，见 bwrSpecEval 注释/回归）
                            bwrSpecEval(target_rp[0], target_rp[1], mm, qq,
                                        md1_q0, md2_q0, target_res.bwr_d,
                                        target_res.bwr_lmin, L,
                                        target_res.bwr_has_bf != 0,
                                        Fr, Fi, dFr, dFi, d2Fr, d2Fi,
                                        /*want_2nd=*/false);
                        } else if (target_res.ad_flag && target_res.type == ResModelType::Flatte
                                   && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                                   && target_res.param_count >= 2 && target_res.param_count <= 5
                                   && L >= 0 && L <= 3) {
                            const double* adch = B.d_all_channels + target_res.channel_offset;
                            ctpwa::ad::flatteFdf(target_rp, target_res.n_channels, adch,
                                                 mm, qq, md1_q0, md2_q0, L, node.bf_d,
                                                 node.has_bf != 0, Fr, Fi, dFr, dFi);
                        } else if (target_res.ad_flag && target_res.type == ResModelType::GS
                                   && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                                   && target_res.param_count == 2 && target_res.n_channels >= 1
                                   && L >= 0 && L <= 3) {
                            const double* adch = B.d_all_channels + target_res.channel_offset;
                            ctpwa::ad::gsFdf(target_rp, adch[0], mm, qq, md1_q0, md2_q0,
                                             L, node.bf_d, node.has_bf != 0, Fr, Fi, dFr, dFi);
                        } else {
                            // JIT 物化读取（pass-1 已算 F/dF；nvals = 2+2P，同流顺序保证）
                            int joff = B.d_jit_slice ? B.d_jit_slice[nodeIdx] : -1;
                            if (B.d_jit_out && joff >= 0) {
                                const double* jb = B.d_jit_out + joff
                                    + ((size_t)s * B.nEvents + event_idx) * B.nSL * (2 + 2 * P)
                                    + (size_t)sl_idx * (2 + 2 * P);
                                Fr = jb[0]; Fi = jb[1];
                                for (int j = 0; j < P; ++j) {
                                    dFr[j] = jb[2 + 2 * j];
                                    dFi[j] = jb[2 + 2 * j + 1];
                                }
                            } else {
                                // 极角量只有 Custom/Interp 的 DSL 引用；内置模型的
                                // AST 不含这些变量，无条件算 atan2 会拖成延迟受限
                                const bool need_polar =
                                    (target_res.type == ResModelType::Custom
                                     || target_res.type == ResModelType::Interp);
                                double p1_P = 0.0, p1_E = 0.0, p1_ct = 0.0, p1_phi = 0.0;
                                double p2_P = 0.0, p2_E = 0.0, p2_ct = 0.0, p2_phi = 0.0;
                                if (need_polar) {
                                    p1_P = pD1.P(); p1_E = pD1.E;
                                    p1_ct = (p1_P > 0) ? pD1.Pz / p1_P : 0.0;
                                    p1_phi = atan2(pD1.Py, pD1.Px);
                                    p2_P = pD2.P(); p2_E = pD2.E;
                                    p2_ct = (p2_P > 0) ? pD2.Pz / p2_P : 0.0;
                                    p2_phi = atan2(pD2.Py, pD2.Px);
                                }
                                evalCustomAll<false>(aux, target_res.aux_offset, mm, qq, q0, L, node.bf_d,
                                    md1_q0, md2_q0,
                                    p1_P, p1_E, p1_ct, p1_phi,
                                    p2_P, p2_E, p2_ct, p2_phi,
                                    target_rp, P, Fr, Fi, dFr, dFi, d2Fr, d2Fi,
                                    /*compute_2nd=*/false);
                            }
                        }
                        custom_eval = true;
                    }
                } else if (node.has_bf) {
                    double bf = Bf<double>(L, qq, q0, node.bf_d);
                    Or *= bf; Oi *= bf;
                    double dq0_dm = 0.0;
                    if (md1_q0 == target_rp[0]) dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                    if (md2_q0 == target_rp[0]) dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                    dlnO_dm0 += dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                }
            }

            // 固定节点预算：静态链因子（复数）——dF 与振幅同乘
            double sfr = 1.0, sfi = 0.0;
            if (B.d_static) {
                const double* sp = B.d_static
                    + (((size_t)s * B.nEvents + event_idx) * B.nSL + sl_idx) * 2;
                sfr = sp[0]; sfi = sp[1];
            }
            double Ftr = Or * Fr - Oi * Fi, Fti = Or * Fi + Oi * Fr;
            {
                const double tr = Ftr * sfr - Fti * sfi;
                const double ti = Ftr * sfi + Fti * sfr;
                Ftr = tr; Fti = ti;
            }
            double dO_dm0 = Or * dlnO_dm0;

            if (B.d_dF_tab) {
                int base = (event_idx * B.nSL + sl_idx) * Nfree
                         + (int)((size_t)s * ((size_t)B.nEvents * B.nSL * Nfree));
                for (int j = 0; j < ((ABL == 2 || ABL == 4) ? 0 : Nfree); ++j) {
                    int p = B.d_param_map[j];
                    if (p < 0 || p >= P) continue;
                    double dtr = Or * dFr[p] - Oi * dFi[p];
                    double dti = Or * dFi[p] + Oi * dFr[p];
                    if (p == 0) { dtr += dO_dm0 * Fr; dti += dO_dm0 * Fi; }
                    if (B.d_static) {
                        const double tr2 = dtr * sfr - dti * sfi;
                        dti = dtr * sfi + dti * sfr;
                        dtr = tr2;
                    }
                    // dF 存储类型 = Out（A 同款; Float 档 float2, 其余 ctComplex）
                    reinterpret_cast<OutF*>(B.d_dF_tab)[base + j] = cplxOut<OutF>(dtr, dti);
                }
            }

            for (int k = k0; k < k1; ++k) {
                size_t idx = (size_t)sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
                auto sl_amp = slam[idx];
                R_re[k - k0] += sg * (Ftr * sl_amp.real() - Fti * sl_amp.imag());
                R_im[k - k0] += sg * (Ftr * sl_amp.imag() + Fti * sl_amp.real());
            }
        } else {
        // ================================================================
        // R > 1: 多共振态通用路径 — log-derivative 累积
        // F_total = Π_n F_n,  ∂F_total/∂θ_j = F_total × Σ ∂ln(contrib)/∂θ_j
        // ================================================================
            double Ftr = 1.0, Fti = 0.0;
            constexpr int DLN = (ABL == 1 || ABL == 4) ? 8 : 64;
            double dln_re[DLN], dln_im[DLN];
            for (int i = 0; i < DLN; ++i) { dln_re[i] = 0.0; dln_im[i] = 0.0; }

            for (int nodeIdx = 0; nodeIdx < B.decayChain_size; ++nodeIdx) {
                // 固定节点预算：静态节点因子已折进 d_static，热循环只跑自由节点
                if (B.d_static && !((B.node_free_mask >> nodeIdx) & 1u)) continue;
                const DecayNode& node = B.d_decayNodes[nodeIdx];
                const SL& sl = B.d_slComb[nodeIdx + sl_idx * B.decayChain_size];
                int L = sl.L;

                int match_r = -1;
                for (int r = 0; r < R; ++r) {
                    if (node.mother_idx == B.d_res[r].particle_idx && node.mass[0] <= 0) {
                        match_r = r; break;
                    }
                }
                // 运动学标量：有表读表（θ 无关，每 (node,evt) 一次），否则现算
                const bool need_momR = (match_r >= 0) && !B.d_res[match_r].bwr_flag;
                double mm, qq, md1, md2;
                LorentzVector pD1, pD2;
                const double* kpR = B.d_kin
                    ? (B.d_kin + (((size_t)s * B.nEvents + event_idx) * B.kin_nNodes + nodeIdx) * 4)
                    : nullptr;
                if (kpR) {
                    mm = kpR[0]; qq = kpR[1]; md1 = kpR[2]; md2 = kpR[3];
                    if (need_momR) {
                        pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                        pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    }
                } else {
                    LorentzVector pM = dm->getMomentum(event_idx, node.mother_idx);
                    pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                    pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    mm = pM.M();
                    qq = breakup_momentum(mm, pD1.M(), pD2.M());
                    md1 = pD1.M(); md2 = pD2.M();
                }

                double m0_q0;
                if (match_r >= 0)
                    m0_q0 = (B.d_res[match_r].param_count > 0)
                        ? all_params[B.d_res[match_r].param_offset + 0] : 1.0;
                else if (node.mass[0] > 0)
                    m0_q0 = node.mass[0];
                else
                    m0_q0 = 1.0;

                double md1_q0 = node.mass[1];
                double md2_q0 = node.mass[2];
                if (md1_q0 <= 0)
                    for (int r = 0; r < R; ++r)
                        if (node.daug1_idx == B.d_res[r].particle_idx && B.d_res[r].param_count > 0)
                            { md1_q0 = all_params[B.d_res[r].param_offset + 0]; break; }
                if (md1_q0 <= 0) md1_q0 = md1;
                if (md2_q0 <= 0)
                    for (int r = 0; r < R; ++r)
                        if (node.daug2_idx == B.d_res[r].particle_idx && B.d_res[r].param_count > 0)
                            { md2_q0 = all_params[B.d_res[r].param_offset + 0]; break; }
                if (md2_q0 <= 0) md2_q0 = md2;
                double q0 = breakup_momentum(m0_q0, md1_q0, md2_q0);

                if constexpr (ABL == 3) { continue; }   // 消融：跳过模型/导数（动量+q0 保留）
                if (match_r >= 0) {
                    const DeviceResonance& res = B.d_res[match_r];
                    const double* rp = all_params + res.param_offset;
                    int P_r = res.param_count;
                    if (P_r < 1) P_r = 1;
                    if (P_r > kCustomMaxParams) P_r = kCustomMaxParams;

                    double Fr, Fi, dFr[kCustomMaxParams], dFi[kCustomMaxParams], d2Fr_tmp[1], d2Fi_tmp[1];
                    // SL 复用表：传播子（与 L 无关）每事例每共振态算一次，
                    // 本 SL 只算顶点 Bv/lB 后组装。
                    bool used_prop6 = false;
                    double prop_q0v = 0.0, prop_q0r = 0.0, prop_q0i = 0.0;
                    if (res.bwr_flag && res.param_count == 2
                        && B.d_prop6 && B.nPropRes > 0) {
                        const double* p8 = B.d_prop6
                            + ((((size_t)match_r * B.nSigma + s) * B.nEvents
                                + event_idx) * 8);
                        double q0pv, q0ppv;
                        bwrQ0Derivs(m0_q0, md1_q0, md2_q0, prop_q0v, q0pv, q0ppv);
                        double Bv, lB, lBp;
                        if constexpr (ABL == 7) {
                            const double* vp = B.d_vtx + (((size_t)nodeIdx * B.nSL + sl_idx) * B.nEvents + event_idx) * 2;
                            Bv = vp[0]; lB = vp[1]; lBp = 0.0;
                        } else {
                            bwrVertexBv(L, qq, prop_q0v, q0pv, q0ppv, res.bwr_d,
                                        res.bwr_has_bf != 0, Bv, lB, lBp);
                        }
                        Fr = p8[0] * Bv;
                        Fi = p8[1] * Bv;
                        dFr[0] = (p8[2] + p8[0] * lB) * Bv;
                        dFi[0] = (p8[3] + p8[1] * lB) * Bv;
                        dFr[1] = p8[4] * Bv;
                        dFi[1] = p8[5] * Bv;
                        prop_q0r = p8[6];
                        prop_q0i = p8[7];
                        used_prop6 = true;
                    } else if (res.type == ResModelType::Interp) {
                        // (原 256 元素清零会越界写 d2Fr_tmp[1]/d2Fi_tmp[1]——Interp 值路径
                        //  不产出二阶导，d2Fr_tmp/d2Fi_tmp 只传给 want_2nd=false 的调用，无需清零)
                        interpEval(aux + res.aux_offset, mm, Fr, Fi, dFr, dFi, P_r);
                    } else if (res.bwr_flag && res.param_count == 2) {
                        // BWR 解析快路径（同 R==1 分支）
                        bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0,
                                    res.bwr_d, res.bwr_lmin, L,
                                    res.bwr_has_bf != 0,
                                    Fr, Fi, dFr, dFi, d2Fr_tmp, d2Fi_tmp,
                                    /*want_2nd=*/false);
                    } else if (res.ad_flag && res.type == ResModelType::Flatte
                               && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                               && res.param_count >= 2 && res.param_count <= 5
                               && L >= 0 && L <= 3) {
                        const double* adch = B.d_all_channels + res.channel_offset;
                        ctpwa::ad::flatteFdf(rp, res.n_channels, adch,
                                             mm, qq, md1_q0, md2_q0, L, node.bf_d,
                                             node.has_bf != 0, Fr, Fi, dFr, dFi);
                    } else if (res.ad_flag && res.type == ResModelType::GS
                               && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                               && res.param_count == 2 && res.n_channels >= 1
                               && L >= 0 && L <= 3) {
                        const double* adch = B.d_all_channels + res.channel_offset;
                        ctpwa::ad::gsFdf(rp, adch[0], mm, qq, md1_q0, md2_q0,
                                         L, node.bf_d, node.has_bf != 0, Fr, Fi, dFr, dFi);
                    } else {
                        // JIT 物化读取（pass-1 已算 F/dF；nvals = 2+2P_r）
                        int joff = B.d_jit_slice ? B.d_jit_slice[nodeIdx] : -1;
                        if (B.d_jit_out && joff >= 0) {
                            const double* jb = B.d_jit_out + joff
                                + ((size_t)s * B.nEvents + event_idx) * B.nSL * (2 + 2 * P_r)
                                + (size_t)sl_idx * (2 + 2 * P_r);
                            Fr = jb[0]; Fi = jb[1];
                            for (int j = 0; j < P_r; ++j) {
                                dFr[j] = jb[2 + 2 * j];
                                dFi[j] = jb[2 + 2 * j + 1];
                            }
                        } else {
                            // 极角量只有 Custom/Interp 的 DSL 引用；内置模型的 AST
                            // 不含这些变量，无条件算 atan2 会拖成延迟受限
                            const bool need_polar =
                                (res.type == ResModelType::Custom
                                 || res.type == ResModelType::Interp);
                            double p1_P = 0.0, p1_E = 0.0, p1_ct = 0.0, p1_phi = 0.0;
                            double p2_P = 0.0, p2_E = 0.0, p2_ct = 0.0, p2_phi = 0.0;
                            if (need_polar) {
                                p1_P = pD1.P(); p1_E = pD1.E;
                                p1_ct = (p1_P > 0) ? pD1.Pz / p1_P : 0.0;
                                p1_phi = atan2(pD1.Py, pD1.Px);
                                p2_P = pD2.P(); p2_E = pD2.E;
                                p2_ct = (p2_P > 0) ? pD2.Pz / p2_P : 0.0;
                                p2_phi = atan2(pD2.Py, pD2.Px);
                            }
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1_q0, md2_q0,
                                p1_P, p1_E, p1_ct, p1_phi,
                                p2_P, p2_E, p2_ct, p2_phi,
                                rp, P_r, Fr, Fi, dFr, dFi, d2Fr_tmp, d2Fi_tmp,
                                /*compute_2nd=*/false);
                        }
                    }
                    if constexpr (ABL != 5) {   // 消融：跳过导数装配（模型求值保留）
                    double den = Fr * Fr + Fi * Fi;
                    int off = B.res_dF_offset[match_r];
                    int cnt = B.res_dF_count[match_r];
                    for (int j_loc = 0; j_loc < cnt; ++j_loc) {
                        int j_glob = off + j_loc;
                        int p = B.d_param_map[j_glob];
                        if (p < 0 || p >= P_r) continue;
                        dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += (dFr[p] * Fr + dFi[p] * Fi) / den;
                        dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += (dFi[p] * Fr - dFr[p] * Fi) / den;
                    }

                    if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0)
                        printf("[FD] node=%d match=%d R=%d mask=0x%x hasbf=%d type=%d pcnt=%d nFree=%d\n",
                               nodeIdx, match_r, R, B.node_free_daughter_mask,
                               (int)node.has_bf, (int)res.type, res.param_count, B.nFree);
                    if constexpr (ABL != 6) {   // 消融：跳过跨共振项（atan2/扰动），保留 dln 累加
                    // 门控：子粒子不是本块内自由共振态时，这些修正项恒为 0。
                    if ((B.node_free_daughter_mask >> nodeIdx) & 1u) {
                    // 跨共振 q0 项（**模型线形内部**）:
                    // BWR/GS/Flatte 的线形里 γ = g0·(q/q0)^(2L+1)·(m0/m)·Bf²，
                    // q0 = breakup(m0, md1, md2) 依赖"子粒子是另一个自由共振态"的
                    // 质量参数；但 aux 里 md1/md2 是 CVAR_MD1/2（VAR，对参数导数为 0），
                    // 于是 ∂F_this/∂m_child 整项缺失（该子共振态的质量梯度与 θθ
                    // Hessian 因此错）。这里对子质量做两次数值扰动求导（解释器与 JIT
                    // 数值一致），补进该子共振态的 mass 槽位。
                    // 只在"本节点确有自由共振态子粒子"时触发，代价是多两次模型求值。
                    if (res.type != ResModelType::BW && res.type != ResModelType::ONE) {
                        for (int r2 = 0; r2 < R; ++r2) {
                            if (r2 == match_r || B.d_res[r2].param_count <= 0) continue;
                            const bool d1_free = (node.mass[1] <= 0
                                && node.daug1_idx == B.d_res[r2].particle_idx);
                            const bool d2_free = (node.mass[2] <= 0
                                && node.daug2_idx == B.d_res[r2].particle_idx);
                            if (!d1_free && !d2_free) continue;
                            const int off2 = B.res_dF_offset[r2];
                            const int cnt2 = B.res_dF_count[r2];
                            bool slot_free = false;
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc)
                                if (B.d_param_map[off2 + j_loc] == 0) { slot_free = true; break; }
                            if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0)
                                printf("[FD]   r2=%d d1f=%d d2f=%d off2=%d cnt2=%d slotfree=%d\n",
                                       r2, (int)d1_free, (int)d2_free, off2, cnt2, (int)slot_free);
                            if (!slot_free) continue;

                            const double m_child = d1_free ? md1_q0 : md2_q0;
                            // BWR 闭式：∂lnF/∂q0 已含"传播子经 γ"和"顶点 Bf"两条链，
                            // 一次求值即可，不必 ±h 扰动两次（数值与扰动一致到 h²）
                            if (res.bwr_flag && res.param_count == 2) {
                                double dlq0_r = 0.0, dlq0_i = 0.0;
                                if (used_prop6) {
                                    // 表里只有传播子部分；顶点项依赖本 SL 的 Lvtx=L
                                    dlq0_r = prop_q0r;
                                    dlq0_i = prop_q0i;
                                    if (res.bwr_has_bf != 0)
                                        dlq0_r += dlnBf_dq0(L, prop_q0v, res.bwr_d);
                                } else {
                                    double Fv_r, Fv_i, dFr_v[kCustomMaxParams], dFi_v[kCustomMaxParams], d2r_v[1], d2i_v[1];
                                    double dlq_r = 0.0, dlq_i = 0.0;
                                    bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0,
                                                res.bwr_d, res.bwr_lmin, L,
                                                res.bwr_has_bf != 0,
                                                Fv_r, Fv_i, dFr_v, dFi_v, d2r_v, d2i_v,
                                                /*want_2nd=*/false,
                                                &dlq_r, &dlq_i, &dlq0_r, &dlq0_i);
                                    (void)dlq_r; (void)dlq_i;
                                }
                                const double dq0_dm = breakup_dq_dm(d1_free ? 1 : 2,
                                                                    m0_q0, md1_q0, md2_q0);
                                for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                    const int j_glob = off2 + j_loc;
                                    if (B.d_param_map[j_glob] == 0) {
                                        dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlq0_r * dq0_dm;
                                        dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlq0_i * dq0_dm;
                                    }
                                }
                                continue;      // 跳过数值扰动
                            }
                            const double hh = 1e-6 * (m_child > 0.05 ? m_child : 0.05);
                            const double md1p = md1_q0 + (d1_free ? hh : 0.0);
                            const double md2p = md2_q0 + (d2_free ? hh : 0.0);
                            const double md1m = md1_q0 - (d1_free ? hh : 0.0);
                            const double md2m = md2_q0 - (d2_free ? hh : 0.0);
                            double Fp_r, Fp_i, Fm_r, Fm_i;
                            double dFr2[kCustomMaxParams], dFi2[kCustomMaxParams], d2Fr2[1], d2Fi2[1];
                            // 极角量只有数值扰动路径（Custom/Interp）用；BWR 闭式
                            // 分支已 continue，不必为它付 atan2/sqrt。
                            const double e1_P = pD1.P(), e1_E = pD1.E;
                            const double e1_ct = (e1_P > 0) ? pD1.Pz / e1_P : 0.0;
                            const double e1_phi = atan2(pD1.Py, pD1.Px);
                            const double e2_P = pD2.P(), e2_E = pD2.E;
                            const double e2_ct = (e2_P > 0) ? pD2.Pz / e2_P : 0.0;
                            const double e2_phi = atan2(pD2.Py, pD2.Px);
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1p, md2p, e1_P, e1_E, e1_ct, e1_phi,
                                e2_P, e2_E, e2_ct, e2_phi,
                                rp, P_r, Fp_r, Fp_i, dFr2, dFi2, d2Fr2, d2Fi2, false);
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1m, md2m, e1_P, e1_E, e1_ct, e1_phi,
                                e2_P, e2_E, e2_ct, e2_phi,
                                rp, P_r, Fm_r, Fm_i, dFr2, dFi2, d2Fr2, d2Fi2, false);
                            const double dF_dm_re = (Fp_r - Fm_r) / (2.0 * hh);
                            const double dF_dm_im = (Fp_i - Fm_i) / (2.0 * hh);
                            const double lq_re = (dF_dm_re * Fr + dF_dm_im * Fi) / den;
                            const double lq_im = (dF_dm_im * Fr - dF_dm_re * Fi) / den;
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                const int j_glob = off2 + j_loc;
                                if (B.d_param_map[j_glob] == 0) {
                                    dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += lq_re;
                                    dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += lq_im;
                                }
                            }
                        }
                    }

                    if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0 && node.has_bf
                        && res.type != ResModelType::BW)
                        printf("[FD]   enter Bf block node=%d R=%d\n", nodeIdx, R);
                    // 跨共振 Bf 项: 匹配节点 aux 内含的 Bf 因子其 q0 链含共振态子粒子
                    // 质量（CVAR_MD1/2 为 VAR，aux 无该导数）→ 补 ∂lnBf/∂q0·∂q0/∂m
                    // （仅 mass 参数受影响；BW 的 aux 不含 Bf，与 K0 固定路径一致）
                    if (node.has_bf && res.type != ResModelType::BW) {
                        const bool model_q0_term = (res.type != ResModelType::ONE);
                        for (int r = 0; r < R; ++r) {
                            if (B.d_res[r].param_count <= 0) continue;
                            // 该子粒子若是本块内的自由共振态，上面"跨共振 q0 项"已经用
                            // 数值扰动把 ∂F/∂m **整项**（含 aux 里的 Bf 与 γ 的 q0 链）
                            // 补齐了；这里再加 Bf 那一半就重复计数。
                            if (model_q0_term) {
                                bool covered = false;
                                for (int side = 0; side < 2 && !covered; ++side) {
                                    const double dmass = (side == 0) ? node.mass[1] : node.mass[2];
                                    const int didx = (side == 0) ? node.daug1_idx : node.daug2_idx;
                                    if (dmass > 0.0 || didx != B.d_res[r].particle_idx) continue;
                                    const int o2 = B.res_dF_offset[r], c2 = B.res_dF_count[r];
                                    for (int j2 = 0; j2 < c2; ++j2)
                                        if (B.d_param_map[o2 + j2] == 0) { covered = true; break; }
                                }
                                if (covered) continue;
                            }
                            double dq0_dm = 0.0;
                            if (node.mass[1] <= 0 && node.daug1_idx == B.d_res[r].particle_idx)
                                dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                            if (node.mass[2] <= 0 && node.daug2_idx == B.d_res[r].particle_idx)
                                dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                            double dlnO = dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                            int off2 = B.res_dF_offset[r];
                            int cnt2 = B.res_dF_count[r];
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                int j_glob = off2 + j_loc;
                                if (B.d_param_map[j_glob] == 0) dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlnO;
                            }
                        }
                    }

                    }   // node_free_daughter_mask
                    }   // ABL != 6
                    }   // ABL != 5
                    double nr = Ftr * Fr - Fti * Fi;
                    double ni = Ftr * Fi + Fti * Fr;
                    Ftr = nr; Fti = ni;
                } else if (node.has_bf) {
                    double bf = Bf<double>(L, qq, q0, node.bf_d);
                    Ftr *= bf; Fti *= bf;

                    for (int r = 0; r < R; ++r) {
                        if (B.d_res[r].param_count <= 0) continue;
                        double dq0_dm = 0.0;
                        if (node.mass[1] <= 0 && node.daug1_idx == B.d_res[r].particle_idx)
                            dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                        if (node.mass[2] <= 0 && node.daug2_idx == B.d_res[r].particle_idx)
                            dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                        double dlnO = dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                        int off = B.res_dF_offset[r];
                        int cnt = B.res_dF_count[r];
                        for (int j_loc = 0; j_loc < cnt; ++j_loc) {
                            int j_glob = off + j_loc;
                            if (B.d_param_map[j_glob] == 0) dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlnO;
                        }
                    }
                }
            }

            // 固定节点预算：静态链因子乘进 F_total（dln 不含静态节点，
            // 故 dF = F_total × dln 仍成立）
            if (B.d_static) {
                const double* sp = B.d_static
                    + (((size_t)s * B.nEvents + event_idx) * B.nSL + sl_idx) * 2;
                const double tr = Ftr * sp[0] - Fti * sp[1];
                const double ti = Ftr * sp[1] + Fti * sp[0];
                Ftr = tr; Fti = ti;
            }

            if (B.d_dF_tab) {
                int base = (event_idx * B.nSL + sl_idx) * Nfree
                         + (int)((size_t)s * ((size_t)B.nEvents * B.nSL * Nfree));
                for (int j = 0; j < ((ABL == 2 || ABL == 4) ? 0 : Nfree); ++j) {
                    const int jj = (ABL == 1 || ABL == 4) ? (j & 7) : j;
                    double dtr = Ftr * dln_re[jj] - Fti * dln_im[jj];
                    double dti = Ftr * dln_im[jj] + Fti * dln_re[jj];
                    // dF 存储类型 = Out（同 A; Float 档 float2）
                    reinterpret_cast<OutF*>(B.d_dF_tab)[base + j] = cplxOut<OutF>(dtr, dti);
                }
            }

            for (int k = k0; k < k1; ++k) {
                size_t idx = (size_t)sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
                auto sl_amp = slam[idx];
                R_re[k - k0] += sg * (Ftr * sl_amp.real() - Fti * sl_amp.imag());
                R_im[k - k0] += sg * (Ftr * sl_amp.imag() + Fti * sl_amp.real());
            }
        }
    }

    // 输出振幅（分块模式: 只写本 launch 负责的 [k0, k1)）
    for (int k = k0; k < k1; ++k) {
        int idx = sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
        if (offset_idx < num_offsets) {
            int nEv_seg = event_offsets[offset_idx + 1] - event_offsets[offset_idx];
            int amp_idx = amp_offsets[offset_idx]
                        + (event_idx - event_offsets[offset_idx]) * n_amplitudes * B.nPolar
                        + k * n_amplitudes + sl_idx + B.site;
            amplitudes[amp_idx] = cplxOut<Out>(R_re[k - k0], R_im[k - k0]);
        }
        (void)idx;
    }
}


// ---------------------------------------------------------------------------
// SL 复用：把每个 (共振态, σ, 事例) 的"与 L 无关"整块物化成表
//   表项 = [R, I, Rm, Im, Rg, Ig, ∂lnF/∂q0(re), ∂lnF/∂q0(im)]
//   = bwrSpecEval 乘顶点 Bv 之前的传播子部分。
// 主 kernel 里每个 SL 只需算顶点 Bv/lB（依赖 L）再组装 —— 传播子每事例每
// 共振态只算一次（19 SL → 1 次）。
// Lvtx 传 0：prop6 本身与顶点无关；而 Lvtx=0 时顶点项 dlnBf_dq0(0,q0,dd)≡0，
// 于是 dln 输出正好是不含顶点的传播子部分，逐 SL 再补顶点项。
// ---------------------------------------------------------------------------
CTPWA_KERNEL void bwrPropTableKernel(
    double* d_prop6,
    const DeviceMomenta* d_momenta,
    const DeviceMomenta* d_mom_tab,
    const DeviceResonance* d_res, int nRes,
    const double* d_all_params,
    const DecayNode* d_nodes, int nNodes,
    unsigned int free_mask,
    int nEvents, int nSigma)
{
    const int tid = CTPWA_TID();
    if (tid >= nRes * nSigma * nEvents) return;
    const int evt = tid % nEvents;
    const int t = tid / nEvents;
    const int s = t % nSigma;
    const int r = t / nSigma;
    double* out = d_prop6 + (size_t)tid * 8;
    for (int j = 0; j < 8; ++j) out[j] = 0.0;

    const DeviceResonance& res = d_res[r];
    if (!res.bwr_flag || res.param_count != 2) return;
    const DeviceMomenta* dm = (s == 0 || !d_mom_tab) ? d_momenta : &d_mom_tab[s];

    // 节点都折进 d_static 的共振态：主 kernel 已跳过这些节点 → 本行无人读，
    // 不必每轮重算（固定节点预算的"固定部分只算一次"）。多模式中间态可能对应
    // 多个节点，只要有一个自由节点就要填。
    int node_idx = -1;
    bool needed = false;
    for (int j = 0; j < nNodes; ++j) {
        if (d_nodes[j].mother_idx == res.particle_idx && d_nodes[j].mass[0] <= 0) {
            if (node_idx < 0) node_idx = j;
            if ((free_mask >> j) & 1u) { needed = true; break; }
        }
    }
    if (node_idx < 0 || !needed) return;

    const DecayNode& node = d_nodes[node_idx];
    LorentzVector pM = dm->getMomentum(evt, node.mother_idx);
    LorentzVector pD1 = dm->getMomentum(evt, node.daug1_idx);
    LorentzVector pD2 = dm->getMomentum(evt, node.daug2_idx);
    const double mm = pM.M();
    const double qq = breakup_momentum(mm, pD1.M(), pD2.M());
    const double md1 = pD1.M(), md2 = pD2.M();

    // q0 链：节点声明质量（>0）或"该子粒子是自由共振态"的参数质量
    double md1_q0 = node.mass[1], md2_q0 = node.mass[2];
    if (md1_q0 <= 0)
        for (int r2 = 0; r2 < nRes; ++r2)
            if (node.daug1_idx == d_res[r2].particle_idx && d_res[r2].param_count > 0) {
                md1_q0 = d_all_params[d_res[r2].param_offset];
                break;
            }
    if (md1_q0 <= 0) md1_q0 = md1;
    if (md2_q0 <= 0)
        for (int r2 = 0; r2 < nRes; ++r2)
            if (node.daug2_idx == d_res[r2].particle_idx && d_res[r2].param_count > 0) {
                md2_q0 = d_all_params[d_res[r2].param_offset];
                break;
            }
    if (md2_q0 <= 0) md2_q0 = md2;

    double Fr, Fi, dFr[16], dFi[16], d2Fr[1], d2Fi[1];
    const double* rp = d_all_params + res.param_offset;
    bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0, res.bwr_d,
                res.bwr_lmin, /*Lvtx=*/0, res.bwr_has_bf != 0,
                Fr, Fi, dFr, dFi, d2Fr, d2Fi, /*want_2nd=*/false,
                nullptr, nullptr, &out[6], &out[7], out);
}

// ---------------------------------------------------------------------------
// 固定节点预算：静态链因子
//   链振幅 F = Π_nodes F_node。参数已固定、且不依赖任何自由参数（子粒子不是
//   块内自由共振态）的节点，其因子在拟合中恒定 → 初始化时物化成表
//     d_static[σ][evt][sl] = Π_{static node} F_node(σ, evt, sl)
//   主 kernel 只跑自由节点，最后把这张表乘进 F（dln 不含静态节点，故
//   dF = F_total × dln 仍然成立）。
//   只填一次：静态节点参数不随 θ 变化，动量与 SL 组合在构造后固定。
// ---------------------------------------------------------------------------
CTPWA_KERNEL void staticChainKernel(
    double* d_static,
    const DeviceMomenta* d_momenta,
    const DeviceMomenta* d_mom_tab,
    const DeviceResonance* d_res, int nRes,
    const double* d_all_params,
    const DecayNode* d_nodes, int nNodes,
    const SL* d_slComb,
    unsigned int free_mask,
    int nEvents, int nSigma, int nSL)
{
    const int tid = CTPWA_TID();
    if (tid >= nSigma * nEvents) return;
    const int evt = tid % nEvents;
    const int s = tid / nEvents;
    const DeviceMomenta* dm = (s == 0 || !d_mom_tab) ? d_momenta : &d_mom_tab[s];
    double* out = d_static + ((size_t)s * nEvents + evt) * nSL * 2;

    for (int sl_idx = 0; sl_idx < nSL; ++sl_idx) {
        double ar = 1.0, ai = 0.0;

        for (int nodeIdx = 0; nodeIdx < nNodes; ++nodeIdx) {
            if ((free_mask >> nodeIdx) & 1u) continue;   // 自由节点留在热循环
            const DecayNode& node = d_nodes[nodeIdx];
            const int L = d_slComb[nodeIdx + sl_idx * nNodes].L;

            LorentzVector pM  = dm->getMomentum(evt, node.mother_idx);
            LorentzVector pD1 = dm->getMomentum(evt, node.daug1_idx);
            LorentzVector pD2 = dm->getMomentum(evt, node.daug2_idx);
            const double mm = pM.M();
            const double qq = breakup_momentum(mm, pD1.M(), pD2.M());

            // 与主 kernel 逐字同源的 m0/md1/md2 q0 链
            int mr = -1;
            if (node.mass[0] <= 0)
                for (int r = 0; r < nRes; ++r)
                    if (d_res[r].particle_idx == node.mother_idx) { mr = r; break; }
            double m0_q0;
            if (mr >= 0)
                m0_q0 = (d_res[mr].param_count > 0)
                    ? d_all_params[d_res[mr].param_offset] : 1.0;
            else if (node.mass[0] > 0) m0_q0 = node.mass[0];
            else m0_q0 = 1.0;

            double md1_q0 = node.mass[1], md2_q0 = node.mass[2];
            if (md1_q0 <= 0)
                for (int r = 0; r < nRes; ++r)
                    if (node.daug1_idx == d_res[r].particle_idx && d_res[r].param_count > 0) {
                        md1_q0 = d_all_params[d_res[r].param_offset]; break;
                    }
            if (md1_q0 <= 0) md1_q0 = pD1.M();
            if (md2_q0 <= 0)
                for (int r = 0; r < nRes; ++r)
                    if (node.daug2_idx == d_res[r].particle_idx && d_res[r].param_count > 0) {
                        md2_q0 = d_all_params[d_res[r].param_offset]; break;
                    }
            if (md2_q0 <= 0) md2_q0 = pD2.M();

            if (mr >= 0) {
                // 只有 BWR（2 参数）节点会被分类为静态（host 侧唯一裁决）
                const DeviceResonance& res = d_res[mr];
                if (!(res.bwr_flag && res.param_count == 2)) continue;
                const double* rp = d_all_params + res.param_offset;
                double Fr, Fi, dFr[16], dFi[16], d2r[1], d2i[1];
                bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0, res.bwr_d,
                            res.bwr_lmin, L, res.bwr_has_bf != 0,
                            Fr, Fi, dFr, dFi, d2r, d2i, /*want_2nd=*/false);
                const double tr = ar * Fr - ai * Fi;
                const double ti = ar * Fi + ai * Fr;
                ar = tr; ai = ti;
            } else if (node.has_bf) {
                const double bf = Bf<double>(L, qq, breakup_momentum(m0_q0, md1_q0, md2_q0),
                                             node.bf_d);
                ar *= bf; ai *= bf;
            }
        }

        out[2 * sl_idx] = ar;
        out[2 * sl_idx + 1] = ai;
    }
}

// ---------------------------------------------------------------------------
// 运动学标量表（Step 2）：[sigma][evt][node][4] = (mm, q, md1, md2)
// 与 SL 无关、与 θ 无关；每 (block, node, evt) 只算一次，热循环按表读。
// ---------------------------------------------------------------------------
CTPWA_KERNEL void kinTableKernel(
    double* out,
    const DeviceMomenta* d_momenta,
    const DeviceMomenta* d_mom_tab,
    const DecayNode* d_nodes, int nNodes,
    int nEvents, int nSigma)
{
    const int tid = CTPWA_TID();
    const int total = nSigma * nEvents * nNodes;
    if (tid >= total) return;
    const int node = tid % nNodes;
    const int ev = (tid / nNodes) % nEvents;
    const int s = tid / (nNodes * nEvents);
    const DeviceMomenta* dm = (s == 0 || !d_mom_tab) ? d_momenta : &d_mom_tab[s];
    const DecayNode& nd = d_nodes[node];
    LorentzVector pM  = dm->getMomentum(ev, nd.mother_idx);
    LorentzVector pD1 = dm->getMomentum(ev, nd.daug1_idx);
    LorentzVector pD2 = dm->getMomentum(ev, nd.daug2_idx);
    const double mm = pM.M();
    const double qq = breakup_momentum(mm, pD1.M(), pD2.M());
    double* o = out + (((size_t)s * nEvents + ev) * nNodes + node) * 4;
    o[0] = mm; o[1] = qq; o[2] = pD1.M(); o[3] = pD2.M();
}

// 跨链全同粒子: 将交换拓扑的 SL 振幅就地累加到原始振幅
// d_amp += sign * d_add,  sign = +1 (Bose) or -1 (Fermi)
CTPWA_KERNEL void addSLAmpsKernel(
    thrust::complex<double>* d_amp,
    const thrust::complex<double>* d_add,
    int total_size, double sign)
{
    const int idx = CTPWA_TID();
    if (idx >= total_size) return;
    d_amp[idx] = thrust::complex<double>(
        d_amp[idx].real() + sign * d_add[idx].real(),
        d_amp[idx].imag() + sign * d_add[idx].imag());
}

// ============================================================
// AmpCalc 实现
// ============================================================

// 小 kernel：将自由参数写入 device 端的 d_all_params 数组
CTPWA_KERNEL void updateResonanceParamsKernel(
    double* d_all_params,               // flat 自由参数数组
    const DeviceResonance* d_resonances,
    int resonance_count,
    const double* d_free_params,        // 全局自由参数数组
    const int* d_res_idx,               // 每个自由参数 → 共振态索引
    const int* d_param_idx,             // 每个自由参数 → params[] 下标
    const int* d_global_offset,         // 每个本block自由参数 → 全局slot下标
    int n_local_free)                   // 本 block 涉及的自由参数数
{
    const int i = CTPWA_TID();
    if (i >= n_local_free) return;
    int r = d_res_idx[i];
    int p = d_param_idx[i];
    // r 必须同时满足下界：越界读出的映射可能为负，负下标会读到别的共振态，
    // 用垃圾 param_offset 写 d_all_params → 越界写（CPU 段错误 / GPU illegal memory access）。
    if (r >= 0 && r < resonance_count) {
        int offset = d_resonances[r].param_offset;
        d_all_params[offset + p] = d_free_params[d_global_offset[i]];
    }
}

AmpCalc::AmpCalc()
{
    // 独立/旧路径：构造时从 env 冻结一次（之后修改 env 不影响本实例）。
    // RuntimeContext 会在 addBlock 之前调用 applyExecutionPolicy(plan.policy /
    // 一次 env 快照) 覆盖；JIT full 变体开关不在 ExecutionPolicy 字段内，只在此
    // 快照一次，且 policy.jit=false 时强制关闭。
    jit_hessian_env_ = (getenv("CTPWA_JIT_HESSIAN") != nullptr);
    applyExecutionPolicy(ctpwa::executionPolicyFromEnv());
}

void AmpCalc::applyExecutionPolicy(const ctpwa::ExecutionPolicy& policy)
{
    policy_ = policy;
    jit_enabled_ = policy.jit;
    jit_hessian_enabled_ = policy.jit && jit_hessian_env_;
    prop6_enabled_ = policy.prop6;
    kin_enabled_ = policy.kin;
    static_enabled_ = policy.static_factors;
    keep_slamp_ = policy.keep_slamp;
    ad_enabled_ = policy.ad;
    lift_enabled_ = policy.lift;
    lift_grad_enabled_ = policy.lift_grad;
    bwr_spec_enabled_ = policy.bwr_spec;
}

AmpCalc::~AmpCalc()
{
    // 不在此释放 GPU 内存：pybind11 对象通常在进程退出时的 GC 阶段析构，
    // 此时 torch 已销毁 CUDA 上下文，裸 cudaFree/cudaSetDevice 会段错误
    // （实测 "*** Break *** segmentation violation" in ~AmpCalc，rc=139）。
    // CUDA 上下文销毁时显存自动回收，无需手动释放。
    // 若需长进程内及时释放，应提供显式 release() API。
    // 注意：JIT 物化 buffer（block.jit 的 grad/full/slice，jitDestroy 也是
    // 裸 cudaFree）同样不在此释放。
    // cas_list_ 由 shared_ptr 自动释放
}

void AmpCalc::release()
{
    // 显式释放所有持久化缓冲。与析构函数不同：这里只应在进程仍持有有效
    // CUDA/CPU 后端上下文时调用（DIYMC 每批强度计算结束后）。
    // Phase 2C：释放前把当前持有量计入峰值（之后报告仍可给出历史高水位）。
    updatePersistentCachePeaks();
    int saved_dev = 0;
    cudaGetDevice(&saved_dev);

    auto bump = [](int& n, size_t v) {
        if (static_cast<int>(v) > n) n = static_cast<int>(v);
    };

    for (auto& b : blocks_) {
        // 这四个是 DevBuffer（唯一所有者）：clear() 即在各自设备上释放，无需切设备
        b.d_T.clear();
        b.d_dF.clear();
        b.d_prop6.clear();
        b.d_static.clear();
        int ng = 0;
        bump(ng, b.d_resonances.size());
        bump(ng, b.d_all_params.size());
        bump(ng, b.d_all_channels.size());
        bump(ng, b.d_T.size());
        bump(ng, b.d_dF.size());
        bump(ng, b.d_prop6.size());
        bump(ng, b.d_static.size());
        bump(ng, b.d_res_idx_.size());
        bump(ng, b.d_param_idx_.size());
        bump(ng, b.d_global_offset_.size());
        bump(ng, b.d_param_map_.size());
        bump(ng, b.d_global_idx_.size());
        bump(ng, b.jit.grad_buf.size());
        bump(ng, b.jit.full_buf.size());
        bump(ng, b.jit.grad_slice.size());
        bump(ng, b.jit.res_off_dev.size());

        for (int g = 0; g < ng; ++g) {
            ctpwa::ensure_device(g);
            auto free_at = [g](auto& vec) {
                if (g < static_cast<int>(vec.size()) && vec[g]) {
                    cudaFree(vec[g]);
                    vec[g] = nullptr;
                }
            };
            free_at(b.d_resonances);
            free_at(b.d_all_params);
            free_at(b.d_all_channels);
            free_at(b.d_res_idx_);
            free_at(b.d_param_idx_);
            free_at(b.d_global_offset_);
            free_at(b.d_param_map_);
            free_at(b.d_global_idx_);
            free_at(b.jit.grad_buf);
            free_at(b.jit.full_buf);
            free_at(b.jit.grad_slice);
            free_at(b.jit.res_off_dev);
        }
        b.jit = JitBlockState{};
    }

    auto free_int_vec = [](std::vector<int*>& v) {
        for (size_t g = 0; g < v.size(); ++g) {
            if (v[g]) { ctpwa::ensure_device(static_cast<int>(g)); cudaFree(v[g]); }
        }
        v.clear();
    };
    auto free_ad_vec = [](std::vector<ADBlockDesc*>& v) {
        for (size_t g = 0; g < v.size(); ++g) {
            if (v[g]) { ctpwa::ensure_device(static_cast<int>(g)); cudaFree(v[g]); }
        }
        v.clear();
    };

    d_params_per_gpu_.clear();
    d_grad_per_gpu_.clear();
    free_int_vec(d_ev_off_cache_);
    free_int_vec(d_amp_off_cache_);
    d_ev_off_bytes_.clear();
    d_amp_off_bytes_.clear();
    free_ad_vec(d_ad_desc_);
    d_ad_desc_cap_ = 0;

    cached_ev_off_.clear();
    cached_amp_off_.clear();
    blocks_.clear();
    slots_.clear();
    h_templates_.clear();
    h_param_templates_.clear();
    h_channel_templates_.clear();
    conjugate_broadcast_.clear();
    var_equal_ghosts_.clear();
    resonance_owners_.clear();
    // cas_list_ 由 shared_ptr 自动释放（AmpCasDecay 析构会 free SL/momenta 表）
    cas_list_.clear();

    ctpwa::ensure_device(saved_dev);
}

// M2/2A：清空与当前 batch 的事件数/四动量绑定的懒缓存表。
// reComputeAmps 里的 d_dF / d_prop6 / d_kin / d_static 都按“首批 batch 的 nEv×
// nSL×nSigma”懒分配并缓存（旧 analysis resident 路径 momenta 固定，缓存成立）。
// 运行期会复用同一 AmpCalc 连续求值不同 N / 不同 momenta 的 batch：更换 batch 前
// 调用本方法，令这些表按当前 batch 重新分配/重建。blocks_/slots_/模板/cas/JIT
// 计划与 batch 无关，保持不变。
void AmpCalc::invalidateBatchCaches()
{
    // Phase 2C：清空 batch 相关缓存前记录高水位（之后峰值不归零）。
    updatePersistentCachePeaks();
    for (auto& b : blocks_) {
        // ⚠ 保留各 vector 的长度（d_dF/d_prop6/d_T 的 size 在 addBlock 里已定为
        // n_gpu，下游 computeResonanceGradient/computeEffectiveCoupling 直接按 [gpu]
        // 访问）；只重置元素，令其在下一次 reComputeAmps 按当前 batch 重分配。
        for (auto& x : b.d_dF) x.reset();        // DevBuffer 在各自设备上释放
        for (auto& x : b.d_prop6) x.reset();
        for (auto& x : b.d_T) x.reset();         // 有效耦合表按当前 nEv×nPol 分配
        for (auto& x : b.d_kin) x.reset();
        for (auto& x : b.d_static) x.reset();
        for (auto& r : b.kin_ready) r = 0;
        for (auto& r : b.static_ready) r = 0;
    }
}

// 辅助：根据 free_indices 将自由参数的 params[] 下标展开
// free_indices: {-1}=全扫, {0,1}=扫params[0]和[1], 空=不拟合
static std::vector<int> expandFreeIndices(
    const std::vector<double>& params,
    const std::vector<int>& free_indices)
{
    std::vector<int> result;
    if (free_indices.empty()) return result;
    if (free_indices.size() == 1 && free_indices[0] == -1) {
        // 全扫
        for (int i = 0; i < static_cast<int>(params.size()); ++i) {
            result.push_back(i);
        }
    } else {
        for (int idx : free_indices) {
            if (idx >= 0 && idx < static_cast<int>(params.size())) {
                result.push_back(idx);
            }
        }
    }
    return result;
}

// host 侧 θ → (res_idx, param_idx) 绑定表（与 reComputeAmps 上传的三张表同源）
std::vector<std::array<int, 3>> AmpCalc::paramBindings(int block_idx) const
{
    std::vector<std::array<int, 3>> out;
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        if (slots_[s].block_idx == block_idx)
            out.push_back({slots_[s].res_idx, slots_[s].param_idx, s});
    }
    for (const auto& g : var_equal_ghosts_) {
        if (g.member_block == block_idx)
            out.push_back({g.member_res, g.member_param, g.owner_global});
    }
    for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
        if (cj_key.first != block_idx) continue;
        // kernel 侧是"整段参数拷贝"（owner 的全部参数 → 伙伴同一段）：
        // 自由参数按 owner 的槽映射；固定参数两边本来就是同一个配置值。
        for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
            if (slots_[s].block_idx == owner_key.first)
                out.push_back({cj_key.second, slots_[s].param_idx, s});
        }
    }
    return out;
}

void AmpCalc::addBlock(std::shared_ptr<AmpCasDecay> cas,
                       const std::vector<Resonance>& resonances,
                       int site,
                       const std::vector<std::vector<int>>& free_indices,
                       const std::vector<std::vector<std::vector<double>>>& free_ranges,
                       const std::set<std::string>& skip_slots_for,
                       const std::map<std::string, std::string>& conjugate_name_map,
                       const std::map<std::string, std::pair<double, double>>& var_range_override)
{
    // 1. 查找或添加 cas 到 cas_list_
    int cas_idx = -1;
    for (size_t i = 0; i < cas_list_.size(); ++i) {
        if (cas_list_[i] == cas) {
            cas_idx = static_cast<int>(i);
            break;
        }
    }
    if (cas_idx < 0) {
        cas_idx = static_cast<int>(cas_list_.size());
        cas_list_.push_back(cas);
    }

    // 2. 为每个 GPU 分配持久化 DeviceResonance 和 flat 参数数组
    int n_gpu = static_cast<int>(cas->nGpuTables());
    ResBlock block;
    block.cas_idx = cas_idx;
    block.site = site;
    block.resonance_count = static_cast<int>(resonances.size());
    block.d_resonances.resize(n_gpu, nullptr);
    block.d_all_params.resize(n_gpu, nullptr);
    block.d_all_channels.resize(n_gpu, nullptr);
    block.d_T.clear();  block.d_T.resize(n_gpu);
    block.d_dF.clear(); block.d_dF.resize(n_gpu);

    // 构建主机端 DeviceResonance 数组 + flat params + flat channels
    std::vector<DeviceResonance> h_res;
    std::vector<double> h_all_params;
    std::vector<double> h_all_channels;

    for (const auto& res : resonances) {
        DeviceResonance dr;
        dr.J = res.getJ();
        dr.P = res.getP();
        dr.particle_idx = cas->getParticleIndex(res.getTag());
        dr.type = res.getModelType();

        auto ordered_params = res.getOrderedParams();
        dr.param_offset = static_cast<int>(h_all_params.size());
        dr.param_count = static_cast<int>(ordered_params.size());
        h_all_params.insert(h_all_params.end(),
            ordered_params.begin(), ordered_params.end());
        // forward AD 模型专用路径（默认开启；策略 ad 由 CTPWA_AD 在计划构造期冻结）：
        // Flatte/GS。非 Flatte/GS、参数数越界、L>3、自由子质量节点保持原有字节码路径。
        {
            const bool ad_ok =
                (dr.type == ResModelType::Flatte && dr.param_count >= 2 && dr.param_count <= 5) ||
                (dr.type == ResModelType::GS && dr.param_count == 2 && !res.getChannels().empty());
            dr.ad_flag = (ad_enabled_ && ad_ok) ? 1 : 0;
        }

        const auto& channels = res.getChannels();
        dr.n_channels = static_cast<int>(channels.size());
        dr.channel_offset = static_cast<int>(h_all_channels.size());
        for (const auto& ch : channels) {
            h_all_channels.push_back(ch.first);
            h_all_channels.push_back(ch.second);
        }

        // 模型辅助数据 → 同一辅助段
        // Hist/Custom: 构造时已构建（getAuxData）；内置模型（BWR/BW/ONE/Flatte）:
        // 符号微分 aux 需要 decay 结构（q0 链的子粒子质量依赖）→ 此处构建。
        std::vector<double> aux = res.getAuxData();
        std::vector<double> aux2;   // 缩并版（可选）
        if (aux.empty() &&
            (dr.type == ResModelType::BWR || dr.type == ResModelType::BW ||
             dr.type == ResModelType::ONE || dr.type == ResModelType::Flatte ||
             dr.type == ResModelType::GS)) {
            const auto& opts = res.getOptions();
            int L = (dr.type == ResModelType::BWR) ? 1 : 2;
            auto it = opts.find("L");
            if (it != opts.end()) L = std::stoi(it->second);
            double dd = 3.0;
            it = opts.find("d");
            if (it != opts.end()) dd = std::stod(it->second);
            // 目标节点势垒因子: 由 Info.cu 构造 Resonance 时注入解析后的最终值
            bool has_bf = true;
            it = opts.find("has_bf");
            if (it != opts.end()) has_bf = (it->second == "1" || it->second == "true");
            std::vector<double> cf;
            for (const auto& ch : res.getChannels()) {
                cf.push_back(ch.first);
                cf.push_back(ch.second);
            }
            Q0MassDep m1d, m2d;
            double m1f = 0.0, m2f = 0.0;
            if (!cas->getDaughterMassDep(dr.particle_idx, dr.particle_idx,
                                         m1d, m1f, m2d, m2f)) {
                m1d = Q0MassDep::EventMass; m2d = Q0MassDep::EventMass;
            }
            // 宽度约定 Lmin（BWR Γ 与波无关恒用节点 SL 最小 L）:
            // 与 computeNodeFactor 的 node.l_min 同源（getHostDecayNodes 的
            // node.mother）→ 用中间态名 tag 查询（共振态名≠中间态名时也能命中）
            int Lmin = cas->getNodeLMin(res.getTag());
            if (Lmin < 0) Lmin = L;   // 无匹配 decay 节点时退化为块级 L
            aux = buildModelAST(dr.type, L, Lmin, dd, dr.param_count, dr.n_channels, cf,
                                m1d, m1f, m2d, m2f, has_bf);
            // 缩并版（提升量表）aux2：只给二阶/Hessian 路径用（梯度路径仍走 aux）。
            // 默认开；策略 lift 由 CTPWA_NO_LIFT 在计划构造期冻结（A/B/回退）。
            if (lift_enabled_)
                aux2 = buildModelAST(dr.type, L, Lmin, dd, dr.param_count, dr.n_channels, cf,
                                     m1d, m1f, m2d, m2f, has_bf, true);
        }
        // 梯度路径是否消费 aux2：策略 lift_grad 由 CTPWA_LIFT_GRAD 在计划构造期冻结。
        dr.use_aux2_grad = lift_grad_enabled_ ? 1 : 0;
        dr.aux_offset = static_cast<int>(h_all_channels.size());
        dr.aux_size = static_cast<int>(aux.size());
        h_all_channels.insert(h_all_channels.end(), aux.begin(), aux.end());
        if (!aux2.empty()) {
            dr.aux2_offset = static_cast<int>(h_all_channels.size());
            dr.aux2_size = static_cast<int>(aux2.size());
            h_all_channels.insert(h_all_channels.end(), aux2.begin(), aux2.end());
        }

        // BWR 解析特化资格: BWR + 2 参数 + q0 链子质量不是 M0Param（m1d/m2d 在
        // 上方 aux 构建分支作用域; 非内置模型分支此段仍执行, 变量不可见 →
        // 用独立重查）
        dr.bwr_flag = 0;
        dr.bwr_lmin = 0;
        dr.bwr_has_bf = 0;
        dr.bwr_d = 0.0;
        if (dr.type == ResModelType::BWR && dr.param_count == 2) {
            Q0MassDep mm1, mm2;
            double ff1 = 0.0, ff2 = 0.0;
            bool okdep = cas->getDaughterMassDep(dr.particle_idx, dr.particle_idx,
                                                 mm1, ff1, mm2, ff2);
            // M0Param（子粒子是质量浮动的共振态）也允许：闭式已经提供
            // ∂lnF/∂q0（见 bwrSpecEval 的新输出），子质量链在 kernel 里补
            if (okdep) {
                const auto& ropts = res.getOptions();
                double rdd = 3.0;
                auto itd = ropts.find("d");
                if (itd != ropts.end()) rdd = std::stod(itd->second);
                bool rhas_bf = true;
                auto ith = ropts.find("has_bf");
                if (ith != ropts.end()) rhas_bf = (ith->second == "1" || ith->second == "true");
                int rlmin = cas->getNodeLMin(res.getTag());
                if (rlmin < 0) rlmin = 1;
                dr.bwr_flag = 1;
                dr.bwr_lmin = rlmin;
                dr.bwr_has_bf = rhas_bf ? 1 : 0;
                dr.bwr_d = rhas_bf ? rdd : 0.0;
            }
        }

        h_res.push_back(dr);
    }
    h_templates_.push_back(h_res);
    h_param_templates_.push_back(h_all_params);
    h_channel_templates_.push_back(h_all_channels);

    for (int gpu = 0; gpu < n_gpu; ++gpu) {
        ctpwa::ensure_device(gpu);
        // DeviceResonance 数组
        cudaMalloc(&block.d_resonances[gpu],
                   resonances.size() * sizeof(DeviceResonance));
        cudaMemcpy(block.d_resonances[gpu], h_res.data(),
                   resonances.size() * sizeof(DeviceResonance),
                   cudaMemcpyHostToDevice);
        // flat 自由参数
        if (!h_all_params.empty()) {
            cudaMalloc(&block.d_all_params[gpu],
                       h_all_params.size() * sizeof(double));
            cudaMemcpy(block.d_all_params[gpu], h_all_params.data(),
                       h_all_params.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
        // flat channel masses
        if (!h_all_channels.empty()) {
            cudaMalloc(&block.d_all_channels[gpu],
                       h_all_channels.size() * sizeof(double));
            cudaMemcpy(block.d_all_channels[gpu], h_all_channels.data(),
                       h_all_channels.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
    }

    int block_idx = static_cast<int>(blocks_.size());
    blocks_.push_back(std::move(block));

    // 3. 记录参数槽映射
    for (size_t i = 0; i < resonances.size(); ++i) {
        // Skip slot creation for conjugate resonances (params shared via trans-linked chain)
        if (skip_slots_for.count(resonances[i].getName())) {
            // Determine owner name: use conjugate_name_map for name translation,
            // fall back to own name (for same-name matches)
            std::string owner_name = resonances[i].getName();
            auto cnm_it = conjugate_name_map.find(owner_name);
            if (cnm_it != conjugate_name_map.end())
                owner_name = cnm_it->second;
            auto owner_it = resonance_owners_.find(owner_name);
            if (owner_it != resonance_owners_.end()) {
                conjugate_broadcast_[{block_idx, (int)i}] = owner_it->second;
            }
            continue;
        }
        // 同名共振全局共享参数槽：共振名全局唯一（CP 共轭对等场景——
        // 同一共振 N 在两条链中宇称相反，共享 m/Γ 参数）
        {
            auto owner_it = resonance_owners_.find(resonances[i].getName());
            // 无自由参数的共振（如 ONE 模型的 chic0 出现在所有链，free 未配置）
            // 不做广播：广播会把 owner 的 nFree 传染给本块（reComputeAmps 的
            // conjugate_broadcast_ 循环把 cj.nFree = ow.nFree），导致无参数块
            // 被误判为 AD block 而重算 —— 振幅被字节码路径覆盖，θ=标称时
            // NLL 也偏离固定模式（实测 -950 vs -1427）。
            if (owner_it != resonance_owners_.end()
                && !free_indices[i].empty()) {
                conjugate_broadcast_[{block_idx, (int)i}] = owner_it->second;
                continue;
            }
        }
        // Register as owner for this resonance name
        resonance_owners_[resonances[i].getName()] = {block_idx, (int)i};

        auto ordered_params = resonances[i].getOrderedParams();
        auto expanded = expandFreeIndices(ordered_params, free_indices[i]);

        // 获取该共振态的 free_ranges（可能为空）
        const auto& ranges = (i < free_ranges.size()) ? free_ranges[i]
                            : std::vector<std::vector<double>>{};

        for (size_t si = 0; si < expanded.size(); ++si) {
            int p_idx = expanded[si];
            double val = ordered_params[p_idx];
            double lower, upper;
            if (si < ranges.size() && ranges[si].size() >= 2) {
                lower = ranges[si][0];
                upper = ranges[si][1];
            } else {
                // 默认范围：val ± 50% * |val|，正参数下界不低于 0
                double half = std::abs(val) * 0.5;
                lower = val - half;
                upper = val + half;
            }
            const auto& pnames = resonances[i].getOrderedParamNames();
            std::string pname = (p_idx < (int)pnames.size()) ? pnames[p_idx]
                                                            : ("p" + std::to_string(p_idx));
            std::string slot_name = resonances[i].getName() + "_" + pname;
            // Constraints.var_range: 按名字覆盖拟合范围
            auto vri = var_range_override.find(slot_name);
            if (vri != var_range_override.end()) {
                lower = vri->second.first;
                upper = vri->second.second;
            }
            slots_.push_back({block_idx, static_cast<int>(i), p_idx, val, lower,
                              upper, std::move(slot_name)});
        }
    }

    // 记录该块的自由参数信息（AD kernel 用）
    blocks_.back().free_global_idx.clear();
    blocks_.back().free_param_idx.clear();
    blocks_.back().nFree = 0;
    for (int s = 0; s < (int)slots_.size(); ++s) {
        if (slots_[s].block_idx == block_idx) {
            blocks_.back().free_global_idx.push_back(s);
            blocks_.back().free_param_idx.push_back(slots_[s].param_idx);
            blocks_.back().nFree++;
        }
    }

    // 计算 per-resonance d_dF offset/count（符号微分 kernel 用）
    int R = static_cast<int>(resonances.size());
    auto& off = blocks_.back().res_dF_offset_;
    auto& cnt = blocks_.back().res_dF_count_;
    off.assign(R, 0);
    cnt.assign(R, 0);
    for (int s = 0; s < (int)slots_.size(); ++s) {
        if (slots_[s].block_idx == block_idx) {
            int r = slots_[s].res_idx;
            if (r >= 0 && r < R) cnt[r]++;
        }
    }
    int cur = 0;
    for (int r = 0; r < R; ++r) {
        off[r] = cur;
        cur += cnt[r];
    }

    if (getenv("CTPWA_GRAD_DEBUG")) {
        const auto& bb = blocks_.back();
        fprintf(stderr, "[ctpwa][blk %d] site=%d R=%d nFree=%d res_off=[",
                block_idx, bb.site, R, bb.nFree);
        for (int r = 0; r < R; ++r) fprintf(stderr, "%d%s", off[r], r + 1 < R ? "," : "");
        fprintf(stderr, "] cnt=[");
        for (int r = 0; r < R; ++r) fprintf(stderr, "%d%s", cnt[r], r + 1 < R ? "," : "");
        fprintf(stderr, "] global_idx=[");
        for (size_t j = 0; j < bb.free_global_idx.size(); ++j)
            fprintf(stderr, "%d%s", bb.free_global_idx[j],
                    j + 1 < bb.free_global_idx.size() ? "," : "");
        fprintf(stderr, "] param_idx=[");
        for (size_t j = 0; j < bb.free_param_idx.size(); ++j)
            fprintf(stderr, "%d%s", bb.free_param_idx[j],
                    j + 1 < bb.free_param_idx.size() ? "," : "");
        fprintf(stderr, "]\n");
    }
    // Phase 2C：block 元数据（d_resonances/d_all_params/d_all_channels）已分配，
    // 更新持久缓存峰值（nTheta==0 的配置不会走 reComputeAmps）。
    updatePersistentCachePeaks();
}

void AmpCalc::applyVarEqual(const std::vector<std::vector<std::string>>& groups)
{
    if (groups.empty() || slots_.empty()) return;

    // name → slot 下标
    std::map<std::string, int> name_to_slot;
    for (size_t s = 0; s < slots_.size(); ++s)
        name_to_slot[slots_[s].name] = static_cast<int>(s);

    std::set<int> to_remove;   // 成员 slot 下标（降序移除）
    // (ghost, owner 移除前下标) — owner 槽下标在移除后重映射
    struct PendingGhost { VarEqualGhost g; int owner_pre; };
    std::vector<PendingGhost> pending;

    for (const auto& group : groups) {
        if (group.size() < 2) continue;
        // owner = 组内第一个有槽的名字
        int owner_slot = -1;
        for (const auto& nm : group) {
            auto it = name_to_slot.find(nm);
            if (it != name_to_slot.end()) { owner_slot = it->second; break; }
        }
        if (owner_slot < 0) {
            std::cerr << "Warning: var_equal 组中没有可用参数槽 (fix_var/trans 折叠后): [";
            for (size_t i = 0; i < group.size(); ++i) {
                if (i) std::cerr << ", ";
                std::cerr << group[i];
            }
            std::cerr << "]" << std::endl;
            continue;
        }
        if (to_remove.count(owner_slot)) {
            std::cerr << "Warning: var_equal 组的 owner 已被其他组合并，跳过: "
                      << slots_[owner_slot].name << std::endl;
            continue;
        }
        for (const auto& nm : group) {
            auto it = name_to_slot.find(nm);
            if (it == name_to_slot.end() || it->second == owner_slot) continue;
            int ms = it->second;
            const auto& ms_ = slots_[ms];
            pending.push_back(
                {{ms_.block_idx, ms_.res_idx, ms_.param_idx, -1}, owner_slot});
            to_remove.insert(ms);
        }
    }
    if (to_remove.empty()) return;

    // 移除成员槽（降序，避免下标漂移）
    for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it)
        slots_.erase(slots_.begin() + *it);

    // owner 全局槽下标重映射：被移除且下标 < owner 的槽使 owner 下标左移
    for (auto& p : pending) {
        int owner_after = p.owner_pre;
        for (int m : to_remove)
            if (m < owner_after) --owner_after;
        p.g.owner_global = owner_after;
        var_equal_ghosts_.push_back(p.g);
    }

    // 重建各 block 的自由参数信息（slot 下标已变；ghost 追加到 block 列表尾部）
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        auto& b = blocks_[bi];
        b.free_global_idx.clear();
        b.free_param_idx.clear();
        b.nFree = 0;
        for (int s = 0; s < (int)slots_.size(); ++s) {
            if (slots_[s].block_idx == (int)bi) {
                b.free_global_idx.push_back(s);
                b.free_param_idx.push_back(slots_[s].param_idx);
                b.nFree++;
            }
        }
        // var_equal ghost：值写入 + 梯度/Hessian 累加归属 owner 全局槽
        for (const auto& g : var_equal_ghosts_) {
            if (g.member_block == (int)bi) {
                b.free_global_idx.push_back(g.owner_global);
                b.free_param_idx.push_back(g.member_param);
                b.nFree++;
            }
        }
        int R = b.resonance_count;
        b.res_dF_offset_.assign(R, 0);
        b.res_dF_count_.assign(R, 0);
        for (int s = 0; s < (int)slots_.size(); ++s) {
            if (slots_[s].block_idx == (int)bi) {
                int r = slots_[s].res_idx;
                if (r >= 0 && r < R) b.res_dF_count_[r]++;
            }
        }
        for (const auto& g : var_equal_ghosts_) {
            if (g.member_block == (int)bi && g.member_res >= 0 && g.member_res < R)
                b.res_dF_count_[g.member_res]++;
        }
        int cur = 0;
        for (int r = 0; r < R; ++r) { b.res_dF_offset_[r] = cur; cur += b.res_dF_count_[r]; }
    }
}

// 静态 SL 缩减：构造期 A 全部物化后调用。仅保留"含自由参数（含 trans/var_equal
// 关联）链组合"的 slamp 表；固定链组合的 A 不再重算/求导，其 slamp（大样本下
// 数 GB/卡）释放。逃生阀 keep_slamp 仅由 env CTPWA_KEEP_SLAMP 在计划构造期冻结
// 而来（见 ExecutionPolicy）；trans/var_equal 的 early=false 只跳过逐 JP 早释放，
// 本函数末尾仍释放固定链（与旧行为一致）。
void AmpCalc::releaseStaticCasData()
{
    if (blocks_.empty() || cas_list_.empty()) return;
    // Phase 2C 复审加固：keep_slamp 来自冻结策略（仅 env CTPWA_KEEP_SLAMP；
    // 见 ExecutionPolicy），不再在释放路径读 env。
    if (keep_slamp_) {
        fprintf(stderr, "[ctpwa] 冻结策略 keep_slamp=true: 跳过静态 SL 释放\n");
        return;
    }
    // 需要保留的块：nFree>0（applyVarEqual 后权威，含 var_equal ghost 成员），
    // 或 conjugate(trans) 关联块且其 owner 有自由参数
    std::vector<char> keep(blocks_.size(), 0);
    for (size_t bi = 0; bi < blocks_.size(); ++bi)
        if (blocks_[bi].nFree > 0) keep[bi] = 1;
    for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
        if (owner_key.first >= 0 && owner_key.first < (int)blocks_.size()
            && blocks_[owner_key.first].nFree > 0)
            keep[cj_key.first] = 1;
    }
    std::vector<char> cas_keep(cas_list_.size(), 0);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        int ci = blocks_[bi].cas_idx;
        if (keep[bi] && ci >= 0 && ci < (int)cas_list_.size()) cas_keep[ci] = 1;
    }
    int freed = 0;
    for (size_t ci = 0; ci < cas_list_.size(); ++ci)
        if (!cas_keep[ci] && cas_list_[ci]->hasSLAmps()) {
            cas_list_[ci]->releaseStaticData();
            ++freed;
        }
    // 汇总释放日志注释掉; 诊断时取消注释
    // fprintf(stderr, "[ctpwa] releaseStaticCasData: 释放 %d 个无自由参数链组合的静态"
    //         " SL 表（保留 %d 个）\n", freed, (int)(cas_list_.size() - freed));
}

std::vector<AmpCalc::FreeBlockDesc> AmpCalc::describeFreeBlocks(int gpu) const
{
    std::vector<FreeBlockDesc> out;
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const ResBlock& block = blocks_[bi];
        if (block.nFree <= 0) continue;
        auto& cas = cas_list_[block.cas_idx];
        FreeBlockDesc d;
        d.cas_idx = block.cas_idx;
        d.site = block.site;
        d.nSL = static_cast<int>(cas->getNSLCombs());
        d.nEv = static_cast<int>(cas->getNEventsVec().at(gpu));
        d.nSigma = static_cast<int>(cas->getNSigma());
        d.nPolar = static_cast<int>(cas->getNPolarizations());
        auto h_nodes = cas->getHostDecayNodes();
        d.nNodes = static_cast<int>(h_nodes.size());
        d.node_free_mask = block.node_free_mask_;
        const int n = d.nSL * d.nNodes;
        d.L.resize(n); d.S.resize(n);
        const SL* dsl = cas->getDeviceSLCombs(gpu);
        if (dsl && n > 0) {
            std::vector<SL> hs(n);
            cudaMemcpy(hs.data(), dsl, sizeof(SL) * n, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; ++i) { d.L[i] = hs[i].L; d.S[i] = hs[i].S; }
        }
        for (const auto& s : slots_)
            if (s.block_idx == static_cast<int>(bi)) d.slot_names.push_back(s.name);
        // 节点元数据
        for (const auto& nd : h_nodes) {
            d.node_mass.push_back(nd.mass[0]);
            d.node_mass.push_back(nd.mass[1]);
            d.node_mass.push_back(nd.mass[2]);
            d.node_bfd.push_back(nd.bf_d);
            d.node_lmin.push_back(nd.l_min);
            d.node_hasbf.push_back(nd.has_bf ? 1 : 0);
            int mr = -1;
            const std::vector<DeviceResonance>* hres =
                (bi < h_templates_.size()) ? &h_templates_[bi] : nullptr;
            if (hres) {
                for (int r = 0; r < (int)hres->size(); ++r)
                    if ((*hres)[r].particle_idx == nd.mother_idx) { mr = r; break; }
            }
            if (mr >= 0 && hres) {
                const DeviceResonance& dr = (*hres)[mr];
                d.node_type.push_back(static_cast<int>(dr.type));
                d.node_param_off.push_back(dr.param_count > 0 ? dr.param_offset : -1);
                d.node_param_cnt.push_back(dr.param_count);
            } else {
                d.node_type.push_back(-1);
                d.node_param_off.push_back(-1);
                d.node_param_cnt.push_back(0);
            }
            d.node_particle.push_back(nd.mother_idx);
            d.node_daug1.push_back(nd.daug1_idx);
            d.node_daug2.push_back(nd.daug2_idx);
        }
        // block 的 flat 参数（d_all_params）
        {
            int npar = 0;
            if (bi < h_templates_.size())
                for (const auto& r : h_templates_[bi]) npar += r.param_count;
            if (npar > 0 && !block.d_all_params.empty() && block.d_all_params[gpu]) {
                d.all_params.resize(npar);
                cudaMemcpy(d.all_params.data(), block.d_all_params[gpu],
                           npar * sizeof(double), cudaMemcpyDeviceToHost);
            }
        }
        out.push_back(std::move(d));
    }
    return out;
}

// ============================================================================
// Phase 2C（P2C.2）：AmpCalc 持久缓存设备内存报告实现
//
// 只读、幂等、不调用任何设备 API；不改变任何分配/释放行为。
// 覆盖范围见 include/amplitude/AmpGen.cuh 中 CacheBytesBreakdown 注释。
// 原始指针缓冲（d_resonances/d_all_params/d_all_channels/d_*_idx/d_param_map/
// d_global_idx/d_ev_off_cache/d_amp_off_cache/d_ad_desc/JIT）按实际分配点记录的
// 字节或模板尺寸求和；DevBuffer 成员直接取 bytes()。
// ============================================================================
namespace {

template <class T>
std::size_t amp_devbuf_bytes_at(const std::vector<ctpwa::DevBuffer<T>>& bufs,
                                std::size_t gpu)
{
    return gpu < bufs.size() ? bufs[gpu].bytes() : 0;
}

std::size_t amp_ptr_bytes_at(const std::vector<int*>& ptrs,
                             const std::vector<std::size_t>& bytes,
                             std::size_t gpu)
{
    if (gpu >= ptrs.size() || ptrs[gpu] == nullptr) return 0;
    return gpu < bytes.size() ? bytes[gpu] : 0;
}

}  // namespace

std::vector<AmpCalc::CacheBytesBreakdown>
AmpCalc::persistentCacheBreakdownPerGpu() const
{
    std::size_t ng = 0;
    auto bump = [&ng](std::size_t n) {
        if (n > ng) ng = n;
    };
    for (const auto& b : blocks_) {
        bump(b.d_resonances.size());
        bump(b.d_all_params.size());
        bump(b.d_all_channels.size());
        bump(b.d_T.size());
        bump(b.d_dF.size());
        bump(b.d_prop6.size());
        bump(b.d_kin.size());
        bump(b.d_static.size());
        bump(b.d_res_idx_.size());
        bump(b.d_param_idx_.size());
        bump(b.d_global_offset_.size());
        bump(b.d_param_map_.size());
        bump(b.d_global_idx_.size());
        bump(b.jit.grad_buf_sz.size());
        bump(b.jit.full_buf_sz.size());
        bump(b.jit.grad_slice.size());
        bump(b.jit.res_off_dev.size());
    }
    bump(d_params_per_gpu_.size());
    bump(d_grad_per_gpu_.size());
    bump(d_ev_off_cache_.size());
    bump(d_amp_off_cache_.size());
    bump(d_ad_desc_.size());
    bump(persistent_cache_peak_bytes_.size());
    if (ng == 0) return {};

    std::vector<CacheBytesBreakdown> out(ng);
    for (std::size_t g = 0; g < ng; ++g) {
        CacheBytesBreakdown& d = out[g];
        for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
            const ResBlock& b = blocks_[bi];
            d.dF += amp_devbuf_bytes_at(b.d_dF, g);
            d.prop6 += amp_devbuf_bytes_at(b.d_prop6, g);
            d.kin += amp_devbuf_bytes_at(b.d_kin, g);
            d.static_factors += amp_devbuf_bytes_at(b.d_static, g);
            d.d_T += amp_devbuf_bytes_at(b.d_T, g);
            d.mapping += amp_ptr_bytes_at(b.d_res_idx_, b.d_res_idx_bytes_, g);
            d.mapping += amp_ptr_bytes_at(b.d_param_idx_, b.d_param_idx_bytes_, g);
            d.mapping +=
                amp_ptr_bytes_at(b.d_global_offset_, b.d_global_offset_bytes_, g);
            d.mapping += amp_ptr_bytes_at(b.d_param_map_, b.d_param_map_bytes_, g);
            d.mapping += amp_ptr_bytes_at(b.d_global_idx_, b.d_global_idx_bytes_, g);
            if (g < b.d_resonances.size() && b.d_resonances[g] != nullptr) {
                d.resonances +=
                    static_cast<std::size_t>(b.resonance_count) * sizeof(DeviceResonance);
            }
            if (g < b.d_all_params.size() && b.d_all_params[g] != nullptr &&
                bi < h_param_templates_.size()) {
                d.all_params += h_param_templates_[bi].size() * sizeof(double);
            }
            if (g < b.d_all_channels.size() && b.d_all_channels[g] != nullptr &&
                bi < h_channel_templates_.size()) {
                const std::size_t all_ch =
                    h_channel_templates_[bi].size() * sizeof(double);
                std::size_t aux_doubles = 0;
                if (bi < h_templates_.size()) {
                    for (const auto& dr : h_templates_[bi]) {
                        aux_doubles += static_cast<std::size_t>(dr.aux_size) +
                                       static_cast<std::size_t>(dr.aux2_size);
                    }
                }
                const std::size_t aux_bytes =
                    std::min(all_ch, aux_doubles * sizeof(double));
                d.model_aux += aux_bytes;
                d.channel_masses += all_ch - aux_bytes;
            }
            // JIT per-GPU 物化缓冲（默认关闭；仅 CTPWA_JIT=1 时非零）。
            if (g < b.jit.grad_buf.size() && b.jit.grad_buf[g] != nullptr &&
                g < b.jit.grad_buf_sz.size()) {
                d.jit += b.jit.grad_buf_sz[g];
            }
            if (g < b.jit.full_buf.size() && b.jit.full_buf[g] != nullptr &&
                g < b.jit.full_buf_sz.size()) {
                d.jit += b.jit.full_buf_sz[g];
            }
            if (g < b.jit.grad_slice.size() && b.jit.grad_slice[g] != nullptr &&
                b.cas_idx >= 0 && b.cas_idx < static_cast<int>(cas_list_.size())) {
                const int n_nodes = cas_list_[b.cas_idx]->getDecayChainSize();
                if (n_nodes > 0) d.jit += static_cast<std::size_t>(n_nodes) * sizeof(int);
            }
            if (g < b.jit.res_off_dev.size() && b.jit.res_off_dev[g] != nullptr) {
                d.jit += 256 * sizeof(int);
            }
        }
        if (g < d_ev_off_cache_.size() && d_ev_off_cache_[g] != nullptr)
            d.offset_cache += g < d_ev_off_bytes_.size() ? d_ev_off_bytes_[g] : 0;
        if (g < d_amp_off_cache_.size() && d_amp_off_cache_[g] != nullptr)
            d.offset_cache += g < d_amp_off_bytes_.size() ? d_amp_off_bytes_[g] : 0;
        {
            const auto params_b = d_params_per_gpu_.bytesPerDevice();
            const auto grad_b = d_grad_per_gpu_.bytesPerDevice();
            if (g < params_b.size()) d.params_per_gpu += params_b[g];
            if (g < grad_b.size()) d.params_per_gpu += grad_b[g];
            // MultiGpuStorage 的 reduce 中转缓冲（若曾分配）按 scratchDevice 归卡。
            if (d_params_per_gpu_.scratchDevice() == static_cast<int>(g))
                d.params_per_gpu += d_params_per_gpu_.scratchBytes();
            if (d_grad_per_gpu_.scratchDevice() == static_cast<int>(g))
                d.params_per_gpu += d_grad_per_gpu_.scratchBytes();
        }
        if (g < d_ad_desc_.size() && d_ad_desc_[g] != nullptr && d_ad_desc_cap_ > 0) {
            d.ad_desc +=
                static_cast<std::size_t>(d_ad_desc_cap_) * sizeof(ADBlockDesc);
        }
    }
    return out;
}

std::vector<std::size_t> AmpCalc::persistentCacheBytesPerGpu() const
{
    const auto bd = persistentCacheBreakdownPerGpu();
    std::vector<std::size_t> out(bd.size(), 0);
    for (std::size_t g = 0; g < bd.size(); ++g) out[g] = bd[g].total();
    return out;
}

std::vector<std::size_t> AmpCalc::persistentCachePeakBytesPerGpu() const
{
    const auto bd = persistentCacheBreakdownPerGpu();
    const std::size_t ng = std::max(bd.size(), persistent_cache_peak_bytes_.size());
    std::vector<std::size_t> out(ng, 0);
    for (std::size_t g = 0; g < persistent_cache_peak_bytes_.size() && g < ng; ++g)
        out[g] = persistent_cache_peak_bytes_[g];
    for (std::size_t g = 0; g < bd.size() && g < ng; ++g)
        out[g] = std::max(out[g], bd[g].total());
    return out;
}

void AmpCalc::updatePersistentCachePeaks()
{
    const auto bd = persistentCacheBreakdownPerGpu();
    const std::size_t ng = bd.size();
    if (persistent_cache_peak_bytes_.size() < ng)
        persistent_cache_peak_bytes_.resize(ng, 0);
    for (std::size_t g = 0; g < ng; ++g) {
        persistent_cache_peak_bytes_[g] =
            std::max(persistent_cache_peak_bytes_[g], bd[g].total());
    }
}

// 复审阻断②（task-36）：持久 offset cache 上传/复用。
//   * active n_gpu 行；按 n_gpu_cap 只增不缩；
//   * 内容不变复用（不重传）；内容变化时重传；所需字节变大时重新分配；
//   * 分配/拷贝失败显式抛错；分配字节记录在 d_ev_off_bytes_/d_amp_off_bytes_，
//     由 persistentCacheBreakdownPerGpu().offset_cache 报告（n_theta==0 也计入）。
void AmpCalc::ensureAmpOffsets(
    const std::vector<std::vector<int>>& event_offsets,
    const std::vector<std::vector<int>>& amp_offsets,
    int n_gpu)
{
    if (n_gpu <= 0) return;
    if (static_cast<int>(event_offsets.size()) < n_gpu ||
        static_cast<int>(amp_offsets.size()) < n_gpu)
        throw std::runtime_error(
            "AmpCalc::ensureAmpOffsets: offsets rows (" +
            std::to_string(event_offsets.size()) + "/" +
            std::to_string(amp_offsets.size()) + ") < active GPUs (" +
            std::to_string(n_gpu) + ")");

    int n_gpu_cap = n_gpu;
    for (const auto& b : blocks_)
        n_gpu_cap = std::max(n_gpu_cap, static_cast<int>(b.d_resonances.size()));
    for (const auto& c : cas_list_)
        n_gpu_cap = std::max(n_gpu_cap, c->nGpuTables());

    if (cached_ev_off_.size() < static_cast<std::size_t>(n_gpu_cap)) {
        cached_ev_off_.resize(n_gpu_cap);
        cached_amp_off_.resize(n_gpu_cap);
        d_ev_off_cache_.resize(n_gpu_cap, nullptr);
        d_amp_off_cache_.resize(n_gpu_cap, nullptr);
        d_ev_off_bytes_.resize(n_gpu_cap, 0);
        d_amp_off_bytes_.resize(n_gpu_cap, 0);
    }

    auto upload = [&](std::vector<int*>& cache, std::vector<std::size_t>& bytes,
                      std::vector<std::vector<int>>& cached,
                      const std::vector<std::vector<int>>& src,
                      const char* what) {
        for (int gpu = 0; gpu < n_gpu; ++gpu) {
            const std::size_t gi = static_cast<std::size_t>(gpu);
            const bool have = gi < cache.size() && cache[gi] != nullptr;
            if (have && cached[gi] == src[gi]) continue;
            ctpwa::ensure_device(gpu);
            const std::size_t need =
                std::max<std::size_t>(1, src[gi].size()) * sizeof(int);
            if (have && bytes[gi] < need) {
                cudaFree(cache[gi]);
                cache[gi] = nullptr;
                bytes[gi] = 0;
            }
            if (cache[gi] == nullptr) {
                cudaError_t e = cudaMalloc(&cache[gi], need);
                if (e != cudaSuccess) {
                    cache[gi] = nullptr;
                    throw std::runtime_error(
                        std::string("AmpCalc::ensureAmpOffsets: cudaMalloc(") + what +
                        ", " + std::to_string(need) + " B, gpu=" +
                        std::to_string(gpu) + ") failed: " + cudaGetErrorString(e));
                }
                bytes[gi] = need;
            }
            if (!src[gi].empty()) {
                cudaError_t e = cudaMemcpy(cache[gi], src[gi].data(),
                                           src[gi].size() * sizeof(int),
                                           cudaMemcpyHostToDevice);
                if (e != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("AmpCalc::ensureAmpOffsets: cudaMemcpy(") + what +
                        ", gpu=" + std::to_string(gpu) + ") failed: " +
                        cudaGetErrorString(e));
                }
            }
            cached[gi] = src[gi];
        }
    };
    upload(d_ev_off_cache_, d_ev_off_bytes_, cached_ev_off_, event_offsets,
           "event_offsets");
    upload(d_amp_off_cache_, d_amp_off_bytes_, cached_amp_off_, amp_offsets,
           "amp_offsets");
}

// 复审阻断②（task-36）：用持久 block metadata + 持久 offset cache 计算单 block
// 振幅；零瞬态设备分配（getAmps 只发射 kernel）。program block 下标 = addBlock
// 注册下标；cas 对应 blocks_[block_idx].cas_idx。
void AmpCalc::computeBlockAmplitudes(
    std::size_t block_idx,
    std::vector<ctComplex*>& d_amplitudes,
    const std::vector<std::vector<int>>& event_offsets,
    const std::vector<std::vector<int>>& amp_offsets,
    int n_amplitudes,
    bool out_float)
{
    if (block_idx >= blocks_.size())
        throw std::out_of_range(
            "AmpCalc::computeBlockAmplitudes: block_idx (" +
            std::to_string(block_idx) + ") >= blocks_.size() (" +
            std::to_string(blocks_.size()) + ")");
    ResBlock& block = blocks_[block_idx];
    if (block.cas_idx < 0 ||
        block.cas_idx >= static_cast<int>(cas_list_.size()) ||
        !cas_list_[static_cast<std::size_t>(block.cas_idx)])
        throw std::runtime_error(
            "AmpCalc::computeBlockAmplitudes: block " + std::to_string(block_idx) +
            " has invalid/null cas_idx " + std::to_string(block.cas_idx));
    auto& cas = cas_list_[static_cast<std::size_t>(block.cas_idx)];

    const std::size_t k = d_amplitudes.size();
    if (k == 0) return;
    if (block.d_resonances.size() < k || block.d_all_params.size() < k ||
        block.d_all_channels.size() < k)
        throw std::runtime_error(
            "AmpCalc::computeBlockAmplitudes: block " + std::to_string(block_idx) +
            " persistent metadata rows (" +
            std::to_string(block.d_resonances.size()) + "/" +
            std::to_string(block.d_all_params.size()) + "/" +
            std::to_string(block.d_all_channels.size()) + ") < active GPUs (" +
            std::to_string(k) + ")");
    if (static_cast<int>(k) > cas->nGpuTables())
        throw std::runtime_error(
            "AmpCalc::computeBlockAmplitudes: active GPUs (" + std::to_string(k) +
            ") > cas nGpuTables (" + std::to_string(cas->nGpuTables()) + ")");
    if (event_offsets.size() < k || amp_offsets.size() < k)
        throw std::runtime_error(
            "AmpCalc::computeBlockAmplitudes: offsets rows (" +
            std::to_string(event_offsets.size()) + "/" +
            std::to_string(amp_offsets.size()) + ") < active GPUs (" +
            std::to_string(k) + ")");

    ensureAmpOffsets(event_offsets, amp_offsets, static_cast<int>(k));

    std::vector<const DeviceResonance*> d_res(k, nullptr);
    std::vector<const double*> d_params(k, nullptr);
    std::vector<const double*> d_ch(k, nullptr);
    std::vector<const int*> d_amp_off_p(k, nullptr);
    std::vector<const int*> d_ev_off_p(k, nullptr);
    std::vector<int> num_off(k, 0);
    for (std::size_t g = 0; g < k; ++g) {
        d_res[g] = block.d_resonances[g];
        d_params[g] = block.d_all_params[g];
        d_ch[g] = block.d_all_channels[g];
        d_amp_off_p[g] = g < d_amp_off_cache_.size() ? d_amp_off_cache_[g] : nullptr;
        d_ev_off_p[g] = g < d_ev_off_cache_.size() ? d_ev_off_cache_[g] : nullptr;
        num_off[g] = static_cast<int>(amp_offsets[g].size());
    }
    cas->getAmps(d_amplitudes, d_res, d_params, d_ch, d_amp_off_p, d_ev_off_p,
                 num_off, block.resonance_count, block.site, n_amplitudes,
                 out_float);
    // offset cache（以及 block metadata）懒分配已发生 → 更新持久缓存高水位。
    updatePersistentCachePeaks();
}

const std::shared_ptr<AmpCasDecay>& AmpCalc::blockCas(std::size_t block_idx) const
{
    if (block_idx >= blocks_.size())
        throw std::out_of_range(
            "AmpCalc::blockCas: block_idx (" + std::to_string(block_idx) +
            ") >= blocks_.size() (" + std::to_string(blocks_.size()) + ")");
    const int ci = blocks_[block_idx].cas_idx;
    if (ci < 0 || ci >= static_cast<int>(cas_list_.size()) || !cas_list_[ci])
        throw std::runtime_error(
            "AmpCalc::blockCas: block " + std::to_string(block_idx) +
            " has invalid/null cas_idx " + std::to_string(ci));
    return cas_list_[static_cast<std::size_t>(ci)];
}

void AmpCalc::updateResonanceParametersOnly(const double* d_params, int n_gpu,
                                              int primary_dev)
{
    const int n_free = nFreeResParams();
    if (n_free == 0 || blocks_.empty() || n_gpu <= 0) return;
    if (primary_dev < 0) primary_dev = 0;   // CPU 张量的 index() 是 -1，设备号归一化
    int n_gpu_cap = n_gpu;
    for (const auto& b : blocks_)
        n_gpu_cap = std::max(n_gpu_cap, static_cast<int>(b.d_resonances.size()));
    for (const auto& c : cas_list_)
        n_gpu_cap = std::max(n_gpu_cap, c->nGpuTables());

    if (d_params_per_gpu_.size() < (size_t)n_gpu_cap)
        d_params_per_gpu_.resize(n_gpu_cap);
    d_params_per_gpu_.broadcast_from_pointer(primary_dev, d_params, n_free);
    // 保持函数内后续逻辑的当前设备语义一致（broadcast 内部用 DeviceGuard 会还原）
    ctpwa::ensure_device(primary_dev);

    for (int gpu = 0; gpu < n_gpu; ++gpu) {
        ctpwa::ensure_device(gpu);
        int blockSize = 256;
        // 为每个 block 更新 DeviceResonance 中的自由参数
        // （slot → (res_idx, param_idx, global_idx) 映射在 addBlock 后固定，持久化懒分配）
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            auto& block = blocks_[bi];

            if (!block.d_res_idx_.size()) {
                block.d_res_idx_.assign(n_gpu_cap, nullptr);
                block.d_param_idx_.assign(n_gpu_cap, nullptr);
                block.d_global_offset_.assign(n_gpu_cap, nullptr);
                block.d_res_idx_bytes_.assign(n_gpu_cap, 0);
                block.d_param_idx_bytes_.assign(n_gpu_cap, 0);
                block.d_global_offset_bytes_.assign(n_gpu_cap, 0);
            } else if (block.d_res_idx_.size() < (size_t)n_gpu_cap) {
                block.d_res_idx_.resize(n_gpu_cap, nullptr);
                block.d_param_idx_.resize(n_gpu_cap, nullptr);
                block.d_global_offset_.resize(n_gpu_cap, nullptr);
                block.d_res_idx_bytes_.resize(n_gpu_cap, 0);
                block.d_param_idx_bytes_.resize(n_gpu_cap, 0);
                block.d_global_offset_bytes_.resize(n_gpu_cap, 0);
            }
            if (block.d_res_idx_[gpu]) continue;  // 映射已上传过（内容固定）

            // 收集本 block 涉及的 slots（按原始 slots_ 顺序的子集）
            std::vector<int> local_res_idx, local_param_idx, local_global_offset;
            for (int s = 0; s < n_free; ++s) {
                if (slots_[s].block_idx == static_cast<int>(bi)) {
                    local_res_idx.push_back(slots_[s].res_idx);
                    local_param_idx.push_back(slots_[s].param_idx);
                    local_global_offset.push_back(s);
                }
            }
            // 追加 var_equal ghost 成员：值写 owner 槽的 θ（广播），
            // 与真实槽同样进入 updateResonanceParamsKernel（写入成员参数位置）
            for (const auto& g : var_equal_ghosts_) {
                if (g.member_block == static_cast<int>(bi)) {
                    local_res_idx.push_back(g.member_res);
                    local_param_idx.push_back(g.member_param);
                    local_global_offset.push_back(g.owner_global);
                }
            }
            int n_local = static_cast<int>(local_res_idx.size());
            if (n_local == 0) continue;

            const std::size_t map_bytes =
                std::max(1, n_local) * sizeof(int);
            cudaMalloc(&block.d_res_idx_[gpu], map_bytes);
            cudaMalloc(&block.d_param_idx_[gpu], map_bytes);
            cudaMalloc(&block.d_global_offset_[gpu], map_bytes);
            if (block.d_res_idx_bytes_.size() < (size_t)n_gpu_cap) {
                block.d_res_idx_bytes_.resize(n_gpu_cap, 0);
                block.d_param_idx_bytes_.resize(n_gpu_cap, 0);
                block.d_global_offset_bytes_.resize(n_gpu_cap, 0);
            }
            block.d_res_idx_bytes_[gpu] = map_bytes;
            block.d_param_idx_bytes_[gpu] = map_bytes;
            block.d_global_offset_bytes_[gpu] = map_bytes;
            cudaMemcpy(block.d_res_idx_[gpu], local_res_idx.data(), n_local * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(block.d_param_idx_[gpu], local_param_idx.data(), n_local * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(block.d_global_offset_[gpu], local_global_offset.data(), n_local * sizeof(int), cudaMemcpyHostToDevice);
        }

        // 启动 updateResonanceParams（每个 GPU 只需更新一次全局 slot 映射——见下方统一 kernel）
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            auto& block = blocks_[bi];
            // 可安全读取的条目数 = 已上传 map 的字节数 / sizeof(int)。
            // 不能用 free_global_idx.size()：对既是本地槽拥有者又是 conjugate 广播成员的
            // 块，上面的广播循环会把 free_global_idx 整体换成 owner 的槽表（长度不同），
            // 导致 n_local 超过 map 长度 → kernel 越界读 d_res_idx_/d_param_idx_/d_global_offset_。
            const int map_len = (gpu < (int)block.d_res_idx_bytes_.size()
                                 && block.d_res_idx_bytes_[gpu] > 0)
                ? static_cast<int>(block.d_res_idx_bytes_[gpu] / sizeof(int)) : 0;
            int n_local = static_cast<int>(block.free_global_idx.size());
            if (map_len > 0 && n_local > map_len) {
                static bool once_warn = false;
                if (!once_warn) {
                    fprintf(stderr, "[ctpwa] slotmap mismatch: block=%zu map_len=%d free_global_idx=%d"
                                    " (clamped; conjugate broadcast overwrote own slots)\n",
                            bi, map_len, n_local);
                    once_warn = true;
                }
                n_local = map_len;
            }
            if (n_local <= 0 || !block.d_res_idx_[gpu]) continue;
            int grid = (n_local + blockSize - 1) / blockSize;
            CTPWA_LAUNCH(updateResonanceParamsKernel, grid, blockSize, 0, 
                block.d_all_params[gpu], block.d_resonances[gpu],
                block.resonance_count,
                d_params_per_gpu_[gpu], block.d_res_idx_[gpu],
                block.d_param_idx_[gpu], block.d_global_offset_[gpu], n_local);
        }

        // Broadcast theta params to conjugate blocks (cross-chain shared resonances)
        for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
            int cj_bi = cj_key.first, cj_ri = cj_key.second;
            int ow_bi = owner_key.first, ow_ri = owner_key.second;
            auto& cj_block = blocks_[cj_bi];
            auto& ow_block = blocks_[ow_bi];
            // Read owner param_offset and param_count from template
            const auto& h_template = h_templates_[ow_bi];
            int ow_offset = h_template[ow_ri].param_offset;
            int ow_count = h_template[ow_ri].param_count;
            const auto& cj_template = h_templates_[cj_bi];
            int cj_offset = cj_template[cj_ri].param_offset;
            // Copy param values from owner to conjugate
            double* d_ow_params = ow_block.d_all_params[gpu] + ow_offset;
            double* d_cj_params = cj_block.d_all_params[gpu] + cj_offset;
            cudaMemcpy(d_cj_params, d_ow_params,
                       ow_count * sizeof(double), cudaMemcpyDeviceToDevice);
        }

        // var_equal 值广播由 updateResonanceParamsKernel 的 ghost 条目完成
        // （ghost 的 d_global_offset 指向 owner 槽，写入即 θ[owner]）

        // 为 conjugate 块填充自由参数信息（从 owner 复制；参数值已广播）
        for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
            auto& cj = blocks_[cj_key.first];
            auto& ow = blocks_[owner_key.first];
            cj.nFree = ow.nFree;
            cj.free_global_idx = ow.free_global_idx;
            cj.free_param_idx = ow.free_param_idx;
            // 被广播共振的 d_dF 局部区间必须用 owner 的（cj 块自身 count=0，
            // 否则该共振的 dF 在 cj 块内不累加 → θ 梯度/二阶导缺半块贡献）
            int ci = cj_key.second, oi = owner_key.second;
            if (ci >= 0 && ci < (int)cj.res_dF_count_.size()
                && oi >= 0 && oi < (int)ow.res_dF_count_.size()) {
                cj.res_dF_offset_[ci] = ow.res_dF_offset_[oi];
                cj.res_dF_count_[ci] = ow.res_dF_count_[oi];
            }
        }

    }
    ctpwa::ensure_device(primary_dev);
}

void AmpCalc::reComputeAmps(std::vector<ctComplex*>& d_amplitudes,
                            const double* d_params,
                            int n_amplitudes,
                            const std::vector<std::vector<int>>& event_offsets,
                            const std::vector<std::vector<int>>& amp_offsets,
                            size_t n_polar,
                            int primary_dev,
                            bool need_derivatives)
{
    int n_gpu = static_cast<int>(d_amplitudes.size());
    // Phase 2C 复审加固（k≤cap 复用）：batch-scan 尾批可传 k<n_gpu_tables(cap)。
    // 持久 per-GPU 数组按 cap 管理（只增不缩）；执行循环仍按实际 k。避免先小后大
    // 越界，也避免缩容后丢失缓存/重复泄漏。
    int n_gpu_cap = n_gpu;
    for (const auto& b : blocks_)
        n_gpu_cap = std::max(n_gpu_cap, static_cast<int>(b.d_resonances.size()));
    for (const auto& c : cas_list_)
        n_gpu_cap = std::max(n_gpu_cap, c->nGpuTables());
    int n_free = nFreeResParams();
    if (n_free == 0 || blocks_.empty()) return;
    if (primary_dev < 0) primary_dev = 0;   // CPU 张量的 index() 是 -1，设备号归一化
    std::vector<std::string> plan_blocks;   // CTPWA_PLAN_DUMP：收集各 block 的 FactorPlan

    // CTPWA_PROF: 分段时间（含 sync），定位 reComputeAmps 的瓶颈段
    auto _prof_ad = getenv("CTPWA_PROF") != nullptr;
    auto _prof_t = std::chrono::high_resolution_clock::now();
    auto prof_tick = [&](const char* tag) {
        if (!_prof_ad) return;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        fprintf(stderr, "[PROF-AD] %-18s %8.2f ms\n", tag,
                std::chrono::duration<double, std::milli>(t1 - _prof_t).count());
        _prof_t = t1;
    };

    // primary = d_params 所在设备（调用方显式传入）。
    // 不能在此 cudaGetDevice——torch 的 .to() 会把运行时当前设备切走，
    // 用当前设备做广播源会读到错误内存（双卡下 theta 变零 → BF 除零 → NaN）。

    // 1-2. offsets 缓存 + 参数更新（与 value-only forward 共用同一实现）
    ensureAmpOffsets(event_offsets, amp_offsets, n_gpu);
    updateResonanceParametersOnly(d_params, n_gpu, primary_dev);

    // 3. 每个 GPU: 重跑 computeAmpsKernel
    for (int gpu = 0; gpu < n_gpu; ++gpu) {
        ctpwa::ensure_device(gpu);
        int blockSize = 256;

        // 重跑 computeAmpsKernel：AD block 按 nFree 分组，每组一次合并启动
        // （同 stream 隐式顺序依赖，无需 per-block sync）
        int* d_amp_offsets = d_amp_off_cache_[gpu];
        int* d_event_offsets = d_ev_off_cache_[gpu];
        int num_offsets = static_cast<int>(amp_offsets[gpu].size());
        // 所有有符号微分 aux 的块（含 Custom）→ 统一标量 kernel
        std::vector<int> custom_blocks;
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            if (blocks_[bi].nFree <= 0) continue;
            custom_blocks.push_back(static_cast<int>(bi));
        }

        // ---- JIT 计划构建（每块一次，懒；失败 → 该块回退解释器）----
        for (int bi : custom_blocks) {
            auto& block = blocks_[bi];
            if (block.jit.built) continue;
            block.jit.built = true;
            if (!jit_enabled_) continue;
            // 模板按 block 索引（cas 可被多 block 共享，但模板每 block 一份）
            const auto& h_res = h_templates_[bi];
            const auto& h_ch = h_channel_templates_[bi];
            auto& cas = cas_list_[block.cas_idx];
            std::vector<DecayNode> h_nodes = cas->getHostDecayNodes();
            std::vector<JitNodeSpec> specs;
            std::vector<std::vector<double>> aux_list;
            int hessian_target = -1;
            for (int ni = 0; ni < (int)h_nodes.size(); ++ni) {
                const DecayNode& n = h_nodes[ni];
                if (n.mass[0] > 0) continue;   // 母粒子固定质量 → 非共振态节点
                int mr = -1;
                for (int r = 0; r < (int)h_res.size(); ++r)
                    if (h_res[r].particle_idx == n.mother_idx) { mr = r; break; }
                if (mr < 0) continue;
                const DeviceResonance& dr = h_res[mr];
                // 排除：Interp（查表不走字节码）、无 aux、param_count 0/超限
                // （param_count=0 时内核 P_r≥1 与 nvals=2 布局不匹配 → 保持解释器）
                if (dr.type == ResModelType::Interp || dr.aux_size <= 0 ||
                    dr.param_count < 1 || dr.param_count > 16)
                    continue;
                // JIT 只物化 F/dF（grad 变体）；二阶（full）变体只在显式要求 Hessian
                // JIT 时生成 —— 默认不生成：full 版段是 grad 的 5~10 倍长，pass-1 每次
                // NLL 都要算，320k 事例下反而比解释器慢（实测 3.07s → 4.15s）。
                // Hessian 走解释器（正确，只是慢），拟合主循环吃 JIT 收益。
                if (jit_hessian_enabled_ && hessian_target < 0 && mr == 0)
                    hessian_target = (int)specs.size();
                JitNodeSpec sp;
                sp.node_idx = ni;
                sp.mother_idx = n.mother_idx;
                sp.daug1_idx = n.daug1_idx;
                sp.daug2_idx = n.daug2_idx;
                sp.mass0 = n.mass[0];
                sp.mass1 = n.mass[1];
                sp.mass2 = n.mass[2];
                sp.bf_d = n.bf_d;
                sp.param_offset = dr.param_offset;
                sp.param_count = dr.param_count;
                specs.push_back(sp);
                aux_list.emplace_back(h_ch.begin() + dr.aux_offset,
                                      h_ch.begin() + dr.aux_offset + dr.aux_size);
            }
            if (getenv("CTPWA_JIT_DEBUG"))
                fprintf(stderr, "[ctpwa] block %d (bi=%d): custom nodes=%zu specs=%zu\n",
                        bi, bi, h_nodes.size(), specs.size());
            if (!specs.empty())
                jitCompileBlock(block.jit, specs, aux_list, hessian_target);
        }

        // 确保 d_dF / d_param_map 已分配（懒分配持久化）
        for (int bi : custom_blocks) {
            auto& block = blocks_[bi];
            auto& cas = cas_list_[block.cas_idx];
            int nSL = static_cast<int>(cas->getNSLCombs());
            int nEv = static_cast<int>(cas->getNEventsVec()[gpu]);
            int nSigma = cas->getNSigma();
            size_t dF_size = (size_t)nEv * nSL * block.nFree * nSigma;
            // d_dF 存储随 dF_float_（仅 Float 档 float2(8B)；Double/hybrid 保持
            // ctComplex(16B)——hybrid 的 dF 必须 double，勿用 float_out_）。
            // 分配在懒分配首帧，档位构造期固定。
            size_t dF_bytes = dF_size * (dF_float_ ? sizeof(float2) : sizeof(ctComplex));
            // 容量不足时重分配：runtime 会复用同一 AmpCalc 求不同 N 的 batch；
            // 旧 resident 路径 N 固定，不触发重分配，行为不变。
            if (need_derivatives &&
                (!block.d_dF[gpu] || block.d_dF[gpu].bytes() < dF_bytes))
                block.d_dF[gpu].allocate_bytes(gpu, dF_bytes);
            // SL 复用表（仅当块内有 BWR 共振态才分配）：
            // [res][nSigma][nEv][8] doubles，传播子每事例每共振态一份。
            if (static_cast<int>(block.d_prop6.size()) < n_gpu_cap)
                block.d_prop6.resize(n_gpu_cap);
            bool has_bwr = false;
            for (const auto& dr : h_templates_[bi])
                if (dr.bwr_flag && dr.param_count == 2) { has_bwr = true; break; }
            size_t prop_bytes = (size_t)std::max(1, block.resonance_count)
                              * (size_t)nSigma * (size_t)nEv * 8 * sizeof(double);
            if (has_bwr && prop6_enabled_ &&
                (!block.d_prop6[gpu] || block.d_prop6[gpu].bytes() < prop_bytes)) {
                block.d_prop6[gpu].allocate_bytes(gpu, prop_bytes);
            }
            // 运动学标量表（Step 2）：[sigma][evt][node][4] = (mm,q,md1,md2)
            if (block.d_kin.size() < (size_t)n_gpu_cap) block.d_kin.resize(n_gpu_cap);
            if (block.kin_ready.size() < (size_t)n_gpu_cap)
                block.kin_ready.resize(n_gpu_cap, 0);
            if (kin_enabled_ && !block.kin_ready[gpu]) {
                const int nNodesK = static_cast<int>(cas->getDecayChainSize());
                const int totalK = nSigma * nEv * nNodesK;
                if (totalK > 0) {
                    block.d_kin[gpu].allocate_bytes(gpu, (size_t)totalK * 4 * sizeof(double));
                    CTPWA_LAUNCH(kinTableKernel, (totalK + 255) / 256, 256, 0,
                        block.d_kin[gpu].data(), cas->getMomenta()[gpu],
                        cas->getMomentaTab(gpu), cas->getDecayNodes(gpu),
                        nNodesK, nEv, nSigma);
                    block.kin_ready[gpu] = 1;
                }
            }
            // ---- 固定节点预算：节点分类（host，一次）+ 静态链因子表分配 ----
            // 分类与表内容都不随 θ 变化（静态节点参数固定、动量固定），故只算一次。
            if (block.d_static.empty()) block.d_static.resize(n_gpu_cap);
            else if (block.d_static.size() < (size_t)n_gpu_cap)
                block.d_static.resize(n_gpu_cap);
            if (block.static_ready.size() < (size_t)n_gpu_cap)
                block.static_ready.resize(n_gpu_cap, 0);
            if (static_enabled_ && !block.d_static[gpu] && !block.static_ready[gpu]) {
                const std::vector<DecayNode> h_nodes = cas->getHostDecayNodes();
                const auto& h_res = h_templates_[bi];
                const int nNodes = static_cast<int>(h_nodes.size());
                // 该共振态是否有"质量"自由槽（p==0）：决定它作为子粒子是否改变 q0
                auto has_free_mass = [&](int r) {
                    if (r < 0 || r >= (int)block.res_dF_count_.size()) return false;
                    const int off = block.res_dF_offset_[r];
                    const int cnt = block.res_dF_count_[r];
                    for (int j = 0; j < cnt; ++j)
                        if (block.free_param_idx[off + j] == 0) return true;
                    return false;
                };
                unsigned int mask = 0;   // bit i = 节点留在热循环
                int n_static = 0;
                // hasSLAmps()：本 cas 没被 releaseStaticCasData 裁掉。
                // 填表 kernel 要读 slamp 的同生共死兄弟 d_mom_tab（σ>0 重建动量），
                // 且主 kernel 也要 slamp 才能算 A —— 权威判据就是它。真出现
                // "有 free 参数却被裁"的编程错误时，这里退化为不建表（走热循环），
                // 而不是去读已释放的指针。
                const bool ok = (nNodes > 0 && nNodes <= 32 && nEv > 0
                                 && (int)cas->getNSLCombs() > 0 && cas->hasSLAmps());
                if (ok == false && getenv("CTPWA_STATIC_DEBUG"))
                    fprintf(stderr, "[ctpwa][blk %d] static: 跳过（nNodes=%d nEv=%d "
                            "nSL=%d hasSLAmps=%d）\n", bi, nNodes, nEv,
                            (int)cas->getNSLCombs(), (int)cas->hasSLAmps());
                for (int i = 0; ok && i < nNodes; ++i) {
                    const DecayNode& nd = h_nodes[i];
                    int mr = -1;
                    if (nd.mass[0] <= 0)
                        for (int r = 0; r < (int)h_res.size(); ++r)
                            if (h_res[r].particle_idx == nd.mother_idx) { mr = r; break; }
                    // 自由节点 = 自身参数 free，或某个子粒子是"带自由质量"的块内共振态
                    // （父参数固定但子质量 float 时 q0 依赖 θ，梯度缺项 → FD 会挂）
                    bool free_node = (mr >= 0 && mr < (int)block.res_dF_count_.size()
                                      && block.res_dF_count_[mr] > 0);
                    if (!free_node && nd.mass[1] <= 0)
                        for (int r = 0; r < (int)h_res.size() && !free_node; ++r)
                            if (nd.daug1_idx == h_res[r].particle_idx && has_free_mass(r))
                                free_node = true;
                    if (!free_node && nd.mass[2] <= 0)
                        for (int r = 0; r < (int)h_res.size() && !free_node; ++r)
                            if (nd.daug2_idx == h_res[r].particle_idx && has_free_mass(r))
                                free_node = true;
                    // 只有"能在这里算出来"的节点才折进表：共振节点需 BWR(2 参数)，
                    // 非共振节点因子是 Bf 或 1 —— 其余模型（Custom/Interp/ONE）留热循环。
                    const bool foldable = (mr >= 0)
                        ? (h_res[mr].bwr_flag && h_res[mr].param_count == 2) : true;
                    if (free_node || !foldable) mask |= (1u << i);
                    else ++n_static;
                }
                block.node_free_mask_ = mask;
                block.n_static_nodes_ = n_static;
                const int nSLb = static_cast<int>(cas->getNSLCombs());
                // 内存预算：表只有 [σ][evt][SL]（无极化维），正好是**一份 SLamp 的
                // 1/nPolar**（SLamp 送 [σ][SL][evt][pol]）。nPolar==1 时二者等大，
                // 等于把 SLamps 存两遍 —— 那正是要避免的，此时不建表（退回热循环）。
                const size_t table_bytes = (size_t)nSigma * (size_t)nEv * (size_t)nSLb
                                         * 2 * sizeof(double);
                const size_t slamp_bytes = (size_t)nSigma * (size_t)nEv * (size_t)nSLb
                                         * n_polar * sizeof(ctComplex);
                const bool fits_budget = (table_bytes * 2 <= slamp_bytes);
                if (ok && n_static > 0 && fits_budget) {
                    block.d_static[gpu].allocate_bytes(gpu, table_bytes);
                } else {
                    block.static_ready[gpu] = 1;   // 无静态节点/超预算 → 永不建表
                }
                if (getenv("CTPWA_STATIC_DEBUG"))
                    fprintf(stderr, "[ctpwa][blk %d] static: nodes=%d static=%d mask=0x%x"
                            " table=%.1fMB slamp=%.1fMB%s\n",
                            bi, nNodes, n_static, mask,
                            table_bytes / 1048576.0, slamp_bytes / 1048576.0,
                            (ok && n_static > 0 && !fits_budget) ? " [skipped: nPolar<2]" : "");
            }
            if (!block.d_param_map_.size())
                block.d_param_map_.assign(n_gpu_cap, nullptr);
            else if (block.d_param_map_.size() < (size_t)n_gpu_cap)
                block.d_param_map_.resize(n_gpu_cap, nullptr);
            if (!block.d_param_map_[gpu]) {
                const std::size_t pm_bytes = block.nFree * sizeof(int);
                cudaMalloc(&block.d_param_map_[gpu], pm_bytes);
                cudaMemcpy(block.d_param_map_[gpu], block.free_param_idx.data(),
                           block.nFree * sizeof(int), cudaMemcpyHostToDevice);
                if (block.d_param_map_bytes_.size() < (size_t)n_gpu_cap)
                    block.d_param_map_bytes_.resize(n_gpu_cap, 0);
                block.d_param_map_bytes_[gpu] = pm_bytes;
            }
        }

        // 分配 desc 缓冲并启动 unified kernel
        int n_custom = (int)custom_blocks.size();
        if (d_ad_desc_.size() < (size_t)n_gpu_cap)
            d_ad_desc_.resize(n_gpu_cap, nullptr);
        if (n_custom > d_ad_desc_cap_) {
            // 按 cap 为全部卡重建（k<cap 时也须保证后续更大 k 的卡容量足够，
            // 否则只重建 k 张卡会把 d_ad_desc_cap_ 记成全局容量 → 后续越界）。
            for (int g = 0; g < n_gpu_cap; ++g) {
                ctpwa::ensure_device(g);
                if (d_ad_desc_[g]) cudaFree(d_ad_desc_[g]);
                cudaMalloc(&d_ad_desc_[g], n_custom * sizeof(ADBlockDesc));
            }
            // 恢复外层循环的当前设备！否则嵌套循环后 current device 停在最后一个
            // 设备上，gpu=0 的 cudaMemcpy / kernel 启动都会在错误上下文执行，
            // 跨设备读 desc → cudaErrorIllegalAddress（实测 2×A100 首次 getNLL 必现）
            ctpwa::ensure_device(gpu);
            d_ad_desc_cap_ = n_custom;
        }

        std::vector<ADBlockDesc> h_desc;
        // Custom block：独立标量 kernel（参数数 P 运行时，dF 直接输出）
        if (!custom_blocks.empty()) {
            h_desc.clear();
            int sl_start = 0, max_evt = 0;
            for (int bi : custom_blocks) {
                auto& block = blocks_[bi];
                auto& cas = cas_list_[block.cas_idx];
                ADBlockDesc d;
                d.d_prop6 = (prop6_enabled_ && !block.d_prop6.empty())
                    ? block.d_prop6[gpu].data() : nullptr;
                d.nPropRes = d.d_prop6 ? block.resonance_count : 0;
                d.d_static = (static_enabled_ && !block.d_static.empty())
                    ? block.d_static[gpu].data() : nullptr;
                d.d_vtx = nullptr;   // 生产路径：现算顶点
                d.d_kin = (kin_enabled_ && !block.kin_ready.empty()
                           && block.kin_ready[gpu] && !block.d_kin.empty())
                          ? block.d_kin[gpu].data() : nullptr;
                d.kin_nNodes = static_cast<int>(cas->getDecayChainSize());
                d.node_free_mask = d.d_static ? block.node_free_mask_ : 0xFFFFFFFFu;
                // 跨共振导数项的门控：节点 i 的子粒子若是本块内带参数的共振态，
                // 才需要 q0/Bf 修正项。纯拓扑，预先算好。
                {
                    unsigned int fd_mask = 0;
                    const auto h_nodes_fd = cas->getHostDecayNodes();
                    const auto& hres_fd = h_templates_[bi];
                    // 只有"质量参数自由"的子共振态才需要 ∂q0/∂m / ∂lnBf/∂q0 修正；
                    // 内核里对应判据是 B.d_param_map[off] == 0（0 = mass 槽位）。
                    auto mass_free_fd = [&](int r) {
                        if (r < 0 || r >= 8 || r >= block.resonance_count) return false;
                        const int off = block.res_dF_offset_[r];
                        const int cnt = block.res_dF_count_[r];
                        if (off < 0 || cnt <= 0) return false;
                        for (int j = 0; j < cnt; ++j) {
                            const int g = off + j;
                            if (g >= 0 && g < (int)block.free_param_idx.size()
                                && block.free_param_idx[g] == 0) return true;
                        }
                        return false;
                    };
                    for (int ni = 0; ni < (int)h_nodes_fd.size() && ni < 32; ++ni) {
                        const auto& nd = h_nodes_fd[ni];
                        // 与内核一致：match_r = 本节点母粒子对应的共振态（第一个匹配），
                        // 内核在 q0 项里跳过 r2 == match_r。
                        int match_r_fd = -1;
                        for (int rr = 0; rr < (int)hres_fd.size() && rr < 8; ++rr)
                            if (hres_fd[rr].particle_idx == nd.mother_idx) { match_r_fd = rr; break; }
                        // 内核里这两块只在 match_r>=0 时执行；且 q0 块要求母粒子不是
                        // BW/ONE，Bf 块要求节点带 Bf 且母粒子不是 BW。
                        if (match_r_fd < 0 || nd.mass[0] > 0) continue;
                        const auto& mr_fd = hres_fd[match_r_fd];
                        const bool q0_blk = (mr_fd.type != ResModelType::BW
                                             && mr_fd.type != ResModelType::ONE);
                        const bool bf_blk = (nd.has_bf
                                             && mr_fd.type != ResModelType::BW);
                        if (!q0_blk && !bf_blk) continue;
                        for (int r = 0; r < (int)hres_fd.size() && r < 8; ++r) {
                            const auto& dr = hres_fd[r];
                            if (r == match_r_fd) continue;
                            if (dr.param_count <= 0 || !mass_free_fd(r)) continue;
                            if ((nd.mass[1] <= 0 && nd.daug1_idx == dr.particle_idx) ||
                                (nd.mass[2] <= 0 && nd.daug2_idx == dr.particle_idx)) {
                                fd_mask |= (1u << ni);
                                break;
                            }
                        }
                    }
                    d.node_free_daughter_mask = fd_mask;
                    d.dbg = getenv("CTPWA_FD_DEBUG") ? 1 : 0;
                    if (getenv("CTPWA_FD_FORCE0")) d.node_free_daughter_mask = 0;
                    if (getenv("CTPWA_FD_FORCE1")) d.node_free_daughter_mask = 0xFFFFFFFFu;
                }
                d.d_momenta = cas->getMomenta()[gpu];
                d.d_slComb = cas->getDeviceSLCombs(gpu);
                d.d_slamp_tab = cas->getSLAmpsTab(gpu);
                d.d_res = block.d_resonances[gpu];
                d.d_all_params = block.d_all_params[gpu];
                d.d_all_channels = block.d_all_channels[gpu];
                d.d_decayNodes = cas->getDecayNodes(gpu);
                d.d_param_map = block.d_param_map_[gpu];
                d.d_dF_tab = need_derivatives ? block.d_dF[gpu].data() : nullptr;
                d.nSigma = cas->getNSigma();
                d.d_mom_tab = cas->getMomentaTab(gpu);
                d.d_sign_tab = cas->getSignsTab(gpu);
                d.resonance_count = block.resonance_count;
                d.nFree = block.nFree;
                for (int r = 0; r < block.resonance_count && r < 8; ++r) {
                    d.res_dF_offset[r] = block.res_dF_offset_[r];
                    d.res_dF_count[r] = block.res_dF_count_[r];
                }
                d.decayChain_size = cas->getDecayChainSize();
                d.nEvents = static_cast<int>(cas->getNEventsVec()[gpu]);
                d.nSL = static_cast<int>(cas->getNSLCombs());
                d.nPolar = static_cast<int>(n_polar);
                d.sl_start = sl_start;
                d.site = block.site;
                // JIT 读端字段：默认解释器（JIT 循环按需覆盖）
                d.d_jit_out = nullptr;
                d.d_jit_slice = nullptr;
                if (getenv("CTPWA_ABLATE")) d.decayChain_size = 0;   // 消融：跳过节点求值，保留访存
                if (getenv("CTPWA_PROF"))
                    fprintf(stderr, "[PROF-BLK] bi=%d nSL=%d nEv=%d nFree=%d nPolar=%d nSigma=%d fdMask=0x%x\n",
                            bi, d.nSL, d.nEvents,
                            block.nFree, d.nPolar, cas->getNSigma(),
                            d.node_free_daughter_mask);
                // ---- FactorPlan 登记（Step 1：只登记已有的两张表，kernel 不读它）----
                if (getenv("CTPWA_PLAN_DUMP")) {
                    ctpwa::FactorPlan fp;
                    fp.bi = bi; fp.gpu = gpu;
                    fp.nSL = d.nSL; fp.nEv = d.nEvents; fp.nSigma = d.nSigma;
                    if (d.d_prop6)
                        fp.add(ctpwa::FactorKind::Core, ctpwa::SLKey::None,
                               ctpwa::Lifetime::Iter,
                               std::max(1, block.resonance_count) * d.nSigma,
                               d.nEvents);
                    if (d.d_kin)
                        fp.add(ctpwa::FactorKind::Kin, ctpwa::SLKey::None,
                               ctpwa::Lifetime::Dataset,
                               d.nSigma * d.kin_nNodes, d.nEvents);
                    if (d.d_static)
                        fp.add(ctpwa::FactorKind::Static, ctpwa::SLKey::FullSL,
                               ctpwa::Lifetime::Dataset,
                               d.nSigma * d.nSL, d.nEvents);
                    plan_blocks.push_back(fp.to_json());
                }
                h_desc.push_back(d);
                sl_start += d.nSL;
                max_evt = std::max(max_evt, d.nEvents);
            }
            // 只在首次 reComputeAmps 落盘（后续每轮变化相同）
            if (!plan_blocks.empty()) {
                if (const char* pp = getenv("CTPWA_PLAN_DUMP")) {
                    static bool plan_dumped = false;
                    if (!plan_dumped) {
                        plan_dumped = true;
                        if (FILE* pf = fopen(pp, "w")) {
                            fprintf(pf, "{\"blocks\":[");
                            for (size_t i = 0; i < plan_blocks.size(); ++i)
                                fprintf(pf, "%s%s", i ? "," : "", plan_blocks[i].c_str());
                            fprintf(pf, "]}\n");
                            fclose(pf);
                        }
                    }
                }
            }
            // ---- JIT pass-1 物化（每块每 GPU；同流顺序保证在统一 kernel 前完成）----
            for (size_t ci = 0; ci < custom_blocks.size(); ++ci) {
                auto& block = blocks_[custom_blocks[ci]];
                auto& dd = h_desc[ci];
                if (!block.jit.enabled) continue;
                auto& cas = cas_list_[block.cas_idx];
                // 粒子 → param_offset 表（无参数 -1；q0 链子粒子质量用）
                std::vector<int> rpo(256, -1);
                const auto& h_res = h_templates_[custom_blocks[ci]];
                for (const auto& dr : h_res) {
                    if (dr.particle_idx < 0 || dr.particle_idx >= 256) continue;
                    if (dr.param_count > 0) rpo[dr.particle_idx] = dr.param_offset;
                }
                if (jitPrepareGrad(block.jit, gpu, cas->getMomenta()[gpu],
                                   cas->getMomentaTab(gpu), block.d_all_params[gpu],
                                   rpo.data(), cas->getDeviceSLCombs(gpu),
                                   cas->getDecayChainSize(),
                                   static_cast<int>(cas->getNEventsVec()[gpu]),
                                   static_cast<int>(cas->getNSLCombs()),
                                   cas->getNSigma())) {
                    jitLaunchGrad(block.jit, gpu);
                    if (getenv("CTPWA_JIT_DEBUG"))
                        fprintf(stderr, "[ctpwa] grad prep+launch ok (gpu %d)\n", gpu);
                } else if (getenv("CTPWA_JIT_DEBUG"))
                    fprintf(stderr, "[ctpwa] grad prep FAILED (gpu %d)\n", gpu);
                // pass-2 读端字段（prep 失败 → null → 解释器回退）
                bool gready = (int)block.jit.grad_ready.size() > gpu && block.jit.grad_ready[gpu];
                dd.d_jit_out = gready ? block.jit.grad_buf[gpu] : nullptr;
                dd.d_jit_slice = gready ? block.jit.grad_slice[gpu] : nullptr;
            }
            // ---- SL 复用表：传播子每 (共振态, σ, 事例) 算一次 ----
            // 必须在 updateResonanceParamsKernel 之后（表用当前 θ 的质量/宽度）。
            for (size_t ci = 0; ci < custom_blocks.size(); ++ci) {
                auto& block = blocks_[custom_blocks[ci]];
                if (!prop6_enabled_ || block.d_prop6.empty() || !block.d_prop6[gpu]) continue;
                auto& cas = cas_list_[block.cas_idx];
                int nEv = static_cast<int>(cas->getNEventsVec()[gpu]);
                int nSigma = cas->getNSigma();
                int total = block.resonance_count * nSigma * nEv;
                if (total <= 0) continue;
                int grid_prop = (total + 255) / 256;
                // 静态表启用时，已折进表的共振态不必重算传播子行（否则全 free）
                const unsigned int eff_mask =
                    (static_enabled_ && !block.d_static.empty() && block.d_static[gpu])
                        ? block.node_free_mask_ : 0xFFFFFFFFu;
                CTPWA_LAUNCH(bwrPropTableKernel, grid_prop, 256, 0,
                    block.d_prop6[gpu].data(), cas->getMomenta()[gpu],
                    cas->getMomentaTab(gpu), block.d_resonances[gpu],
                    block.resonance_count, block.d_all_params[gpu],
                    cas->getDecayNodes(gpu), cas->getDecayChainSize(),
                    eff_mask, nEv, nSigma);
            }
            prof_tick("prop-table");
            // ---- 固定节点预算：静态链因子表（一次性；填完置 static_ready）----
            for (size_t ci = 0; ci < custom_blocks.size(); ++ci) {
                auto& block = blocks_[custom_blocks[ci]];
                if (block.d_static.empty() || !block.d_static[gpu]) continue;
                if (gpu < (int)block.static_ready.size() && block.static_ready[gpu]) continue;
                auto& cas = cas_list_[block.cas_idx];
                const int nEv = static_cast<int>(cas->getNEventsVec()[gpu]);
                const int nSigma = cas->getNSigma();
                const int nSLb = static_cast<int>(cas->getNSLCombs());
                const int total = nSigma * nEv;
                if (total <= 0) continue;
                const std::vector<DecayNode> h_nodes = cas->getHostDecayNodes();
                CTPWA_LAUNCH(staticChainKernel, (total + 255) / 256, 256, 0,
                    block.d_static[gpu].data(), cas->getMomenta()[gpu],
                    cas->getMomentaTab(gpu), block.d_resonances[gpu],
                    block.resonance_count, block.d_all_params[gpu],
                    cas->getDecayNodes(gpu), (int)h_nodes.size(),
                    cas->getDeviceSLCombs(gpu), block.node_free_mask_,
                    nEv, nSigma, nSLb);
                block.static_ready[gpu] = 1;
            }
            prof_tick("static-table");
            int nblocks = static_cast<int>(h_desc.size());
            cudaMemcpy(d_ad_desc_[gpu], h_desc.data(), nblocks * sizeof(ADBlockDesc),
                       cudaMemcpyHostToDevice);
            // 一维化：工作项数 = SL 总数 × 每 block 最大事件数
            dim3 gridC(static_cast<unsigned int>(
                (static_cast<size_t>(sl_start) * max_evt + 255) / 256));
            // 档位选择用各 block 的最大 nPolar（防御 block 间不一致；正常全局一致）
            int nPol_first = 0;
            for (const auto& d : h_desc) nPol_first = max(nPol_first, d.nPolar);
            int m = polMode();
            if (m == 0) {  // auto：选最小满足的 A 档位，>1024 降级 B16
                m = 1;
                if (nPol_first > 256) m = 2;
                if (nPol_first > 512) m = 3;
                if (nPol_first > 1024) m = 5;
            }
            // 性能消融开关（仅 A256 档、且 A=float2/dF=ctComplex 时生效）
            int abl_mode = 0;
            if (const char* e = getenv("CTPWA_AMP_ABL")) abl_mode = atoi(e);
            if (abl_mode < 0 || abl_mode > 6) abl_mode = 0;
            if (abl_mode > 0 && nPol_first > 256) abl_mode = 0;
            // CTPWA_ABL_SMEM=1：每次 launch 预留 64 KB 动态共享内存，把占用率压到
            // 1 block/SM（8 warps），用于把"工作量"与"占用率"分开。
            int abl_smem = getenv("CTPWA_ABL_SMEM") ? 65536 : 0;
            // 输出精度由实参推导: out_amp 定 A 类型(OutA)，dF_tag 定 dF 类型(OutF)。
            // hybrid: A float2 + dF double2（D 系列语义不变）;
            // Float 档: A float2 + dF float2; double: 均为 ctComplex。
            auto launchCustom = [&](auto* out_amp, auto* dF_tag) {
                using OutA = std::remove_pointer_t<decltype(out_amp)>;
                using OutF = std::remove_pointer_t<decltype(dF_tag)>;
                switch (m) {
                case 2:
                    CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 512, OutA, OutF>), gridC, blockSize, 0, 
                        out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                        d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                    break;
                case 3:
                    CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 1024, OutA, OutF>), gridC, blockSize, 0, 
                        out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                        d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                    break;
                case 4:
                    for (int k0 = 0; k0 < nPol_first; k0 += 8)
                        CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<8, 8, OutA, OutF>), gridC, blockSize, 0, 
                            out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                            d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, k0);
                    break;
                case 5:
                    for (int k0 = 0; k0 < nPol_first; k0 += 16)
                        CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<16, 16, OutA, OutF>), gridC, blockSize, 0, 
                            out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                            d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, k0);
                    break;
                default: {  // 1 = A256：全量单 launch
                    if (abl_mode > 0) {
                        if constexpr (std::is_same_v<OutA, float2>
                                      && std::is_same_v<OutF, ctComplex>) {
                            switch (abl_mode) {
                            case 1:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 1>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 1>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            case 2:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 2>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 2>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            case 3:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 3>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 3>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            case 4:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 4>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 4>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            case 5:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 5>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 5>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            case 6:
                                if (abl_smem) CTPWA_SMEM_ATTR((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 6>), abl_smem);
                                CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF, 6>), gridC, blockSize, abl_smem,
                                    out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                                    d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                                return;
                            default: break;
                            }
                        } else {
                            static bool abl_warned = false;
                            if (!abl_warned) {
                                abl_warned = true;
                                fprintf(stderr, "[ABL] 仅支持 A=float2 + dF=ctComplex，忽略 CTPWA_AMP_ABL=%d\n",
                                        abl_mode);
                            }
                        }
                    }
                    CTPWA_LAUNCH_P((&computeCustomAmpsKernelT<0, 256, OutA, OutF>), gridC, blockSize, 0, 
                        out_amp, d_ad_desc_[gpu], nblocks, sl_start, max_evt,
                        d_amp_offsets, d_event_offsets, num_offsets, n_amplitudes, 0);
                    break;
                }
                }
            };

            // ---- CTPWA_DUMP_BLOCK：把 kernel 输入原样落盘（独立 nvcc 测试用）----
            if (const char* dump_path = getenv("CTPWA_DUMP_BLOCK")) {
                static bool block_dumped = false;
                if (!block_dumped) {
                    block_dumped = true;
                    FILE* f = fopen(dump_path, "wb");
                    if (f) {
                        ctpwa::kdump::Header hd{};
                        hd.magic = ctpwa::kdump::kMagic;
                        hd.version = ctpwa::kdump::kVersion;
                        hd.n_blocks = (int)h_desc.size();
                        hd.n_amp = n_amplitudes;
                        hd.n_pol = (int)n_polar;
                        hd.max_evt = max_evt;
                        hd.sl_total = sl_start;
                        hd.num_offsets = (int)amp_offsets[gpu].size();
                        hd.n_ev_offsets = (int)event_offsets[gpu].size();
                        fwrite(&hd, sizeof(hd), 1, f);
                        fwrite(amp_offsets[gpu].data(), sizeof(int), hd.num_offsets, f);
                        fwrite(event_offsets[gpu].data(), sizeof(int), hd.n_ev_offsets, f);
                        for (size_t ci = 0; ci < custom_blocks.size(); ++ci) {
                            const int bi = custom_blocks[ci];
                            auto& block = blocks_[bi];
                            auto& cas = cas_list_[block.cas_idx];
                            const ADBlockDesc& d = h_desc[ci];
                            const int nSL = d.nSL, nEv = d.nEvents, nSig = d.nSigma;
                            const int nPol = d.nPolar, nRes = d.resonance_count;
                            const int nNodes = (int)cas->getDecayChainSize();
                            DeviceMomenta dm0{};
                            cudaMemcpy(&dm0, d.d_momenta, sizeof(dm0), cudaMemcpyDeviceToHost);
                            const int nParts = dm0.n_particles_per_event;
                            int nParams = 0, nChannels = 0;
                            for (const auto& dr : h_templates_[bi]) {
                                nParams += dr.param_count;
                                // aux 段 = Flatte channels（每道 2 个）+ 模型 aux，
                                // 与 addBlock 里 h_all_channels 的构造一致。
                                nChannels = std::max(nChannels,
                                    std::max(dr.channel_offset + 2 * dr.n_channels,
                                             dr.aux_offset + dr.aux_size));
                            }
                            ctpwa::kdump::BlockHeader bh{};
                            bh.nSL = nSL; bh.nEv = nEv; bh.nSigma = nSig; bh.nPolar = nPol;
                            bh.nRes = nRes; bh.nFree = d.nFree; bh.nNodes = nNodes;
                            bh.site = d.site; bh.sl_start = d.sl_start;
                            bh.node_free_mask = d.node_free_mask;
                            bh.node_free_daughter_mask = d.node_free_daughter_mask;
                            bh.nPropRes = d.nPropRes;
                            bh.has_static = d.d_static ? 1 : 0;
                            bh.has_prop6 = d.d_prop6 ? 1 : 0;
                            bh.nParts = nParts; bh.nChannels = nChannels; bh.nParams = nParams;
                            bh.has_kin = d.d_kin ? 1 : 0;
                            bh.kin_nNodes = d.kin_nNodes;
                            fwrite(&bh, sizeof(bh), 1, f);
                            // momenta: [sigma][ev][part][4]
                            std::vector<LorentzVector> mbuf((size_t)nSig * nEv * nParts);
                            for (int sg = 0; sg < nSig; ++sg) {
                                DeviceMomenta dm{};
                                if (sg == 0 || !d.d_mom_tab) {
                                    dm = dm0;
                                } else {
                                    cudaMemcpy(&dm, &d.d_mom_tab[sg], sizeof(dm),
                                               cudaMemcpyDeviceToHost);
                                }
                                cudaMemcpy(mbuf.data() + (size_t)sg * nEv * nParts, dm.momenta,
                                           (size_t)nEv * nParts * sizeof(LorentzVector),
                                           cudaMemcpyDeviceToHost);
                            }
                            fwrite(mbuf.data(), sizeof(LorentzVector), mbuf.size(), f);
                            std::vector<double> sign(nSig, 1.0);
                            if (d.d_sign_tab)
                                cudaMemcpy(sign.data(), d.d_sign_tab, nSig * sizeof(double),
                                           cudaMemcpyDeviceToHost);
                            fwrite(sign.data(), sizeof(double), nSig, f);
                            // slComb [nSL][nNodes]
                            std::vector<SL> sl((size_t)nSL * nNodes);
                            cudaMemcpy(sl.data(), d.d_slComb, sl.size() * sizeof(SL),
                                       cudaMemcpyDeviceToHost);
                            fwrite(sl.data(), sizeof(SL), sl.size(), f);
                            // nodes / resonances / params
                            std::vector<DecayNode> nodes(nNodes);
                            cudaMemcpy(nodes.data(), d.d_decayNodes, nNodes * sizeof(DecayNode),
                                       cudaMemcpyDeviceToHost);
                            fwrite(nodes.data(), sizeof(DecayNode), nodes.size(), f);
                            std::vector<DeviceResonance> res(nRes);
                            cudaMemcpy(res.data(), d.d_res, nRes * sizeof(DeviceResonance),
                                       cudaMemcpyDeviceToHost);
                            fwrite(res.data(), sizeof(DeviceResonance), res.size(), f);
                            std::vector<double> pars(std::max(1, nParams));
                            if (nParams > 0)
                                cudaMemcpy(pars.data(), d.d_all_params, nParams * sizeof(double),
                                           cudaMemcpyDeviceToHost);
                            fwrite(pars.data(), sizeof(double), nParams, f);
                            std::vector<int> pmap(std::max(1, d.nFree));
                            if (d.nFree > 0)
                                cudaMemcpy(pmap.data(), d.d_param_map, d.nFree * sizeof(int),
                                           cudaMemcpyDeviceToHost);
                            fwrite(pmap.data(), sizeof(int), d.nFree, f);
                            int offs[8] = {0}, cnts[8] = {0};
                            for (int r = 0; r < 8; ++r) { offs[r] = d.res_dF_offset[r]; cnts[r] = d.res_dF_count[r]; }
                            fwrite(offs, sizeof(int), 8, f);
                            fwrite(cnts, sizeof(int), 8, f);
                            std::vector<double> chans(std::max(1, nChannels));
                            if (nChannels > 0 && d.d_all_channels)
                                cudaMemcpy(chans.data(), d.d_all_channels,
                                           nChannels * sizeof(double), cudaMemcpyDeviceToHost);
                            fwrite(chans.data(), sizeof(double), nChannels, f);
                            // slamp [nSigma][nEv][nSL][nPol]（thrust::complex<double>）
                            {
                                size_t ns = (size_t)nSig * nEv * nSL * nPol;
                                std::vector<thrust::complex<double>> slamp(ns);
                                cudaMemcpy(slamp.data(), d.d_slamp_tab,
                                           ns * sizeof(thrust::complex<double>),
                                           cudaMemcpyDeviceToHost);
                                fwrite(slamp.data(), sizeof(thrust::complex<double>), ns, f);
                            }
                            // static / prop6 表（已填好）
                            if (d.d_static) {
                                std::vector<double> st((size_t)nSig * nEv * nSL * 2);
                                cudaMemcpy(st.data(), d.d_static, st.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost);
                                fwrite(st.data(), sizeof(double), st.size(), f);
                            }
                            if (d.d_prop6) {
                                std::vector<double> p6((size_t)std::max(1, nRes) * nSig * nEv * 8);
                                cudaMemcpy(p6.data(), d.d_prop6, p6.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost);
                                fwrite(p6.data(), sizeof(double), p6.size(), f);
                            }
                            if (d.d_kin) {
                                size_t nk = (size_t)nSig * nEv * d.kin_nNodes * 4;
                                std::vector<double> kin(nk);
                                cudaMemcpy(kin.data(), d.d_kin, nk * sizeof(double),
                                           cudaMemcpyDeviceToHost);
                                fwrite(kin.data(), sizeof(double), nk, f);
                            }
                        }
                        fclose(f);
                        fprintf(stderr, "[DUMP-BLOCK] %s  blocks=%d sl_total=%d max_evt=%d\n",
                                dump_path, (int)h_desc.size(), sl_start, max_evt);
                    }
                }
            }
            prof_tick("jit+desc");
            float2* f2a = reinterpret_cast<float2*>(d_amplitudes[gpu]);
            if (dF_float_)
                launchCustom(f2a, static_cast<float2*>(nullptr));
            else if (float_out_)
                launchCustom(f2a, static_cast<ctComplex*>(nullptr));
            else
                launchCustom(d_amplitudes[gpu], static_cast<ctComplex*>(nullptr));
            prof_tick("ad-kernel");
        }

        // 非 AD block（无自由参数）：振幅 A 只依赖四动量，与 θ 无关，
        // 初始化时 computeBlockAmplitudes 已计算，fit 循环中跳过重算（纯浪费）
    }

    // 调试：把当前 A 表落盘（在 kernel 之后，保证读到刚算好的值）
    if (const char* dump = getenv("CTPWA_DUMP_A")) {
        static bool dumped_once = false;
        if (!dumped_once) {
            fprintf(stderr, "[DUMP-A] reached float_out=%d dF_float=%d off_empty=%d\n",
                    (int)float_out_, (int)dF_float_, (int)event_offsets.empty());
        }
        if (!dumped_once && !event_offsets.empty()) {
            dumped_once = true;
            ctpwa::ensure_device(primary_dev);
            const size_t tot = (size_t)event_offsets[primary_dev].back();
            const size_t n = tot * n_polar * (size_t)n_amplitudes;
            std::vector<ctComplex> buf(n);
            if (float_out_ || dF_float_) {
                std::vector<float2> fb(n);
                cudaMemcpy(fb.data(), d_amplitudes[primary_dev], n * sizeof(float2),
                           cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < n; ++i) buf[i] = ctMake(fb[i].x, fb[i].y);
            } else {
                cudaMemcpy(buf.data(), d_amplitudes[primary_dev], n * sizeof(ctComplex),
                           cudaMemcpyDeviceToHost);
            }
            FILE* f = fopen(dump, "wb");
            if (f) {
                long long hdr[3] = {(long long)tot, (long long)n_polar, (long long)n_amplitudes};
                fwrite(hdr, sizeof(long long), 3, f);
                fwrite(buf.data(), sizeof(ctComplex), n, f);
                fclose(f);
                fprintf(stderr, "[DUMP-A] %s  tot=%lld nPol=%lld nAmp=%lld\n",
                        dump, hdr[0], hdr[1], hdr[2]);
            }
        }
    }
    prof_tick("tail");
    // 恢复 primary device
    ctpwa::ensure_device(primary_dev);
    // Phase 2C：本批懒缓存（dF/prop6/kin/static/映射/desc/offset 缓存）已建立，
    // 更新持久缓存峰值（供 FitExecutionPlan runtime_cache 对账）。
    updatePersistentCachePeaks();
}

void AmpCalc::reComputeAmpsValueOnly(std::vector<ctComplex*>& d_amplitudes,
                                     const double* d_params,
                                     int n_amplitudes,
                                     const std::vector<std::vector<int>>& event_offsets,
                                     const std::vector<std::vector<int>>& amp_offsets,
                                     int params_dev,
                                     bool out_float)
{
    if (d_amplitudes.empty()) return;
    const int n_gpu = static_cast<int>(d_amplitudes.size());
    const int dev = params_dev < 0 ? 0 : params_dev;
    if (nFreeResParams() > 0 && !blocks_.empty())
        updateResonanceParametersOnly(d_params, n_gpu, dev);
    // value kernel 读当前 d_all_params（已更新）；不分配/不写 d_dF、不跑 AD kernel。
    for (std::size_t bi = 0; bi < blocks_.size(); ++bi)
        computeBlockAmplitudes(bi, d_amplitudes, event_offsets, amp_offsets,
                               n_amplitudes, out_float);
    ctpwa::ensure_device(dev);
}

// ============================================================
// 共振态参数梯度
// ============================================================

// 辅助：破缺动量 q(m, m1, m2)
__device__ double breakup_momentum(double m, double m1, double m2) {
    double q_sq = (m*m - (m1+m2)*(m1+m2)) * (m*m - (m1-m2)*(m1-m2));
    if (q_sq <= 0.0) return 0.0;
    return sqrt(q_sq) / (2.0 * m);
}

// UH 诊断空跑: 保留 launch/同步形状, 只读 pre-pass S（防止 stage1 计算成本）
CTPWA_KERNEL void uhProbeNoopKernel(const double* __restrict__ d_S_re_full,
                                  const double* __restrict__ d_S_im_full,
                                  double* __restrict__ d_g_out,
                                  int nEvents, int nPolar, int Npr)
{
    const int evt = CTPWA_TID();
    if (evt >= nEvents) return;
    double I = 0.0;
    for (int p = 0; p < nPolar; ++p) {
        double a = d_S_re_full[evt * nPolar + p];
        double b = d_S_im_full[evt * nPolar + p];
        I += a * a + b * b;
    }
    for (int j = 0; j < Npr; ++j)
        if (d_g_out) d_g_out[evt * Npr + j] = I * 1e-30;
}

// T 计算 kernel: T[e,p] = Σ_sl v[site+sl] * slamps[sl, e, p]
// ---------------------------------------------------------------------------
CTPWA_KERNEL void computeEffectiveCouplingKernel(
    ctComplex* d_T,
    const thrust::complex<double>* d_slamps,
    const ctComplex* d_v,
    int nSL, int nTotal,
    int sl_start, int sl_end)  // SL range: only sum over these SL channels
{
    const int idx = CTPWA_TID();
    if (idx >= nTotal) return;

    double re = 0.0, im = 0.0;
    for (int sl = sl_start; sl < sl_end; ++sl) {
        auto sv = d_slamps[sl * nTotal + idx];
        auto vv = d_v[sl];
        re += (double)vv.x * sv.real() - (double)vv.y * sv.imag();
        im += (double)vv.x * sv.imag() + (double)vv.y * sv.real();
    }
    d_T[idx] = ctMake(ctCastFloat(re), ctCastFloat(im));
}

// ---------------------------------------------------------------------------
// CT = dF 存储复数类型（Float 档 float2 / Double 档 double2）; w/v/slamp 恒以
// double(16B) 存储读入，按档位 real 参与运算（Float 档数学为 float）。
template <typename CT>
CTPWA_KERNEL void resonanceGradientKernelRuntime(
    const ctComplex* d_w,
    const thrust::complex<double>* d_slamp_tab,  // [nSigma × nSL×nPol×nEv_total]
    const ctComplex* d_v,
    const CT* d_dF_tab,            // [nSigma × nEv_total×nSL×Nfree]（档位复数）
    const int* d_global_idx,       // [Nfree]
    double* d_grad,
    int nEvents, int nPolar, int nSLComb, double sign,
    int evt_off, int site, int n_events_total,
    int nSigma, const double* d_sign_tab, int Nfree)
{
#if defined(CTPWA_HAS_CUDA)
    __shared__ double shm[kCustomMaxParams];
    for (int j = 0; j < Nfree; ++j) shm[j] = 0.0;
    __syncthreads();
#endif

    const int evt = CTPWA_TID();
    if (evt < nEvents) {
        int global_evt = evt + evt_off;
        double acc[kCustomMaxParams];
        for (int j = 0; j < Nfree; ++j) acc[j] = 0.0;

        size_t slamp_row = (size_t)nSLComb * nPolar * n_events_total;
        size_t dF_row = (size_t)n_events_total * nSLComb * Nfree;

        using R = typename PrecTraits<cpxPrecOf<CT>::value>::real;
        for (int sl_idx = 0; sl_idx < nSLComb; ++sl_idx) {
            ctComplex v_sl = d_v[site + sl_idx];
            R v_r = (R)v_sl.x, v_i = (R)v_sl.y;

            for (int s = 0; s < nSigma; ++s) {
                R sg = (R)((s == 0) ? 1.0 : d_sign_tab[s]);
                const thrust::complex<double>* slam = d_slamp_tab + (size_t)s * slamp_row;
                const CT* dF_s = d_dF_tab + (size_t)s * dF_row;

                R s_re = (R)0.0, s_im = (R)0.0;
                for (int pol = 0; pol < nPolar; ++pol) {
                    ctComplex w_val = d_w[evt * nPolar + pol];
                    R w_r = (R)w_val.x, w_i = (R)w_val.y;
                    int amp_idx = sl_idx * n_events_total * nPolar + global_evt * nPolar + pol;
                    auto sl_amp = slam[amp_idx];
                    R sl_re = (R)sl_amp.real();
                    R sl_im = (R)sl_amp.imag();
                    R T_re = v_r * sl_re - v_i * sl_im;
                    R T_im = v_r * sl_im + v_i * sl_re;
                    s_re += w_r * T_re + w_i * T_im;
                    s_im += w_r * T_im - w_i * T_re;
                }

                // d_dF 由 reComputeAmps 按全局事件索引写入（含 phsp/data/bkg 全段）
                int dF_base = (global_evt * nSLComb + sl_idx) * Nfree;
                for (int j = 0; j < Nfree; ++j) {
                    CT dF = dF_s[dF_base + j];
                    acc[j] += -2.0 * sign * (double)sg
                            * (s_re * (double)dF.x - s_im * (double)dF.y);
                }
            }
        }
#if defined(CTPWA_HAS_CUDA)
        for (int j = 0; j < Nfree; ++j)
            atomicAdd(&shm[j], acc[j]);
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int j = 0; j < Nfree; ++j)
            atomicAdd(&d_grad[d_global_idx[j]], shm[j]);
#else
        // CPU 没有 block 概念：本事件的贡献直接并入全局梯度。
        // ⚠️ 原子累加顺序不定 → 该路径不保证逐位可复现（见 doc §4.2，待改每线程局部）。
        for (int j = 0; j < Nfree; ++j)
            atomicAdd(&d_grad[d_global_idx[j]], acc[j]);
    }
#endif
}

// ---------------------------------------------------------------------------
// θ 交叉导数矩阵（矩阵误差传播）：用已有 A / d_dF / SL 表累加
//   dI_pq/dθ_g = 2·c_pq·Re( conj(dψ_p) ψ_q )，ψ_p = Σ_{i∈p} v_i A_i
// 其中 dψ_p = Σ_{i∈p} v_i dA_i，dA_i = Σ_σ sign·SLamp_i·dF_i。
// 投影到分波后只需 [n_theta][npartials²]，不物化 n_theta·n_amp² 大矩阵。
// 注意：dA 只依赖 d_dF（F 的导数），而 ψ 用实际 A（已含 F）；与
// resonanceGradientKernelRuntime 的 dA=T·dF 口径一致。
// ---------------------------------------------------------------------------
template <typename AT, typename DFT>
CTPWA_KERNEL void thetaCrossDIKernel(
    const AT* d_A, const DFT* d_dF,
    const thrust::complex<double>* d_slamp,
    const double* d_v,                 // [2*n_amp_total] interleaved Re/Im
    const int* d_wave_of_amp,          // [n_amp_total]
    const int* d_wave_offsets,         // [np+1]
    const int* d_global_theta,         // [nFree] local θ → 全局 θ 槽
    const double* d_sign_tab,
    const double* d_weights,           // [n_events_sample] or null
    int event_begin, int n_events_sample, int n_events_total,
    int amp_ev0_offset, int n_amp_total, int n_polar, int np,
    int site, int nSL, int nSigma, int nFree,
    int theta_start, int theta_count,
    int n_global_theta,
    double* d_out_dI)                  // [n_global_theta][np*np], accumulate
{
    const long long total =
        (long long)n_events_sample * (long long)theta_count * (long long)np;
    const long long wid = (long long)CTPWA_TID();
    if (wid >= total) return;
    const int ev_local = (int)(wid % n_events_sample);
    const long long tmp = wid / n_events_sample;
    const int tloc = (int)(tmp % theta_count);
    const int p = (int)(tmp / theta_count);
    const int jloc = theta_start + tloc;
    if (jloc < 0 || jloc >= nFree) return;
    const int g = d_global_theta[jloc];
    if (g < 0 || g >= n_global_theta) return;
    bool has_p = false;
    for (int i = 0; i < nSL; ++i)
        if (d_wave_of_amp[site + i] == p) { has_p = true; break; }
    if (!has_p) return;
    const int ev = event_begin + ev_local;
    if (ev < 0 || ev >= n_events_total) return;
    const double wgt = d_weights ? d_weights[ev_local] : 1.0;
    if (wgt == 0.0) return;

    const AT* A_ev = d_A + (size_t)amp_ev0_offset
                   + (size_t)ev_local * (size_t)n_amp_total * (size_t)n_polar;
    const size_t slamp_row = (size_t)nSL * (size_t)n_polar * (size_t)n_events_total;
    const size_t dF_sigma_stride =
        (size_t)n_events_total * (size_t)nSL * (size_t)nFree;

    for (int q = 0; q < np; ++q) {
        double acc_q = 0.0;
        for (int pol = 0; pol < n_polar; ++pol) {
            // dψ_p（当前偏极化/事件）
            double dpsi_re = 0.0, dpsi_im = 0.0;
            for (int s = 0; s < nSigma; ++s) {
                const double sg = (s == 0 || !d_sign_tab) ? 1.0 : d_sign_tab[s];
                const DFT* dF_s = d_dF + (size_t)s * dF_sigma_stride;
                const thrust::complex<double>* slam =
                    d_slamp + (size_t)s * slamp_row;
                for (int i = 0; i < nSL; ++i) {
                    const int col = site + i;
                    if (d_wave_of_amp[col] != p) continue;
                    const DFT dFv = dF_s[((size_t)ev * nSL + i) * nFree + jloc];
                    const double dF_re = (double)dFv.x;
                    const double dF_im = (double)dFv.y;
                    const auto sl = slam[(size_t)i * n_polar * n_events_total +
                                         (size_t)ev * n_polar + pol];
                    const double sl_re = sl.real();
                    const double sl_im = sl.imag();
                    const double dA_re = sg * (sl_re * dF_re - sl_im * dF_im);
                    const double dA_im = sg * (sl_re * dF_im + sl_im * dF_re);
                    const double v_re = d_v[2 * (size_t)col];
                    const double v_im = d_v[2 * (size_t)col + 1];
                    dpsi_re += v_re * dA_re - v_im * dA_im;
                    dpsi_im += v_re * dA_im + v_im * dA_re;
                }
            }
            // ψ_q（当前偏极化/事件）：实际 A 已含 F 与置换符号
            double psi_re = 0.0, psi_im = 0.0;
            for (int c = d_wave_offsets[q]; c < d_wave_offsets[q + 1]; ++c) {
                const AT av = A_ev[(size_t)pol * n_amp_total + c];
                const double a_re = (double)av.x;
                const double a_im = (double)av.y;
                const double v_re = d_v[2 * (size_t)c];
                const double v_im = d_v[2 * (size_t)c + 1];
                psi_re += v_re * a_re - v_im * a_im;
                psi_im += v_re * a_im + v_im * a_re;
            }
            acc_q += dpsi_re * psi_re + dpsi_im * psi_im;
        }
        const double c_fac = (p == q) ? 1.0 : 2.0;
        atomicAdd(&d_out_dI[((size_t)g * np + p) * np + q],
                  wgt * 2.0 * c_fac * acc_q);
    }
}

void AmpCalc::accumulateThetaDerivativeMatricesOnGpu(
    int gpu,
    const ctComplex* d_A,
    int event_begin,
    int n_events_sample,
    int amp_ev0_offset,
    int n_amp_total,
    int n_polar,
    const double* d_weights,
    const std::vector<int>& n_slvectors,
    const std::vector<std::complex<double>>& v_host,
    int n_global_theta,
    std::vector<double>& out_dI)
{
    if (blocks_.empty() || n_global_theta <= 0 || n_events_sample <= 0 ||
        n_amp_total <= 0 || n_polar <= 0)
        return;
    const int np = (int)n_slvectors.size();
    if (np <= 0 || (int)v_host.size() != n_amp_total) {
        throw std::runtime_error(
            "AmpCalc::accumulateThetaDerivativeMatricesOnGpu: invalid shape");
    }
    const size_t nI = (size_t)n_global_theta * (size_t)np * (size_t)np;
    if (out_dI.size() < nI) out_dI.resize(nI, 0.0);

    std::vector<int> h_wave_of_amp;
    h_wave_of_amp.reserve(n_amp_total);
    std::vector<int> h_wave_offsets(np + 1, 0);
    for (int p = 0; p < np; ++p) {
        h_wave_offsets[p] = (int)h_wave_of_amp.size();
        for (int k = 0; k < n_slvectors[p]; ++k)
            h_wave_of_amp.push_back(p);
    }
    h_wave_offsets[np] = (int)h_wave_of_amp.size();
    if ((int)h_wave_of_amp.size() != n_amp_total) {
        throw std::runtime_error(
            "AmpCalc::accumulateThetaDerivativeMatricesOnGpu: n_slvectors sum != n_amp");
    }

    ctpwa::ensure_device(gpu);
    ctpwa::DevBuffer<double> d_v(gpu, (size_t)2 * n_amp_total);
    ctpwa::DevBuffer<int> d_wave(gpu, (size_t)n_amp_total);
    ctpwa::DevBuffer<int> d_woff(gpu, (size_t)np + 1);
    ctpwa::DevBuffer<double> d_out(gpu, nI);
    if (!d_v || !d_wave || !d_woff || !d_out)
        throw std::runtime_error(
            "AmpCalc::accumulateThetaDerivativeMatricesOnGpu: device alloc failed");
    std::vector<double> h_v((size_t)2 * n_amp_total);
    for (int a = 0; a < n_amp_total; ++a) {
        h_v[2 * (size_t)a] = v_host[(size_t)a].real();
        h_v[2 * (size_t)a + 1] = v_host[(size_t)a].imag();
    }
    cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * sizeof(double),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_wave.data(), h_wave_of_amp.data(),
               h_wave_of_amp.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_woff.data(), h_wave_offsets.data(),
               h_wave_offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_out.data(), 0, nI * sizeof(double));

    int max_nfree = 0;
    for (const auto& b : blocks_) max_nfree = std::max(max_nfree, b.nFree);
    ctpwa::DevBuffer<int> d_gt(gpu, (size_t)std::max(1, max_nfree));
    if (!d_gt)
        throw std::runtime_error(
            "AmpCalc::accumulateThetaDerivativeMatricesOnGpu: mapping alloc failed");

    auto launch_block = [&](const ResBlock& block,
                            const std::vector<int>& mapping) {
        if (block.nFree <= 0 || (int)mapping.size() < block.nFree ||
            block.d_dF.empty() || gpu >= (int)block.d_dF.size() ||
            !block.d_dF[gpu].data())
            return;
        auto& cas = cas_list_[block.cas_idx];
        const int nEv = (int)cas->getNEventsVec()[gpu];
        if (nEv <= 0) return;
        const int ev_begin = event_begin;
        int n_ev = std::min(n_events_sample, nEv - ev_begin);
        if (n_ev <= 0) return;
        const thrust::complex<double>* d_slam = cas->getSLAmpsTab(gpu);
        if (d_slam == nullptr) return;
        const double* d_sign = cas->getSignsTab(gpu);
        const int nSL = (int)cas->getNSLCombs();
        const int nSigma = cas->getNSigma();
        const int site = block.site;
        const int nFree = block.nFree;
        if (site < 0 || site + nSL > n_amp_total) return;
        if ((long long)n_ev * (long long)np > 2147483647LL) return;
        const int max_chunk = (int)std::min<long long>(
            nFree,
            std::max<long long>(1LL, 2147483647LL /
                std::max<long long>(1LL, (long long)n_ev * (long long)np)));
        cudaMemcpy(d_gt.data(), mapping.data(),
                   (size_t)nFree * sizeof(int), cudaMemcpyHostToDevice);
        for (int t0 = 0; t0 < nFree; t0 += max_chunk) {
            const int tc = std::min(nFree - t0, max_chunk);
            const long long total =
                (long long)n_ev * (long long)tc * (long long)np;
            const int grid = (int)((total + 255) / 256);
            auto dispatch = [&](auto* a_tag, auto* df_tag) {
                using AT = std::remove_pointer_t<decltype(a_tag)>;
                using DFT = std::remove_pointer_t<decltype(df_tag)>;
                CTPWA_LAUNCH_P((&thetaCrossDIKernel<AT, DFT>), grid, 256, 0,
                    reinterpret_cast<const AT*>(d_A),
                    reinterpret_cast<const DFT*>(block.d_dF[gpu].data()),
                    d_slam, d_v.data(), d_wave.data(), d_woff.data(),
                    d_gt.data(), d_sign, d_weights,
                    ev_begin, n_ev, nEv, amp_ev0_offset, n_amp_total,
                    n_polar, np, site, nSL, nSigma, nFree,
                    t0, tc, n_global_theta, d_out.data());
            };
            // 运行期精度档位：A 按 float_out_ 存，dF 按 dF_float_ 存。
            if (float_out_) {
                if (dF_float_) dispatch((float2*)nullptr, (float2*)nullptr);
                else dispatch((float2*)nullptr, (ctComplex*)nullptr);
            } else {
                if (dF_float_) dispatch((ctComplex*)nullptr, (float2*)nullptr);
                else dispatch((ctComplex*)nullptr, (ctComplex*)nullptr);
            }
        }
    };

    // 主块（跳过 conjugate 成员块；它们用 owner 的全局槽映射单独处理）
    std::set<int> cj_set;
    for (const auto& kv : conjugate_broadcast_) cj_set.insert(kv.first.first);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        auto& b = blocks_[bi];
        if (b.nFree == 0 || cj_set.count((int)bi)) continue;
        launch_block(b, b.free_global_idx);
    }
    for (const auto& kv : conjugate_broadcast_) {
        auto& cj = blocks_[kv.first.first];
        auto& ow = blocks_[kv.second.first];
        if (ow.nFree == 0 || cj.nFree <= 0) continue;
        launch_block(cj, ow.free_global_idx);
    }

    cudaDeviceSynchronize();
    std::vector<double> tmp(nI, 0.0);
    cudaMemcpy(tmp.data(), d_out.data(), nI * sizeof(double),
               cudaMemcpyDeviceToHost);
    for (size_t k = 0; k < nI; ++k) out_dI[k] += tmp[k];
}

// ---------------------------------------------------------------------------
// AmpCalc::computeEffectiveCoupling
// ---------------------------------------------------------------------------
void AmpCalc::computeEffectiveCoupling(const ctComplex* d_v, int n_amplitudes)
{
    if (cas_list_.empty() || blocks_.empty()) return;
    // 仅在当前设备上计算 T（调用者负责 per-GPU 循环）
    int gpu = 0; cudaGetDevice(&gpu);

    constexpr int kBlockSize = 256;

    // 仅含自由参数的块需要 T（共振梯度消费）；固定块不重算且其 slamp 已被
    // releaseStaticCasData 释放，不能读
    for (auto& block : blocks_) {
        if (block.nFree == 0) continue;
        auto& cas = cas_list_[block.cas_idx];
        int nSL = static_cast<int>(cas->getNSLCombs());
        int nEv  = static_cast<int>(cas->getNEventsVec()[gpu]);
        int nPol = static_cast<int>(cas->getNPolarizations());
        int nTotal = nEv * nPol;

        if (!block.d_T[gpu]) {
            block.d_T[gpu].allocate(gpu, nTotal);
        }

        int grid = (nTotal + kBlockSize - 1) / kBlockSize;
        CTPWA_LAUNCH(computeEffectiveCouplingKernel, grid, kBlockSize, 0, 
            block.d_T[gpu].data(), cas->getSLAmps(gpu),
            d_v + block.site, nSL, nTotal, 0, nSL);
        // 无 sync：同 stream 隐式顺序；调用方负责最终同步
    }
    // Phase 2C：d_T 懒分配完成，更新持久缓存峰值。
    updatePersistentCachePeaks();
}

// 小 kernel：双精度数组累加 y[i] += alpha * x[i]
CTPWA_KERNEL void daxpy_kernel(double* y, const double* x, double alpha, int n) {
    const int i = CTPWA_TID();
    if (i < n) y[i] += alpha * x[i];
}

// 计算 w[e,p] = sign * S[e,p] / I[e]（用于梯度计算：g = A^H * w）
CTPWA_KERNEL void computeGradWeightKernel(
    ctComplex* d_w, const ctComplex* d_S, double* d_I,
    int nEv, int nPol, double sign)
{
    const int e = CTPWA_TID();
    if (e >= nEv) return;
    double I_val = 0.0;
    for (int p = 0; p < nPol; ++p) {
        ctComplex s = d_S[e * nPol + p];
        I_val += (double)s.x * s.x + (double)s.y * s.y;
    }
    d_I[e] = I_val;
    double inv_I = I_val > 1e-30 ? sign / I_val : 0.0;
    for (int p = 0; p < nPol; ++p) {
        ctComplex s = d_S[e * nPol + p];
        d_w[e * nPol + p] = ctMake((float)(inv_I * s.x), (float)(inv_I * s.y));  // sign * S/I
    }
}

// 对 bkg 事件乘上权重
CTPWA_KERNEL void applyBkgWeightsKernel(
    ctComplex* d_w, const double* d_weights, int nEv, int nPol)
{
    const int e = CTPWA_TID();
    if (e >= nEv) return;
    double wgt = d_weights ? d_weights[e] : 1.0;
    for (int p = 0; p < nPol; ++p) {
        int idx = e * nPol + p;
        d_w[idx].x *= ctCastFloat(wgt);
        d_w[idx].y *= ctCastFloat(wgt);
    }
}

// ---------------------------------------------------------------------------
// AmpCalc::computeResonanceGradient
// ---------------------------------------------------------------------------
void AmpCalc::computeResonanceGradient(
    int primary_dev,
    const std::vector<ctComplex*>& d_w,
    const std::vector<int>& n_events,
    double* d_grad_res,
    double sign,
    const std::vector<int>& t_offset,
    const std::vector<ctComplex*>& d_v_per_gpu)
{
    int n_gpu = static_cast<int>(d_w.size());
    int n_free = nFreeResParams();
    if (n_free == 0 || blocks_.empty()) return;
    if (primary_dev < 0) primary_dev = 0;   // CPU 张量的 index() 是 -1，设备号归一化
    // k≤cap：持久 per-GPU 映射数组按 cap 管理（d_global_idx_ 等只增不缩）。
    int n_gpu_cap = n_gpu;
    for (const auto& b : blocks_)
        n_gpu_cap = std::max(n_gpu_cap, static_cast<int>(b.d_resonances.size()));
    for (const auto& c : cas_list_)
        n_gpu_cap = std::max(n_gpu_cap, c->nGpuTables());
    bool has_offset = (t_offset.size() == d_w.size());
    bool has_dv = (d_v_per_gpu.size() == d_w.size());
    // primary_dev 由调用方显式传入（P0）：这里**不能** cudaGetDevice ——
    // torch 的 .to()/多 GPU 循环会把它切走，d_grad_res 就会落在错卡上。

    constexpr int kBlockSize = 256;

    // 每 GPU 的临时梯度 buffer：持久化懒分配，每次清零（避免每次 malloc/free 隐含同步）
    if (d_grad_per_gpu_.size() != (size_t)n_gpu)
        d_grad_per_gpu_.resize(n_gpu);
    d_grad_per_gpu_.allocate_each((size_t)n_free);
    for (int gpu = 0; gpu < n_gpu; ++gpu) {
        ctpwa::ensure_device(gpu);
        cudaMemset(d_grad_per_gpu_[gpu], 0, n_free * sizeof(double));
    }

    // 启动梯度 kernel 的公共 lambda（每 block 一份）
    auto launch_block = [&](const ResBlock& block, const std::vector<int>& global_idx) {
        if (block.nFree == 0) return;
        auto& cas = cas_list_[block.cas_idx];
        int Nlocal = block.nFree;
        int nSL = static_cast<int>(cas->getNSLCombs());

        for (int gpu = 0; gpu < n_gpu; ++gpu) {
            ctpwa::ensure_device(gpu);
            int nEv = n_events[gpu];
            if (nEv == 0) continue;
            int nPol = static_cast<int>(cas->getNPolarizations());
            int grid = (nEv + kBlockSize - 1) / kBlockSize;
            int evt_off = has_offset ? t_offset[gpu] : 0;
            int n_events_total = static_cast<int>(cas->getNEventsVec()[gpu]);
            const ctComplex* d_v_gpu = has_dv ? d_v_per_gpu[gpu] : nullptr;

            // free_global_idx 固定 → 持久化懒分配（conjugate 复用 owner 的指针）
            if (!block.d_global_idx_.size()) {
                // 从 owner 复制（reComputeAmps 已填充 host 侧 free_global_idx）
                if (block.free_global_idx.empty() && !global_idx.empty()) {
                    const_cast<ResBlock&>(block).free_global_idx = global_idx;
                }
                const_cast<ResBlock&>(block).d_global_idx_.assign(n_gpu_cap, nullptr);
            } else if (block.d_global_idx_.size() < (std::size_t)n_gpu_cap) {
                const_cast<ResBlock&>(block).d_global_idx_.resize(n_gpu_cap, nullptr);
            }
            int* d_global_idx = block.d_global_idx_[gpu];
            if (!d_global_idx) {
                const std::size_t gi_bytes = std::max(1, Nlocal) * sizeof(int);
                cudaMalloc(&d_global_idx, gi_bytes);
                cudaMemcpy(d_global_idx, block.free_global_idx.data(),
                           Nlocal * sizeof(int), cudaMemcpyHostToDevice);
                const_cast<ResBlock&>(block).d_global_idx_[gpu] = d_global_idx;
                auto& bvec = const_cast<ResBlock&>(block).d_global_idx_bytes_;
                if (bvec.size() < (std::size_t)n_gpu_cap) bvec.resize(n_gpu_cap, 0);
                bvec[gpu] = gi_bytes;
            }

            int nSigma = cas->getNSigma();
            const double* d_sign_tab = cas->getSignsTab(gpu);
            // P4 统一：所有 block 的 d_dF 由 computeCustomAmpsKernel（符号微分 aux）
            // 写入 [nSigma × nEv×nSL×Nfree] 布局，梯度统一走运行时 Nfree kernel
            // dF 存储随档位（dF_float_ 仅 Float 档 → float2），kernel 双实例分发
            if (dF_float_) {
                CTPWA_LAUNCH(resonanceGradientKernelRuntime<float2>, grid, kBlockSize, 0, 
                    d_w[gpu], cas->getSLAmpsTab(gpu), d_v_gpu,
                    reinterpret_cast<const float2*>(block.d_dF[gpu].data()),
                    d_global_idx, d_grad_per_gpu_[gpu],
                    nEv, nPol, nSL, sign, evt_off, block.site, n_events_total,
                    cas->getNSigma(), d_sign_tab, Nlocal);
            } else {
                CTPWA_LAUNCH(resonanceGradientKernelRuntime<ctComplex>, grid, kBlockSize, 0, 
                    d_w[gpu], cas->getSLAmpsTab(gpu), d_v_gpu,
                    reinterpret_cast<const ctComplex*>(block.d_dF[gpu].data()),
                    d_global_idx, d_grad_per_gpu_[gpu],
                    nEv, nPol, nSL, sign, evt_off, block.site, n_events_total,
                    cas->getNSigma(), d_sign_tab, Nlocal);
            }
        }
    };

    // 主块：自由参数信息在 block.free_global_idx（addBlock 记录）。
    // conjugate 块跳过——它们在下面的 conjugate_broadcast_ 循环中处理
    // （否则贡献会被算两次：主循环 + conjugate 循环）
    std::set<int> cj_block_set;
    for (const auto& [cj_key, ow_key] : conjugate_broadcast_)
        cj_block_set.insert(cj_key.first);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        auto& block = blocks_[bi];
        if (block.nFree == 0) continue;
        if (cj_block_set.count((int)bi)) continue;
        launch_block(block, block.free_global_idx);
    }

    // conjugate 块：用 cj_block 的 d_dF（参数已广播）+ owner 的全局索引
    for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
        auto& cj_block = blocks_[cj_key.first];
        auto& ow_block = blocks_[owner_key.first];
        if (ow_block.nFree == 0) continue;
        if (!cj_block.d_dF[0]) continue;  // 该块从未 AD 计算（无事件）
        launch_block(cj_block, ow_block.free_global_idx);
    }

    // 将各 GPU 结果累加到 d_grad_res（在 primary_dev 上）。reduce_sum_to 内部
    // 用一块惰性复用 buffer 做 P2P→daxpy，不再每张副卡做 D2H/H2D 往返。
    d_grad_per_gpu_.reduce_sum_to(primary_dev, d_grad_res, (size_t)n_free);
    ctpwa::ensure_device(primary_dev);
    cudaDeviceSynchronize();
    // Phase 2C：d_grad_per_gpu_/d_global_idx_ 懒分配完成，更新持久缓存峰值。
    updatePersistentCachePeaks();
}

void AmpCalc::computeUnifiedHessian(
    int primary_dev,
    const std::vector<int>& n_events,
    double* d_hess, int hess_ld,
    const std::vector<int>& t_offset,
    double default_weight,
    const std::vector<ctComplex*>& d_v_per_gpu,
    const std::vector<ctComplex*>& d_amp_per_gpu,
    int n_amp_total,
    const std::vector<double*>& d_event_weights,
    double* d_phsp_I,
    double* d_phsp_grad,
    double* d_phsp_hessA,
    double* d_mixed_out,
    double* d_phsp_mixed_sum,
    double* d_phsp_mixed_t3,
    int chunk_events,
    std::vector<std::size_t>* transient_peak)
{
    int n_gpu = static_cast<int>(n_events.size());
    int n_free = nFreeResParams();
    if (n_free == 0 || blocks_.empty()) return;
    if (primary_dev < 0) primary_dev = 0;   // CPU 张量的 index() 是 -1，设备号归一化
    int n_gpu_cap = n_gpu;
    for (const auto& b : blocks_)
        n_gpu_cap = std::max(n_gpu_cap, static_cast<int>(b.d_resonances.size()));
    for (const auto& c : cas_list_)
        n_gpu_cap = std::max(n_gpu_cap, c->nGpuTables());
    bool has_offset = (t_offset.size() == (size_t)n_gpu);
    constexpr int kBlockSize = 256;

    // Phase 2C 复审加固：θ-Hessian 事件窗口来自冻结策略（applyExecutionPolicy 保存
    // 的 policy_.hessian_unified_chunk_events）或调用方显式参数；不再读 CTPWA_UH_CHUNK。
    const int kUhDefault = 150000;
    int kUhChunk = (chunk_events > 0) ? chunk_events
                                      : policy_.hessian_unified_chunk_events;
    if (kUhChunk <= 0) kUhChunk = kUhDefault;

    // 本函数内部瞬态峰值（per GPU；不含调用方基座/工作区，由 FullHessian 叠加）。
    std::vector<std::size_t> local_peak(static_cast<std::size_t>(std::max(0, n_gpu)), 0);

    bool hprof = getenv("CTPWA_PROF") != nullptr;
    auto uhT0 = std::chrono::high_resolution_clock::now();

    // primary_dev 由调用方显式传入（P0），理由同 computeResonanceGradient。
    int hess_sz = hess_ld * hess_ld;

    // Temp buffer info per block (stored for stage 2 cross-block)
    struct BlockTemp {
        double* d_g = nullptr;
        double* d_dS_re = nullptr;
        double* d_dS_im = nullptr;
        double* d_dF_re = nullptr;
        double* d_dF_im = nullptr;
        int* d_gidx = nullptr;
        int* d_res_off = nullptr;   // [Nres] 每共振态自由位置区间起始（Hessian 内核）
        int* d_res_cnt = nullptr;   // [Nres] 每共振态自由位置数
        int NT;
        int nEv;
    };
    std::vector<std::vector<BlockTemp>> temps_per_gpu(n_gpu);

    // ===== Stage 1-4: per-GPU, with local output buffers for remote GPUs =====
    for (int gpu = 0; gpu < n_gpu; ++gpu) {
        ctpwa::ensure_device(gpu);
        int nEv = n_events[gpu];
        if (nEv <= 0) continue;
        int evt_off = has_offset ? t_offset[gpu] : 0;
        const double* d_w = (gpu < (int)d_event_weights.size()) ? d_event_weights[gpu] : nullptr;
        const ctComplex* d_v = d_v_per_gpu[gpu];
        const ctComplex* d_amp = d_amp_per_gpu[gpu];

        // --- For remote GPUs, allocate local copies of global output buffers ---
        bool is_remote = (gpu != primary_dev);
        double* d_hess_g = d_hess;
        double* d_phA_g = d_phsp_hessA;
        double* d_pg_g = d_phsp_grad;
        double* d_pI_g = d_phsp_I;
        double* d_mix_g = d_mixed_out;
        double* d_msum_g = d_phsp_mixed_sum;
        double* d_t3_g = d_phsp_mixed_t3;
        // remote 本地输出缓冲字节（整段 UH 调用期间存活；计入该卡瞬态峰值）。
        std::size_t remote_out_bytes = 0;
        if (is_remote) {
            cudaMalloc(&d_hess_g, hess_sz * sizeof(double));
            cudaMemset(d_hess_g, 0, hess_sz * sizeof(double));
            remote_out_bytes += (std::size_t)hess_sz * sizeof(double);
            if (d_phsp_hessA) {
                cudaMalloc(&d_phA_g, hess_sz * sizeof(double));
                cudaMemset(d_phA_g, 0, hess_sz * sizeof(double));
                cudaMalloc(&d_pg_g, n_free * sizeof(double));
                cudaMemset(d_pg_g, 0, n_free * sizeof(double));
                cudaMalloc(&d_pI_g, sizeof(double));
                cudaMemset(d_pI_g, 0, sizeof(double));
                remote_out_bytes += (std::size_t)hess_sz * sizeof(double) +
                                    (std::size_t)n_free * sizeof(double) +
                                    sizeof(double);
            }
            if (d_mixed_out) {
                int mix_sz = 2 * n_amp_total * n_free;
                cudaMalloc(&d_mix_g, mix_sz * sizeof(double));
                cudaMemset(d_mix_g, 0, mix_sz * sizeof(double));
                remote_out_bytes += (std::size_t)mix_sz * sizeof(double);
            }
            if (d_phsp_mixed_sum) {
                int mix_sz = 2 * n_amp_total * n_free;
                cudaMalloc(&d_msum_g, mix_sz * sizeof(double));
                cudaMemset(d_msum_g, 0, mix_sz * sizeof(double));
                remote_out_bytes += (std::size_t)mix_sz * sizeof(double);
            }
            if (d_phsp_mixed_t3) {
                cudaMalloc(&d_t3_g, 2 * n_amp_total * sizeof(double));
                cudaMemset(d_t3_g, 0, 2 * n_amp_total * sizeof(double));
                remote_out_bytes += 2 * (std::size_t)n_amp_total * sizeof(double);
            }
        }

        // ===== 事件窗口循环（临时缓冲峰值按窗口大小；输出 atomicAdd 跨窗口累加）=====
        // 每个窗口 [c0, c0+nch) 独立跑 pre-pass + stage1-4：kernel 全部带 evt_offset
        //（momenta/slamp 全局绝对索引）且临时缓冲按 nch 分配 → 峰值 O(窗口) 而非 O(nEv)。
        // 与全量一次数学等价（hess/phsp/mixed/t3 输出均为 atomicAdd 或主缓冲+=）。
        auto& cas0 = cas_list_[blocks_[0].cas_idx];
        int nPol = static_cast<int>(cas0->getNPolarizations());

        // Phase 2C 复审加固：窗口/块级瞬态峰值跟踪（每 GPU；与 FullHessian 基座
        // 在调用方叠加）。remote_out_bytes 为 remote 整段存活的本地输出缓冲。
        std::size_t gpu_window_peak = 0;
        for (int c0 = 0; c0 < nEv; c0 += kUhChunk) {
            auto w_t0 = hprof ? std::chrono::high_resolution_clock::now()
                              : std::chrono::high_resolution_clock::now();
            int nch = std::min(kUhChunk, nEv - c0);
            int evt_off_c = evt_off + c0;             // 全局绝对事件起点
            // 权重数组按段内事件索引 → 窗口起点偏移 c0（nullptr 原样）
            const double* d_w_c = d_w ? d_w + c0 : nullptr;
            std::size_t window_upcast_bytes = 0;
            // float_amps_: A 驻留 float2。hessian kernel 保持 double（读 d_amp 为
            // double2 语义）→ 本窗口先把 float2 A 段上转成 double 临时（峰值=窗口），
            // kernel 零改动、数值与 double 逐位一致。double 模式直接用原 A。
            const ctComplex* d_amp_c;
            ctComplex* d_amp_dbl = nullptr;
            if (float_out_ && !ctIsFloatComplex) {
                const float2* srcF = reinterpret_cast<const float2*>(d_amp)
                    + (size_t)evt_off_c * nPol * n_amp_total;
                cudaMalloc(&d_amp_dbl, (size_t)nch * nPol * n_amp_total * sizeof(cuDoubleComplex));
                window_upcast_bytes =
                    (std::size_t)nch * (std::size_t)nPol *
                    (std::size_t)n_amp_total * sizeof(cuDoubleComplex);
                int gUp = (int)(((size_t)nch * nPol * n_amp_total + 255) / 256);
                CTPWA_LAUNCH(castF2ToDouble2Kernel, gUp, 256, 0, 
                    srcF, reinterpret_cast<cuDoubleComplex*>(d_amp_dbl),
                    (int)((size_t)nch * nPol * n_amp_total));
                d_amp_c = d_amp_dbl;
            } else {
                d_amp_c = d_amp + (size_t)evt_off_c * nPol * n_amp_total;
            }

        // Pre-pass: compute full S[p] = Σ_a v[a]·amp[a,e,p] and I[e] from raw amplitudes
        double *d_S_re, *d_S_im, *d_I_full;
        cudaMalloc(&d_S_re, nch*nPol*sizeof(double));
        cudaMalloc(&d_S_im, nch*nPol*sizeof(double));
        cudaMalloc(&d_I_full, nch*sizeof(double));
        // S/I 窗口缓冲：d_S_re + d_S_im + d_I_full = nch*(2*nPol+1)*8B（计划 si 项）。
        const std::size_t window_si_bytes =
            (std::size_t)nch * (2 * (std::size_t)nPol + 1) * sizeof(double);
        // 本窗口内全部 block 临时缓冲之和（d_g/d_dS/d_dF/gidx/res_off/res_cnt）。
        std::size_t window_block_bytes = 0;
        {
            int grid = (nch + kBlockSize - 1) / kBlockSize;
            double *t3_re = nullptr, *t3_im = nullptr;
            if (d_t3_g) {
                t3_re = d_t3_g;
                t3_im = d_t3_g + n_amp_total;
            }
            CTPWA_LAUNCH_SEQ(computeSfromAmpsKernel, grid, kBlockSize, 0, 
                d_S_re, d_S_im, d_I_full,
                d_amp_c,
                d_v, nch, nPol, n_amp_total,
                t3_re, t3_im);
            cudaDeviceSynchronize();
        }

        auto w_t1 = hprof ? std::chrono::high_resolution_clock::now()
                          : std::chrono::high_resolution_clock::now();  // cast+prepass 完
        temps_per_gpu[gpu].resize(blocks_.size());

        bool first_free_block = true;  // 每窗口重置：phsp_I 需每个窗口的 I 都累加一次

        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            auto& blk = blocks_[bi];
            auto& cas = cas_list_[blk.cas_idx];
            int Nres = blk.resonance_count;
            if (Nres < 1 || Nres > 4) continue;

            int nSL = static_cast<int>(cas->getNSLCombs());
            int nPol = static_cast<int>(cas->getNPolarizations());
            int dsz = cas->getDecayChainSize();

            // 检查是否为 conjugate 块（trans 约束与 owner 块共享参数；
            // slot 位于 owner；res_dF 区间以 owner 的为准）
            bool is_conjugate = false;
            int ow_bi = -1;
            for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
                if (cj_key.first == (int)bi) {
                    is_conjugate = true;
                    ow_bi = owner_key.first;
                    break;
                }
            }

            // Custom 模型（参数数运行时）→ 标量 Hessian kernel，无模板上限
            bool is_custom_block = !h_templates_[bi].empty() &&
                h_templates_[bi][0].type == ResModelType::Custom;
            // 内置模型有符号微分 aux → 走标量路径（P4 统一，含多共振态）
            bool has_sym_aux = !h_templates_[bi].empty();
            for (const auto& t : h_templates_[bi]) {
                if (t.aux_size <= 0) { has_sym_aux = false; break; }
            }

            // 自由参数数：标量路径 = Σ_r res_dF_count_[r]（多共振态；conjugate
            // 块用 owner 的区间，与 d_param_map/global_idx 布局一致）；模板路径
            // 沿用 res 0 语义
            int Npr = 0;
            if (is_custom_block || has_sym_aux) {
                const auto& cnt_src = (is_conjugate && ow_bi >= 0)
                    ? blocks_[ow_bi].res_dF_count_ : blk.res_dF_count_;
                for (int r = 0; r < Nres && r < (int)cnt_src.size(); ++r)
                    Npr += (int)cnt_src[r];
                if (Npr > kCustomMaxHessianParams)
                    throw std::runtime_error("Hessian path supports at most 16 free params (Custom F/dF cap is 32)");
                if (Npr == 0) {
                    // 无自由参数（conjugate 块的 Npr 已覆盖为 owner 的值，
                    // 仍为 0 说明 owner 也无参数）→ 全量事件扫描纯浪费
                    // （唯一输出 phsp I 与块无关，同 d_S 任何块算都相同，
                    // 移交给后续 first_free_block）。stage 2-4 用 bt.d_g==nullptr 跳过。
                    continue;
                }
                // 仍需要 temp buffer（stage 2 交叉项）— 下方统一分配
            } else {
                Npr = (int)blk.res_dF_count_[0];
                if (Npr < 1 || Npr > 3) continue;
            }

            int NT = (is_custom_block || has_sym_aux) ? Npr : Npr * Nres;

            // 每共振态自由位置区间（Hessian 内核 + global_idx 切片共用）
            std::vector<int> res_off_h(Nres, 0), res_cnt_h(Nres, 0);
            if (is_custom_block || has_sym_aux) {
                const auto& off_src = (is_conjugate && ow_bi >= 0)
                    ? blocks_[ow_bi].res_dF_offset_ : blk.res_dF_offset_;
                const auto& cnt_src = (is_conjugate && ow_bi >= 0)
                    ? blocks_[ow_bi].res_dF_count_ : blk.res_dF_count_;
                for (int r = 0; r < Nres && r < 8; ++r) {
                    res_off_h[r] = (r < (int)off_src.size()) ? (int)off_src[r] : 0;
                    res_cnt_h[r] = (r < (int)cnt_src.size()) ? (int)cnt_src[r] : 0;
                }
            }

            // 构建全局索引映射（conjugate 块映射到 owner 的 slot 索引）
            std::vector<int> global_idx(NT, -1);
            for (int r = 0; r < Nres; ++r) {
                int target_bi = is_conjugate ? ow_bi : (int)bi;
                int target_ri = r;
                if (is_conjugate) {
                    for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
                        if (cj_key.first == (int)bi && cj_key.second == r) {
                            target_ri = owner_key.second;
                            break;
                        }
                    }
                }
                int off = (is_custom_block || has_sym_aux) ? res_off_h[r] : r * Npr;
                int count = 0;
                for (int s = 0; s < n_free; ++s) {
                    if (slots_[s].block_idx == target_bi && slots_[s].res_idx == target_ri) {
                        if (off + count < NT) { global_idx[off + count] = s; ++count; }
                    }
                }
                // var_equal ghost 成员 → owner 全局槽（二阶导数归属 owner）
                for (const auto& g : var_equal_ghosts_) {
                    if (g.member_block == target_bi && g.member_res == target_ri
                        && off + count < NT) {
                        global_idx[off + count] = g.owner_global;
                        ++count;
                    }
                }
            }

            // Allocate temp buffers for this block
            auto& bt = temps_per_gpu[gpu][bi];
            bt.NT = NT;
            bt.nEv = nch;
            cudaMalloc(&bt.d_g, nch * NT * sizeof(double));
            cudaMalloc(&bt.d_dS_re, nch * NT * nPol * sizeof(double));
            cudaMalloc(&bt.d_dS_im, nch * NT * nPol * sizeof(double));
            // dF 按 σ 行存储（全同粒子置换拓扑；σ=0 恒等）
            int nSigma = cas->getNSigma();
            cudaMalloc(&bt.d_dF_re, (size_t)nch * nSL * Npr * nSigma * sizeof(double));
            cudaMalloc(&bt.d_dF_im, (size_t)nch * nSL * Npr * nSigma * sizeof(double));
            cudaMalloc(&bt.d_gidx, NT * sizeof(int));
            cudaMemcpy(bt.d_gidx, global_idx.data(), NT * sizeof(int), cudaMemcpyHostToDevice);
            cudaMalloc(&bt.d_res_off, Nres * sizeof(int));
            cudaMalloc(&bt.d_res_cnt, Nres * sizeof(int));
            cudaMemcpy(bt.d_res_off, res_off_h.data(), Nres * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(bt.d_res_cnt, res_cnt_h.data(), Nres * sizeof(int), cudaMemcpyHostToDevice);
            // 瞬态峰值累计（= 计划 block_temps 同口径：d_g/d_dS/d_dF/gidx/res_off+cnt）。
            window_block_bytes +=
                (std::size_t)nch * (std::size_t)NT * sizeof(double) +
                2 * (std::size_t)nch * (std::size_t)NT * (std::size_t)nPol *
                    sizeof(double) +
                2 * (std::size_t)nch * (std::size_t)nSL * (std::size_t)Npr *
                    (std::size_t)nSigma * sizeof(double) +
                (std::size_t)NT * sizeof(int) +
                2 * (std::size_t)Nres * sizeof(int);

            int grid = (nch + kBlockSize - 1) / kBlockSize;

            const ctComplex* d_v_blk = d_v + blk.site;
            // Conjugate 块：phsp 积分已由 owner 计算，跳过 d_pI_g。
            // phsp 梯度/Hessian（d_pg_g, d_phA_g）通过 owner slot 累加。
            double* d_pI_ptr = (first_free_block && !is_conjugate) ? d_pI_g : nullptr;

            auto t_blk0 = std::chrono::high_resolution_clock::now();

            if (is_custom_block || has_sym_aux) {
                // d_param_map 懒上传（getHessian 可能先于 reComputeAmps 调用；
                // conjugate 块用 owner 的 free_param_idx）。
                // 注意: size 检查必须先于 [gpu] 索引——nFree==0 的块（耦合与
                // 共振态参数全部固定）从未在 reComputeAmps 中分配过 d_param_map_，
                // 此时 vector 为空，直接索引触发 std::vector 断言（fit.py 崩溃根因）
                if (!blk.d_param_map_.size())
                    blk.d_param_map_.assign(n_gpu_cap, nullptr);
                else if (blk.d_param_map_.size() < (std::size_t)n_gpu_cap)
                    blk.d_param_map_.resize(n_gpu_cap, nullptr);
                const int* d_pmap = blk.d_param_map_[gpu];
                if (!d_pmap && Npr > 0) {
                    const std::vector<int>& pm_host = is_conjugate
                        ? blocks_[ow_bi].free_param_idx : blk.free_param_idx;
                    int pm_n = std::min(Npr, (int)pm_host.size());
                    const std::size_t pm_bytes =
                        static_cast<std::size_t>(Npr) * sizeof(int);
                    cudaMalloc(&blk.d_param_map_[gpu], pm_bytes);
                    cudaMemcpy(blk.d_param_map_[gpu], pm_host.data(),
                               pm_n * sizeof(int), cudaMemcpyHostToDevice);
                    if (blk.d_param_map_bytes_.size() < (std::size_t)n_gpu_cap)
                        blk.d_param_map_bytes_.resize(n_gpu_cap, 0);
                    blk.d_param_map_bytes_[gpu] = pm_bytes;
                    d_pmap = blk.d_param_map_[gpu];
                }
                // ---- JIT full pass-1（物化目标节点 F/dF/d2F；失败 → 解释器）----
                const double* jit_full = nullptr;
                if (blk.jit.enabled) {
                    std::vector<int> rpo(256, -1);
                    const auto& h_res = h_templates_[bi];
                    for (const auto& dr : h_res) {
                        if (dr.particle_idx < 0 || dr.particle_idx >= 256) continue;
                        if (dr.param_count > 0) rpo[dr.particle_idx] = dr.param_offset;
                    }
                    if (jitPrepareFull(blk.jit, gpu, cas->getMomenta()[gpu],
                                       cas->getMomentaTab(gpu),
                                       blk.d_all_params[gpu], rpo.data(),
                                       cas->getDeviceSLCombs(gpu), dsz,
                                       nch, evt_off_c, nSL, nSigma)) {
                        jitLaunchFull(blk.jit, gpu);
                        jit_full = blk.jit.full_buf[gpu];
                    }
                }
                // JIT-full 只物化 hessian_target 节点（单节点语义）；内核按
                // 节点下标匹配读取，其他共振态节点回退解释器
                int jit_target_node = -1;
                if (jit_full && blk.jit.hessian_target >= 0
                    && blk.jit.hessian_target < (int)blk.jit.nodes.size())
                    jit_target_node = blk.jit.nodes[blk.jit.hessian_target].node_idx;
                // Custom / 符号微分标量路径（P 运行时无上限；多共振态）
                bool use_bwr_spec = bwr_spec_enabled_;
                if (getenv("CTPWA_UH_PROBE")) {
                    CTPWA_LAUNCH(uhProbeNoopKernel, grid, kBlockSize, 0, 
                        d_S_re, d_S_im, bt.d_g, nch, nPol, Npr);
                } else {
                CTPWA_LAUNCH_SEQ(computeCustomHessianKernel, grid, kBlockSize, 0, 
                    cas->getSLAmpsTab(gpu), d_v_blk,
                    cas->getMomenta()[gpu], cas->getDecayNodes(gpu), dsz,
                    cas->getDeviceSLCombs(gpu), blk.d_resonances[gpu],
                    blk.d_all_params[gpu], blk.d_all_channels[gpu], bt.d_gidx,
                    d_pmap, Npr,
                    d_hess_g, hess_ld, nch, nSL, nPol, default_weight, d_w_c,
                    d_S_re, d_S_im, bt.d_g, bt.d_dS_re, bt.d_dS_im,
                    bt.d_dF_re, bt.d_dF_im,
                    d_pI_ptr, d_pg_g, d_phA_g,
                    bt.d_res_off, bt.d_res_cnt, Nres, jit_target_node,
                    evt_off_c,
                    nSigma, cas->getMomentaTab(gpu), cas->getSignsTab(gpu),
                    jit_full, use_bwr_spec);
                }
                cudaDeviceSynchronize();
                if (getenv("CTPWA_JIT_DEBUG")) {
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess)
                        fprintf(stderr, "[ctpwa] hessian kernel error: %s\n", cudaGetErrorString(e));
                }
                if (!is_conjugate) first_free_block = false;
                if (hprof) {
                    auto t_blk1 = std::chrono::high_resolution_clock::now();
                    printf("[PROF] UH gpu=%d blk=%zu Npr=%d Nres=%d nSL=%d sg=%d pol=%d custom=%d symaux=%d jit=%d conj=%d: %.2f ms\n",
                        gpu, bi, Npr, Nres, nSL, nSigma, nPol,
                        (int)is_custom_block, (int)has_sym_aux,
                        (int)blk.jit.enabled, (int)is_conjugate,
                        std::chrono::duration<double, std::milli>(t_blk1 - t_blk0).count());
                    fflush(stdout);
                }
                continue;   // 跳过模板分派
            }
            if (hprof) {
                auto t_blk1 = std::chrono::high_resolution_clock::now();
                printf("[PROF] UH gpu=%d blk=%zu Npr=%d Nres=%d template-path: %.2f ms\n",
                    gpu, bi, Npr, Nres,
                    std::chrono::duration<double, std::milli>(t_blk1 - t_blk0).count());
                fflush(stdout);
            }
        }

        // 窗口瞬态峰值：upcast + S/I + 全部 block 临时缓冲 + remote 本地输出
        // （remote_out_bytes 整段存活）；取各窗口最大值。
        gpu_window_peak = std::max(
            gpu_window_peak,
            remote_out_bytes + window_upcast_bytes + window_si_bytes + window_block_bytes);

        if (hprof) {
            auto uhT1 = std::chrono::high_resolution_clock::now();
            printf("[PROF] UH gpu=%d total-blk-loop: %.2f ms (nEv=%d)\n", gpu,
                std::chrono::duration<double, std::milli>(uhT1 - uhT0).count(), nEv);
            fflush(stdout);
        }

        auto w_t2 = hprof ? std::chrono::high_resolution_clock::now()
                          : std::chrono::high_resolution_clock::now();  // stage1 块循环完
        // ===== Stage 2: cross-block Hessian =====
        auto t_s2 = std::chrono::high_resolution_clock::now();
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            auto& btA = temps_per_gpu[gpu][bi];
            if (!btA.d_g) continue;
            for (size_t bj = bi + 1; bj < blocks_.size(); ++bj) {
                auto& btB = temps_per_gpu[gpu][bj];
                if (!btB.d_g) continue;

                int grid = (nch + kBlockSize - 1) / kBlockSize;
                CTPWA_LAUNCH_SEQ(hessianCrossBlockKernel, grid, kBlockSize, 0, 
                    btA.d_g, btA.d_dS_re, btA.d_dS_im,
                    btB.d_g, btB.d_dS_re, btB.d_dS_im,
                    d_I_full, btA.d_gidx, btB.d_gidx,
                    btA.NT, btB.NT, nch, nPol,
                    d_hess_g, hess_ld, default_weight, d_w_c,
                    (default_weight == 0.0) ? d_phA_g : nullptr,
                    (d_phA_g ? nFreeResParams() : 1));
                cudaDeviceSynchronize();
            }
        }

        if (hprof) {
            auto t_s2e = std::chrono::high_resolution_clock::now();
            printf("[PROF] UH gpu=%d stage2-cross: %.2f ms\n", gpu,
                std::chrono::duration<double, std::milli>(t_s2e - t_s2).count());
            fflush(stdout);
        }

        // ===== Stage 3: Per-block mixed Hessian (vθ same-block) =====
        // ===== Stage 4: Cross-block mixed Hessian (vθ cross terms) =====
        auto t_s3 = std::chrono::high_resolution_clock::now();
        if (d_mixed_out) {
            for (size_t bi = 0; bi < blocks_.size(); ++bi) {
                auto& bt = temps_per_gpu[gpu][bi];
                if (!bt.d_g || !bt.d_dF_re) continue;
                auto& blk = blocks_[bi];
                // 用当前 block 自己的 cas，而非 cas0（多链时不同链 SL 数不同）
                int nSL = static_cast<int>(cas_list_[blk.cas_idx]->getNSLCombs());
                // Npr 与 Stage 1 一致（多共振态 = Σ res_dF_count；conjugate 用
                // owner 区间）——旧逻辑只数 res_idx==0 导致 d_dF 步长错位，
                // 同共振态 vθ 混合项 term2 读到跨共振态偏移（=0）而缺失
                bool is_conjugate = false;
                int ow_bi = -1;
                for (const auto& [cj_key, owner_key] : conjugate_broadcast_) {
                    if (cj_key.first == (int)bi) {
                        is_conjugate = true;
                        ow_bi = owner_key.first;
                        break;
                    }
                }
                bool is_custom_block = !h_templates_[bi].empty() &&
                    h_templates_[bi][0].type == ResModelType::Custom;
                bool has_sym_aux = !h_templates_[bi].empty();
                for (const auto& t : h_templates_[bi]) {
                    if (t.aux_size <= 0) { has_sym_aux = false; break; }
                }
                int Npr = 0;
                if (is_custom_block || has_sym_aux) {
                    const auto& cnt_src = (is_conjugate && ow_bi >= 0)
                        ? blocks_[ow_bi].res_dF_count_ : blk.res_dF_count_;
                    for (int r = 0; r < blk.resonance_count
                         && r < (int)cnt_src.size(); ++r) Npr += (int)cnt_src[r];
                } else {
                    Npr = (int)blk.res_dF_count_[0];
                }
                if (Npr < 1) continue;
                int nTotal_slamp = static_cast<int>(cas_list_[blk.cas_idx]->getNEventsVec()[gpu]) * nPol;
                int grid = (nch + kBlockSize - 1) / kBlockSize;
                CTPWA_LAUNCH_SEQ(hessianMixedBlockKernel, grid, kBlockSize, 0, 
                    d_S_re, d_S_im, d_I_full,
                    d_amp_c,
                    cas_list_[blk.cas_idx]->getSLAmpsTab(gpu),
                    bt.d_g, bt.d_dS_re, bt.d_dS_im,
                    bt.d_dF_re, bt.d_dF_im, bt.d_gidx,
                    d_mix_g, nFreeResParams(),
                    nch, nSL, Npr, nPol, n_amp_total, blk.site,
                    nTotal_slamp, default_weight, d_w_c, d_msum_g, evt_off_c,
                    cas_list_[blk.cas_idx]->getNSigma(),
                    cas_list_[blk.cas_idx]->getSignsTab(gpu));
                cudaDeviceSynchronize();
            }

            if (hprof) {
                auto t_s3mid = std::chrono::high_resolution_clock::now();
                printf("[PROF] UH gpu=%d stage3-blkmixed: %.2f ms\n", gpu,
                    std::chrono::duration<double, std::milli>(t_s3mid - t_s3).count());
                fflush(stdout);
            }
            // Cross-block mixed（单 launch 化: 每个自由块一次 launch, kernel 内
            // 遍历全部 n_amp_total 个波 a —— 覆盖"除本块外"的全部块（旧版
            // bi≠bj 的并集 = 全波减去块 bj 自身），但消除 launch 数爆炸: 旧版
            // 外层遍历全部块 × 自由块 → 每窗口几十~上百次 launch+sync（A100
            // 实测 stage4 55ms/窗口, 其中 ~53ms 为 launch/同步开销）。kernel 只
            // 用 d_amp 波索引与 S/dS, 与块的 cas/SL 结构无关 → 传
            // nSL_A=n_amp_total, site_A=0, 并把块 bj 的波区间传入以跳过同块
            // （同块项由 Stage 3 负责, 否则重复计数破坏 Hessian 正定性）。
            for (size_t bj = 0; bj < blocks_.size(); ++bj) {
                auto& btB = temps_per_gpu[gpu][bj];
                if (!btB.d_g) continue;
                auto& blkB = blocks_[bj];
                int site_B = blkB.site;
                int nSL_B = static_cast<int>(cas_list_[blkB.cas_idx]->getNSLCombs());
                int grid = (nch + kBlockSize - 1) / kBlockSize;
                // 共享归约槽: 2×ACHUNK(32)×NTb×8B
                int smem = 2 * 32 * btB.NT * (int)sizeof(double);
                // >48KB 的动态共享内存必须显式放开，否则 launch 直接
                // cudaErrorInvalidValue（错误会留到下一个 torch 调用才爆，
                // traceback 指错行）；超过本卡上限（V100 96KB）则立即报清楚。
                {
                    int dev_id = 0, smem_optin = 0;
                    cudaGetDevice(&dev_id);
                    cudaDeviceGetAttribute(&smem_optin,
                        cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id);
                    if (smem > smem_optin)
                        throw std::runtime_error(
                            "[ctpwa] hessianCrossMixedKernel 需要 "
                            + std::to_string(smem) + " B 动态共享内存，超过本卡上限 "
                            + std::to_string(smem_optin) + " B（NT="
                            + std::to_string(btB.NT) + "）: 减少自由共振态参数，"
                            "或改用 global 归约路径");
                    cudaFuncSetAttribute(hessianCrossMixedKernel,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                }
                CTPWA_LAUNCH_SEQ(hessianCrossMixedKernel, grid, kBlockSize, smem, 
                    d_S_re, d_S_im, d_I_full,
                    d_amp_c,
                    btB.d_g, btB.d_dS_re, btB.d_dS_im, btB.d_gidx, btB.NT,
                    n_amp_total, 0,
                    site_B, nSL_B,
                    nch, nPol, n_amp_total,
                    d_mix_g, nFreeResParams(),
                    default_weight, d_w_c, d_msum_g, evt_off_c);
                cudaDeviceSynchronize();
            }
        }

        if (hprof) {
            auto t_s3e = std::chrono::high_resolution_clock::now();
            printf("[PROF] UH gpu=%d stage3-4-mixed: %.2f ms\n", gpu,
                std::chrono::duration<double, std::milli>(t_s3e - t_s3).count());
            fflush(stdout);
        }

        if (hprof) {
            auto w_te = std::chrono::high_resolution_clock::now();
            auto wms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count(); };
            printf("[PROF] UH win c0=%d nch=%d: cast+prep=%.2f | stage1-blkloop=%.2f"
                   " | stage2-4=%.2f | window=%.2f ms\n",
                   c0, nch, wms(w_t0, w_t1), wms(w_t1, w_t2), wms(w_t2, w_te),
                   wms(w_t0, w_te));
            fflush(stdout);
        }

        // Free temp buffers
        for (auto& bt : temps_per_gpu[gpu]) {
            if (bt.d_g) cudaFree(bt.d_g);
            if (bt.d_dS_re) cudaFree(bt.d_dS_re);
            if (bt.d_dS_im) cudaFree(bt.d_dS_im);
            if (bt.d_dF_re) cudaFree(bt.d_dF_re);
            if (bt.d_dF_im) cudaFree(bt.d_dF_im);
            if (bt.d_gidx) cudaFree(bt.d_gidx);
            // d_res_off/d_res_cnt 原先只分配未释放；每个事件窗口、每个 block、
            // 每张卡都会泄漏一对小分配，跨多次 Hessian 后造成显存碎片的持续累积。
            // 同时把所有指针清零，避免下一窗口/跳过分支误用已释放的悬垂指针。
            if (bt.d_res_off) cudaFree(bt.d_res_off);
            if (bt.d_res_cnt) cudaFree(bt.d_res_cnt);
            bt = BlockTemp{};
        }
        cudaFree(d_S_re); cudaFree(d_S_im); cudaFree(d_I_full);
        if (d_amp_dbl) cudaFree(d_amp_dbl);
        }  // for (c0 ...) 事件窗口循环
        // 计入本卡窗口峰值（remote 含 remote_out；primary 无 remote_out）。
        local_peak[static_cast<std::size_t>(gpu)] =
            std::max(local_peak[static_cast<std::size_t>(gpu)], gpu_window_peak);

        // --- Accumulate remote GPU results to global buffers on primary_dev ---
        if (is_remote) {
            int mix_sz = 2 * n_amp_total * n_free;
            int t3_sz = 2 * n_amp_total;
            std::size_t max_sz = (std::size_t)hess_sz;
            max_sz = std::max(max_sz, (std::size_t)mix_sz);
            max_sz = std::max(max_sz, (std::size_t)t3_sz);
            max_sz = std::max(max_sz, (std::size_t)n_free);
            max_sz = std::max<std::size_t>(max_sz, 1);
            // remote 归并 scratch 在 primary 上分配（整段存活于各 remote 归并）；
            // 计入 primary 瞬态峰值（计划 peer_scratch_uh 项）。
            if (primary_dev >= 0 && primary_dev < n_gpu) {
                local_peak[static_cast<std::size_t>(primary_dev)] =
                    std::max(local_peak[static_cast<std::size_t>(primary_dev)],
                             max_sz * sizeof(double));
            }
            ctpwa::DevBuffer<double> peer_scratch(primary_dev, max_sz);
            // d_hess
            ctpwa::multi_gpu_add_peer<double>(gpu, d_hess_g, primary_dev,
                d_hess, (std::size_t)hess_sz, 1.0, peer_scratch);
            // d_phsp_hessA / d_phsp_I / d_phsp_grad
            if (d_phsp_hessA) {
                ctpwa::multi_gpu_add_peer<double>(gpu, d_phA_g, primary_dev,
                    d_phsp_hessA, (std::size_t)hess_sz, 1.0, peer_scratch);
                ctpwa::multi_gpu_add_peer<double>(gpu, d_pI_g, primary_dev,
                    d_phsp_I, 1, 1.0, peer_scratch);
                ctpwa::multi_gpu_add_peer<double>(gpu, d_pg_g, primary_dev,
                    d_phsp_grad, (std::size_t)n_free, 1.0, peer_scratch);
            }
            // d_mixed_out, d_phsp_mixed_sum
            if (d_mixed_out) {
                ctpwa::multi_gpu_add_peer<double>(gpu, d_mix_g, primary_dev,
                    d_mixed_out, (std::size_t)mix_sz, 1.0, peer_scratch);
            }
            if (d_phsp_mixed_sum) {
                ctpwa::multi_gpu_add_peer<double>(gpu, d_msum_g, primary_dev,
                    d_phsp_mixed_sum, (std::size_t)mix_sz, 1.0, peer_scratch);
            }
            if (d_phsp_mixed_t3) {
                ctpwa::multi_gpu_add_peer<double>(gpu, d_t3_g, primary_dev,
                    d_phsp_mixed_t3, (std::size_t)t3_sz, 1.0, peer_scratch);
            }
            ctpwa::ensure_device(gpu);
        }

        // Free remote GPU local buffers
        if (is_remote) {
            cudaFree(d_hess_g);
            if (d_phA_g) cudaFree(d_phA_g);
            if (d_pg_g) cudaFree(d_pg_g);
            if (d_pI_g) cudaFree(d_pI_g);
            if (d_mix_g) cudaFree(d_mix_g);
            if (d_msum_g) cudaFree(d_msum_g);
            if (d_t3_g) cudaFree(d_t3_g);
        }
    }
    ctpwa::ensure_device(primary_dev);
    // 回报各 GPU 本函数内部实际瞬态峰值（调用方基座由 FullHessian 叠加）。
    for (int g = 0; g < n_gpu; ++g)
        ctpwa::reportTransientPeak(transient_peak, g,
                                   local_peak[static_cast<std::size_t>(g)]);
    // Phase 2C：Hessian 路径懒分配的持久映射（d_param_map_ 等）已更新，记录峰值。
    updatePersistentCachePeaks();
}


// ============================================================
// Multiplicative coupling: v[a] = ratio[a] × chain[c_a] × Π step[k]
// d_params: [Re_0..Re_{n-1}, Im_0..Im_{n-1}] (all Re, all Im)
// ============================================================

CTPWA_KERNEL void multiplicativeCouplingKernel(
    ctComplex* d_v, const double* d_params,
    const int* d_amp_chain,
    const int* d_step_offsets,
    const int* d_step_data,
    const double* d_amp_chain_ratio,
    int n_amps, int n_step_free, int n_free)
{
    const int a = CTPWA_TID();
    if (a >= n_amps) return;

    double ratio = d_amp_chain_ratio[a];
    int nch = n_free - n_step_free;
    int c_idx = d_amp_chain[a];                 // chains first in d_params
    double re = d_params[c_idx] * ratio;
    double im = d_params[n_free + c_idx] * ratio;

    for (int k = d_step_offsets[a]; k < d_step_offsets[a + 1]; ++k) {
        int s = nch + d_step_data[k];            // steps after chains
        double s_re = d_params[s];
        double s_im = d_params[n_free + s];
        double new_re = re * s_re - im * s_im;
        double new_im = re * s_im + im * s_re;
        re = new_re; im = new_im;
    }

    d_v[a].x = ctCastFloat(re);
    d_v[a].y = ctCastFloat(im);
}

// Gradient transform: ∂L/∂p using Wirtinger calculus
// ∂L/∂p_j* = (1/p_j) Σ_{a∈A_j} grad_v[a]* · v[a]
// d_params, d_grad_p: [Re_0..Re_{n-1}, Im_0..Im_{n-1}] (all Re, all Im)
CTPWA_KERNEL void multiplicativeGradientKernel(
    double* d_grad_p,           // output [2·n_free] — [Re, Im] format
    const ctComplex* d_grad_v,  // ∂L/∂v [n_amps]
    const ctComplex* d_v,       // current v [n_amps]
    const double* d_params,     // [2·n_free] — [Re, Im] format
    const int* d_amp_chain,     // [n_amps]
    const int* d_step_offsets,  // [n_amps+1]
    const int* d_step_data,     // flat step param indices
    int n_amps, int n_step_free, int n_free)
{
    const int j = CTPWA_TID();
    if (j >= n_free) return;

    int nch = n_free - n_step_free;
    double sum_re = 0.0, sum_im = 0.0;

    if (j < nch) {
        // Chain param: d_amp_chain[a] == j (chains are first in d_params)
        for (int a = 0; a < n_amps; ++a) {
            if (d_amp_chain[a] == j) {
                double gv_re = (double)d_grad_v[a].x;
                double gv_im = (double)d_grad_v[a].y;
                double v_re  = (double)d_v[a].x;
                double v_im  = (double)d_v[a].y;
                sum_re += gv_re * v_re + gv_im * v_im;
                sum_im += gv_re * v_im - gv_im * v_re;
            }
        }
    } else {
        // Step param: index = j - nch (steps after chains)
        int sj = j - nch;
        for (int a = 0; a < n_amps; ++a) {
            bool uses_j = false;
            for (int k = d_step_offsets[a]; k < d_step_offsets[a + 1]; ++k) {
                if (d_step_data[k] == sj) { uses_j = true; break; }
            }
            if (uses_j) {
                double gv_re = (double)d_grad_v[a].x;
                double gv_im = (double)d_grad_v[a].y;
                double v_re  = (double)d_v[a].x;
                double v_im  = (double)d_v[a].y;
                sum_re += gv_re * v_re + gv_im * v_im;
                sum_im += gv_re * v_im - gv_im * v_re;
            }
        }
    }

    double p_re = d_params[j];
    double p_im = d_params[n_free + j];
    double p_sq = p_re * p_re + p_im * p_im;
    if (p_sq < 1e-30) p_sq = 1e-30;
    double dL_re = (sum_re * p_re + sum_im * p_im) / p_sq;
    double dL_im = (sum_im * p_re - sum_re * p_im) / p_sq;

    d_grad_p[j]            = 2.0 * dL_re;
    d_grad_p[n_free + j]   = -2.0 * dL_im;
}
