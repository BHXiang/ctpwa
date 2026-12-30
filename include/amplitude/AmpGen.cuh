#ifndef AMPGEN_CUH
#define AMPGEN_CUH

#include <Amplitude.cuh>
#include <DecayDesc.h>   // SL / Amp2BD / DecayNodeHost（衰变描述）
#include <Config.cuh>
#include <ResModel.cuh>
#include <Resonance.cuh>
#include <SymbolicDiff.cuh>  // Q0MassDep（getDaughterMassDep 签名）
#include <DevBuffer.h>       // AmpCasDecay 四动量缓冲的唯一所有者
#include <MultiGpuStorage.h>
#include <DecayChainDesc.h>  // 衰变链描述（P3：从本类抽出）
#include <runtime/ExecutionPolicy.h>  // Phase 2C 复审加固：冻结执行策略（JIT/缓存/SL batch）

#include <array>
#include "ComplexType.h"
#include <cstddef>
#include <complex>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <unordered_map>
#include <vector>
#include <JITCustom.cuh>


// // 粒子信息结构体
// struct Particle
// {
//     std::string name;
//     int spin;
//     int parity;
//     double mass;
//     std::string tex;
// };

// 衰变节点结构体
struct DecayNode {
    int mother_idx; // 母粒子索引
    int daug1_idx;  // 子粒子1索引
    int daug2_idx;  // 子粒子2索引
    double mass[3] = { -1, -1, -1 };
    // 势垒因子（三级作用域决议后的最终值）: has_bf 是否施加；bf_d 势垒半径
    bool has_bf = true;
    double bf_d = 3.0;
    // 该节点 SL 列表的最小 L（tf 宽度约定 Lmin: BWR 宽度 Γ 与波无关，恒用最低 L）
    int l_min = 0;
};

// 工具函数声明 (定义在 AmpGen.cu)
__device__ double breakup_momentum(double m, double m1, double m2);

// 设备端四动量结构体
struct DeviceMomenta {
    LorentzVector* momenta;    // 所有粒子的四动量
    int n_events;              // 事件数量
    int n_particles_per_event; // 每个事件的粒子数量

    __host__ __device__ DeviceMomenta()
        : momenta(nullptr), n_events(0), n_particles_per_event(0)
    {
    }

    // 获取指定事件和粒子索引的四动量
    __device__ LorentzVector getMomentum(int event_idx, int particle_idx) const;
};

// 非 owning：调用方已上传到 device 0 的末态四动量视图。
// data 布局 [n_events, n_final, 4]（E,px,py,pz 连续），列序 = final_state_order。
// 仅用于单 GPU（device 0）的 ToyMC/GPU 批路径；生命周期覆盖 computeSLAmpsFromDevice。
struct DeviceFinalMomentaView {
    const double* data = nullptr;
    int n_events = 0;
    int n_final = 0;
    int device = 0;
    std::vector<std::string> final_state_order;
};


// 级联衰变振幅类
class AmpCasDecay {
private:
    // 衰变描述类型已上移到 DecayDesc.h（P3）；保留类内别名使既有代码不用改
    using DecayNodeHost = ::DecayNodeHost;


    // 衰变链描述（P3 抽出：纯 host 值类型，可脱离 GPU 构造/检查）
    ctpwa::DecayChainDesc desc_;
    std::map<std::string, int> particleToIndex_;   // 名字 → 末态索引（由描述派生）
    std::string chain_name_;  // 所属衰变链名（config.yml 顶层 key，如 decay1）

    // 全同粒子置换拓扑（coset）：
    // d_slamp_tab_[gpu] = [nSigma × nEv×nSL×nPol]，σ=0 行 = 恒等 SL 振幅
    std::vector<ctpwa::DevBuffer<thrust::complex<double>>> d_slamp_tab_;  // [gpu] 唯一所有者
    bool slamp_released_ = false;   // true = 静态 SL 表已释放（固定链组合，A 已物化）
    std::vector<std::vector<DeviceMomenta*>> d_mom_sigma_; // [σ][gpu]：σ 拓扑的重建四动量（σ=0 复用 d_momenta_）
    std::vector<ctpwa::DevBuffer<DeviceMomenta>> d_mom_tab_;  // [gpu]：[nSigma] DeviceMomenta 值数组（kernel 用）
    // convertToDeviceMomenta 每次调用分配的每 GPU 四动量缓冲：返回的指针由调用方
    // 即用即弃，旧代码从不释放 → 每调用泄漏 n_events×n_particles×16B（issue #3）。
    // 这里记录下来，在**下次调用开头**释放（析构时 torch 已销毁 CUDA 上下文，
    // 不能在那里 cudaFree——见 ~AmpCasDecay 注释）。
    // 每 GPU 四动量缓冲的**唯一所有者**（move-only，见 DevBuffer.h）。
    // 按 σ 顺序追加：σ 的 n_gpu 个条目位于 [σ*n_gpu, (σ+1)*n_gpu)。
    // 视图指针在 d_momenta_ / d_mom_sigma_ 里，不持有所有权。
    std::vector<ctpwa::DevBuffer<DeviceMomenta>> d_mom_structs_;
    std::vector<ctpwa::DevBuffer<LorentzVector>> d_mom_arrays_;
    std::vector<ctpwa::DevBuffer<double>> d_sign_tab_;     // [gpu]: [nSigma]（sign[0]=+1）
    std::vector<DeviceMomenta*> d_momenta_;// = nullptr;
    std::vector<ctpwa::DevBuffer<DecayNode>> d_decayNodes_;
    std::vector<ctpwa::DevBuffer<SL>> d_slCombination_;
    std::vector<ctpwa::DevBuffer<int>> d_polarization_map_;  // GPU polarization mask: output_idx -> tensor_idx
    std::vector<int> h_polarization_map_;   // host copy, used to upload to GPU in computeSLAmps
    size_t nPolarizations_total_;           // total tensor polarizations (before masking)
    // 跨链全同粒子组：(成员名列表, is_boson)；computeSLAmps 中生成子树感知的置换拓扑
    std::vector<std::pair<std::vector<std::string>, bool>> identical_groups_;
    std::vector<std::map<std::string, int>> h_perm_maps_;  // host: [σ≥1] name→idx（重建动量用）
    std::vector<double> h_signs_;                // host: [nSigma]（σ=0 恒等 +1）
    // M2 hotfix(INV-01)：AmpProgramChain 透传的预计算 SL 组合/置换拓扑。
    // 未设置（或运行期索引空间/全同组与预计算不一致）时保持原有 host 推导 fallback。
    std::vector<std::vector<SL>> precomputed_sl_combinations_;
    bool has_precomputed_sl_combinations_ = false;
    std::map<std::string, int> precomputed_perm_index_space_;
    std::vector<std::map<std::string, int>> precomputed_perm_maps_;
    std::vector<double> precomputed_perm_signs_;
    std::vector<std::pair<std::vector<std::string>, bool>> precomputed_perm_identical_groups_;
    bool has_precomputed_perm_topology_ = false;
    // // 每批数据大小
    // int* batchSizes_;


    std::vector<size_t> nEvents_;
    size_t nPolarizations_;
    // M2/2A：运行期在无 momenta 时预注册模型 block 所需的提示/索引状态。
    // n_gpu_hint_ > 0 时 nGpuTables() 返回该值（AmpCalc::addBlock 在 computeSLAmps
    // 之前就要按卡分配持久缓冲）；0 = 旧行为（= d_slamp_tab_.size()）。
    int n_gpu_hint_ = 0;
    // prepareModelIndices 已建立权威 particleToIndex_/置换拓扑：computeSLAmps 会
    // 校验其与本次最终态一致（不一致显式抛错，避免 addBlock 的 particle_idx 失配）。
    bool model_indices_prepared_ = false;
    // Phase 2C 复审加固：SL 批次 scratch 上限（字节）。构造时从 env 冻结一次；
    // setSlBatchBytes 可覆盖（plan.policy）。computeSLAmps 不再读 env。
    std::size_t sl_batch_bytes_ = 2ULL << 30;
    // Phase 2C（P2C.2）：内存报告峰值（仅分配/释放路径更新；报告方法只读）。
    std::vector<std::size_t> sl_table_peak_bytes_;    // [gpu] d_slamp_tab_ 峰值
    std::vector<std::size_t> aux_peak_bytes_;         // [gpu] 辅助表峰值
    std::vector<std::size_t> device_peak_bytes_;      // [gpu] 主表+辅助表峰值
    std::vector<std::size_t> sl_scratch_peak_bytes_;  // [gpu] computeSLAmps 临时 scratch 峰值

    void addParticleIfNotExists(const std::string& name, int spin, int parity, double mass);
    // 释放本实例此前分配的每-GPU 四动量缓冲（一批 computeSLAmps 开头调用一次）
    void releaseMomentaBuffers();
    // 只释放 σ≥1 的置换拓扑动量（σ=0 保留）——构造期物化完 A 之后省内存用
    void releasePermMomenta();
    // Phase 2C：按当前各缓冲字节更新峰值记录（不分配、不访问设备）。
    void updateMemoryPeaks();
    // 进程退出期：丢弃所有权但不 free（上下文可能已销毁）
    void disarmMomentaOwners() noexcept;
    std::vector<DeviceMomenta*> convertToDeviceMomenta(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>& finalMomenta,
        const std::map<std::string, int>& particleToIndex,
        const std::vector<DecayNodeHost>& decayChain);
    // 设备端末态动量 → 每 cas 粒子索引空间的完整动量数组（含中间态求和与
    // σ 置换放置）。与 convertToDeviceMomenta 的 host 结果逐事件一致。
    std::vector<DeviceMomenta*> convertToDeviceMomentaFromDevice(
        const DeviceFinalMomentaView& view,
        const std::map<std::string, int>& placement_map,
        const std::vector<DecayNodeHost>& decayChain);
    // computeSLAmps 的共同实现：host momenta 或 device 末态视图二选一。
    void computeSLAmpsImpl(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>* finalMomenta,
        const DeviceFinalMomentaView* device_view);
    // 旧 host 推导 fallback：生成全同粒子置换拓扑（coset）。仅当未设置预计算
    // 置换拓扑、或索引空间/全同组与预计算不一致时调用；预计算路径见
    // applyPrecomputedPermTopology()。
    void buildPermTopologies();
    // 若预计算置换拓扑可用（索引空间与 identical_groups 均一致）则应用到
    // h_perm_maps_/h_signs_ 并返回 true（不重算 buildPermTopology）；否则返回
    // false，由调用方回退 buildPermTopologies()。
    bool applyPrecomputedPermTopology();
    // 校验预计算 SL 组合：每个 combo 的步数必须 == desc_.nodes().size()。
    void checkPrecomputedSLCombinations() const;

public:
    AmpCasDecay(const std::vector<Particle>& particles);
    ~AmpCasDecay();

    void addDecay(const Amp2BD& amp, const std::string& mother, const std::string& daug1, const std::string& daug2);
    // SL 组合：优先返回预计算值（校验每个 combo 步数 == 节点数）；未设置时
    // 回退 host-only slCombinations(desc_.nodes())。
    std::vector<std::vector<SL>> getSLCombinations() const;
    // M2 hotfix(INV-01)：透传 AmpProgramChain 预计算的 SL 组合/置换拓扑。
    // 设置后 computeSLAmps/getSLCombinations 直接消费，不再做 SL 笛卡尔积或
    // 置换拓扑重算；未设置时保持原有 host 推导 fallback。
    void setSLCombinations(std::vector<std::vector<SL>> combos);
    // index_space/maps/signs 与 ctpwa::buildPermTopology 输出同构（maps[σ-1] 为
    // name→idx 重建映射，signs[0] 恒 +1）；identical_groups 为生成时的全同组。
    // 运行期仅当自身索引空间/全同组与预计算一致时复用，否则回退旧推导。
    void setPermTopology(
        std::map<std::string, int> index_space,
        std::vector<std::map<std::string, int>> maps,
        std::vector<double> signs,
        std::vector<std::pair<std::vector<std::string>, bool>> identical_groups);
    bool hasPrecomputedSLCombinations() const { return has_precomputed_sl_combinations_; }
    bool hasPrecomputedPermTopology() const { return has_precomputed_perm_topology_; }
    // int computeNPolarizations(const std::map<std::string, std::vector<LorentzVector>>& finalMomenta);
    void setNPolarizations(const int nPolarizations) { nPolarizations_ = nPolarizations; }
    void setNPolarizationsTotal(const int nTotal) { nPolarizations_total_ = nTotal; }
    void setChainName(const std::string& name) { chain_name_ = name; }
    // M2/2A：声明本 cas 期望的每卡表数量（供 computeSLAmps 之前的 nGpuTables()；
    // computeSLAmps 仍按 finalMomenta.size() 建表并校验与提示一致）。
    void setNGpuTables(int n);
    // Phase 2C 复审加固：SL 批次 scratch 上限（字节，默认构造时从 CTPWA_SL_BATCH_MB
    // 冻结一次；RuntimeContext 在首次 computeSLAmps 前用 plan.policy.sl_batch_bytes
    // 覆盖）。computeSLAmps 只消费该成员，不再执行路径 getenv。
    void setSlBatchBytes(std::size_t bytes);
    std::size_t slBatchBytes() const { return sl_batch_bytes_; }
    // M2/2A：在 computeSLAmps 之前（无 momenta 时）按与 computeSLAmps 完全相同的
    // 字母序索引空间建立 particleToIndex_ 并生成置换拓扑，供 AmpCalc::addBlock
    // 的 getParticleIndex/getDaughterMassDep 使用。须在 addDecay 与
    // setChainName/setIdenticalGroups 之后调用；final_state_order 必须与之后
    // computeSLAmps 收到的 finalMomenta 键集合一致（否则 computeSLAmps 抛错）。
    void prepareModelIndices(const std::vector<std::string>& final_state_order);
    void setPolarizationMap(const std::vector<int>& map);
    // 全同粒子组：(成员名, is_boson)；置换拓扑优先消费 setPermTopology 预计算，
    // 未设置时在 prepareModelIndices/computeSLAmps 回退生成（coset）。
    void setIdenticalGroups(const std::vector<std::pair<std::vector<std::string>, bool>>& groups);
    void setBatchSizes(const std::vector<int>& batchSizes);

    void computeSLAmps(const std::vector<std::map<std::string, std::vector<LorentzVector>>>& finalMomenta);
    // 设备端末态动量入口（单 GPU/device 0）：避免 ToyMC/GPU sampler 的重复 H2D。
    // final_state_order 必须与 prepareModelIndices 的索引空间一致。
    void computeSLAmpsFromDevice(const DeviceFinalMomentaView& view);
    // 复审阻断②（task-36）：纯 kernel 发射版 getAmps。
    // 所有设备指针都由调用方（AmpCalc::computeBlockAmplitudes）从持久缓冲传入：
    //   d_resonances[g]   = ResBlock::d_resonances[g]（addBlock 持久模板）
    //   d_all_params[g]   = ResBlock::d_all_params[g]（addBlock 持久分配；reComputeAmps 更新）
    //   d_all_channels[g] = ResBlock::d_all_channels[g]（channels+aux/aux2）
    //   d_amp_offsets[g]  = AmpCalc::d_amp_off_cache_[g]（持久 offset cache）
    //   d_event_offsets[g]= AmpCalc::d_ev_off_cache_[g]（持久 offset cache）
    //   num_offsets[g]    = 该卡 amp_offsets 的元素数
    // 本函数不再挂任何瞬态设备缓冲、不做 host 元数据重建；内部只切设备、发射 kernel、
    // 同步/错误检查。保留 nEvents==0 / nSL==0 / resonance_count==0 的跳过语义。
    void getAmps(std::vector<ctComplex*>& d_amplitudes,
                 const std::vector<const DeviceResonance*>& d_resonances,
                 const std::vector<const double*>& d_all_params,
                 const std::vector<const double*>& d_all_channels,
                 const std::vector<const int*>& d_amp_offsets,
                 const std::vector<const int*>& d_event_offsets,
                 const std::vector<int>& num_offsets,
                 int resonance_count,
                 int site,
                 int n_amplitudes,
                 bool out_float = false);  // true: 振幅写 float2（混合精度，双倍率内存）

    // 衰变顶点 SL 列表的最小 L（tf 宽度约定 Lmin；未找到返回 0）
    int getNodeLMin(const std::string& mother_name) const;

    // 释放静态 SL 数据（slamp 表及 σ 相关表）——仅当本 cas 不再参与 θ 重算/求导时
    // 调用（AmpCalc::releaseStaticCasData：固定共振态链组合的 A 构造期已物化）。
    // 释放后 hasSLAmps()==false；若之后有代码读 slamp 属编程错误（会得到空指针）。
    void releaseStaticData();
    bool hasSLAmps() const { return !slamp_released_; }

    // ---- Phase 2C（P2C.2）：实际设备内存报告（只读；无设备调用/分配）----
    // 供 FitExecutionPlan/MemoryLedger 对账与 plan 公式校准。所有权范围：
    //   d_slamp_tab_（SL 振幅主表）、d_sign_tab_、d_mom_tab_、d_slCombination_、
    //   d_decayNodes_、d_polarization_map_、d_mom_structs_、d_mom_arrays_
    //   （computeSLAmps 建立、DevBuffer 唯一所有；releaseStaticData 会释放其中
    //    大片表，d_mom_structs_/d_mom_arrays_ 的 σ=0 段保留）。
    // 不含：核函数局部内存与 JIT（JIT 归 AmpCalc 报告）。getAmps 的 block metadata
    //   （d_resonances/d_all_params/d_all_channels）与 offsets 均复用 AmpCalc 持久
    //   缓冲（block_metadata / offset_cache 项），本类不再持有 getAmps 瞬态。
    struct DeviceBytesBreakdown {
        std::size_t sl_amp_table = 0;       // d_slamp_tab_：nSigma*nEv*nPolar*nSL*16B
        std::size_t sign_table = 0;         // d_sign_tab_：nSigma*8B
        std::size_t mom_table = 0;          // d_mom_tab_：nSigma*sizeof(DeviceMomenta)
        std::size_t sl_combinations = 0;    // d_slCombination_：nSL*nNodes*sizeof(SL)
        std::size_t decay_nodes = 0;        // d_decayNodes_：nNodes*sizeof(DecayNode)
        std::size_t polarization_map = 0;   // d_polarization_map_：nPolMap*4B
        std::size_t momenta_structs = 0;    // d_mom_structs_：每 σ 一份 DeviceMomenta
        std::size_t momenta_arrays = 0;     // d_mom_arrays_：每 σ/卡 nEv*nParticles*16B
        std::size_t total() const
        {
            return sl_amp_table + sign_table + mom_table + sl_combinations +
                   decay_nodes + polarization_map + momenta_structs + momenta_arrays;
        }
        std::size_t auxTotal() const
        {
            return sign_table + mom_table + sl_combinations + decay_nodes +
                   polarization_map + momenta_structs + momenta_arrays;
        }
    };
    // 每卡当前持有的全部 cas 设备缓冲（明细）。
    std::vector<DeviceBytesBreakdown> deviceBytesBreakdownPerGpu() const;
    // 每卡当前持有的 cas 设备缓冲总字节（= deviceBytesBreakdownPerGpu 的 total 之和）。
    std::vector<std::size_t> currentDeviceBytesPerGpu() const;
    // 每卡 SL 振幅主表 d_slamp_tab_ 的峰值字节（= nSigma*nEv*nPolar*nSL*16B 的
    // 历史最大值）。**只含主表**，对应 MemoryLayout/FitExecutionPlan 的
    // sl_table_peak 公式 nEv*nPolar*slPeakCount*16（slPeakCount 已含 nSigma）；
    // sign/mom_tab/slComb/decayNodes/polMap/momenta 等辅助表见
    // auxDevicePeakBytesPerGpu()/currentDeviceBytesPerGpu()。
    std::vector<std::size_t> slTablePeakBytesPerGpu() const;
    // 每卡辅助表（total - sl_amp_table）的峰值字节；供 FitExecutionPlan 的
    // sl_table_aux_bytes 对账（momenta 数组占大头：nSigma*nEv*nParticles*16B）。
    // 与 slTablePeakBytesPerGpu() 一样是历史峰值（releaseStaticData 后不归零）。
    std::vector<std::size_t> slTableAuxPeakBytesPerGpu() const;
    // 每卡主表+辅助表持有总量峰值（不含 computeSLAmps 内临时 kernel scratch）。
    std::vector<std::size_t> devicePeakBytesPerGpu() const;
    // 每卡 computeSLAmps 内 FastSLAmp 临时峰值：单批
    // n_events*(3*maxAmp+transT)*16B + per-call 表（Wigner-D/CG/球谐），
    // 与 SLAmpBudget.h / ExecutionPlan 的 sl_scratch_peak 预算同源。
    // 该峰值不进入 slTablePeakBytesPerGpu()；CTPWA_SL_BATCH_MB 控制单批上限。
    std::vector<std::size_t> slScratchPeakBytesPerGpu() const;

    // Getter函数
    size_t getNSLCombs() const { return desc_.nSLCombs(); }
    size_t getNPolarizations() const { return nPolarizations_; }
    size_t getNPolarizationsTotal() const { return nPolarizations_total_; }
    int getDecayChainSize() const { return static_cast<int>(desc_.size()); }
    const std::vector<size_t>& getNEventsVec() const { return nEvents_; }
    // σ=0 行（恒等 SL 振幅）——tab 的起始指针
    thrust::complex<double>* getSLAmps(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_slamp_tab_.size())) ? d_slamp_tab_[gpu].data() : nullptr; }
    // 全同粒子置换拓扑（coset）访问
    int getNSigma() const { return static_cast<int>(h_signs_.size()); }
    thrust::complex<double>* getSLAmpsTab(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_slamp_tab_.size())) ? d_slamp_tab_[gpu].data() : nullptr; }
    const std::vector<std::vector<DeviceMomenta*>>& getMomentaSigma() const { return d_mom_sigma_; }
    DeviceMomenta* getMomentaTab(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_mom_tab_.size())) ? d_mom_tab_[gpu].data() : nullptr; }
    double* getSignsTab(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_sign_tab_.size())) ? d_sign_tab_[gpu].data() : nullptr; }
    const std::vector<double>& getSignsHost() const { return h_signs_; }
    const std::vector<DeviceMomenta*>& getMomenta() const { return d_momenta_; }
    DecayNode* getDecayNodes(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_decayNodes_.size())) ? d_decayNodes_[gpu].data() : nullptr; }
    SL* getDeviceSLCombs(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_slCombination_.size())) ? d_slCombination_[gpu].data() : nullptr; }
    // 表按 GPU 数：setNGpuTables 提示优先；否则 d_slamp_tab_ 的长度（每 GPU 一行表）
    int nGpuTables() const
    {
        return n_gpu_hint_ > 0 ? n_gpu_hint_ : static_cast<int>(d_slamp_tab_.size());
    }
    int* getPolarizationMap(int gpu) const { return (gpu >= 0 && gpu < static_cast<int>(d_polarization_map_.size())) ? d_polarization_map_[gpu].data() : nullptr; }
    int getParticleIndex(const std::string& tag) const {
        auto it = particleToIndex_.find(tag);
        return (it != particleToIndex_.end()) ? it->second : -1;
    }

    // 查询粒子 mother_idx 的衰变节点子粒子质量依赖（host）。
    // 规则: 固定质量(config) → FixedMass; 子粒子=target(共振态,无固定质量) → M0Param;
    //       否则(事件质量) → EventMass。
    // 返回 false 若该粒子无衰变节点。
    bool getDaughterMassDep(int mother_idx, int target_idx,
        Q0MassDep& md1_dep, double& md1_fixed,
        Q0MassDep& md2_dep, double& md2_fixed) const;

    // host 侧衰变节点（索引/质量/势垒因子已决议）—— JIT 计划构建用
    // （与 computeSLAmps 中上传 device DecayNode 的构造逻辑一致）
    std::vector<DecayNode> getHostDecayNodes() const;
};

// 符号微分统一 kernel 的每 block 描述（设备端；一次启动处理多个 block）
// （结构名 ADBlockDesc 为历史遗留，内容已是 DSL aux 元数据）
struct ADBlockDesc {
    const DeviceMomenta* d_momenta;
    const SL* d_slComb;
    const thrust::complex<double>* d_slamp_tab;  // [nSigma × nEv×nSL×nPol]（σ=0 行=恒等）
    const DeviceResonance* d_res;
    const double* d_all_params;
    const double* d_all_channels;
    const DecayNode* d_decayNodes;
    const int* d_param_map;      // [Nfree]: 自由参数下标
    ctComplex* d_dF_tab;         // 输出 ∂F/∂θ [nSigma × nEvents*nSL*Nfree]（σ=0 行=恒等）
    const double* d_jit_out;     // JIT 物化 buffer（F/dF，[slice][s][evt][sl][2+2P]；null → 解释器）
    const int* d_jit_slice;      // [decayChain_size] 节点 → slice double 偏移（-1 → 解释器）
    // 全同粒子置换拓扑（coset）
    int nSigma;                  // 置换项数（含恒等）
    const DeviceMomenta* d_mom_tab;  // [nSigma] DeviceMomenta 数组（σ 拓扑的重建动量）
    const double* d_sign_tab;    // [nSigma]（sign[0]=+1）
    int resonance_count;
    int nFree;                   // 本 block 自由参数条目数（= 消费端 Nlocal；own∪ghost∪广播）
    int res_dF_offset[8];        // per-resonance: base offset in d_dF_tab local free index
    int res_dF_count[8];         // per-resonance: number of free params (0 if fixed)
    int decayChain_size;
    int nEvents;                 // 本 GPU 上该 block 的事件数
    int nSL;                     // 本 block 的 SL 组合数
    int nPolar;
    int sl_start;                // grid.x 累积偏移（组内）
    int site;                    // 振幅列偏移
    // SL 复用：每个 (共振态, 事例) 的"与 L 无关"整块 [R,I,Rm,Im,Rg,Ig]
    // 布局 [res][nEvents][6]；nullptr = 不启用（逐 SL 现算）
    double* d_prop6;
    int nPropRes;                // 表中共振态数（= resonance_count）
    // 固定节点预算：静态链因子表 Π(静态节点因子)
    // 布局 [sigma][evt][sl] 复数（2 doubles）；nullptr = 不启用（全部节点留在热循环）
    double* d_static;
    // 运动学标量表（θ 无关）：[sigma][evt][node][4] = (mm, q, md1, md2)
    const double* d_kin;
    int kin_nNodes;
    unsigned int node_free_mask; // bit i = 节点 i 留在热循环；其余已折进 d_static
    // bit i = 节点 i 的子粒子中有本块内"自由共振态"（需要跨共振 q0/Bf 导数项）。
    // 只依赖拓扑，host 侧预计算；为 0 时热循环整块跳过，数值完全等价。
    unsigned int node_free_daughter_mask;
    int dbg;   // CTPWA_FD_DEBUG: 在 kernel 里打印跨共振块的命中情况
    // 测试用：顶点表 [sl][ev][2] = (Bv, lB)。null → 现算（生产路径）。
    const double* d_vtx;
};

// ============================================================
// AmpCalc: 管理共振态参数扫描
// ============================================================
class AmpCalc {
public:
    // 一个共振态组合块 = 原来一次 getAmps 调用
    struct ResBlock {
        int cas_idx;                                  // 指向 cas_list_[cas_idx]
        std::vector<DeviceResonance*> d_resonances;   // 每个 GPU 一份，持久化，OWNED
        std::vector<double*> d_all_params;            // 每个 GPU：flat 自由参数数组
        std::vector<double*> d_all_channels;          // 每个 GPU：flat channel masses（Flatte）
        std::vector<ctpwa::DevBuffer<ctComplex>> d_T;  // 每个 GPU：有效耦合 T_{e,p}（nEvents×nPolar）
        std::vector<ctpwa::DevBuffer<ctComplex>> d_dF; // 每个 GPU：按字节分配（float2/double2 两种宽度）
        // SL 复用表（每 GPU）：[res][nSigma][nEv][8] = [R,I,Rm,Im,Rg,Ig,∂q0ln re,im]
        // BWR 节点"与 L 无关"的传播子整块；主 kernel 每 SL 只补顶点 Bv。
        std::vector<ctpwa::DevBuffer<double>> d_prop6;
        // 固定节点预算（每 GPU）：[sigma][nEv][nSL] 复数 = Π(静态节点因子)
        std::vector<ctpwa::DevBuffer<double>> d_static;
        std::vector<char> static_ready;                // 每 GPU：表已填充（只填一次）
        // 运动学标量表（Step 2）：[sigma][nEv][node][4] = (mm,q,md1,md2)，θ 无关
        std::vector<ctpwa::DevBuffer<double>> d_kin;
        std::vector<char> kin_ready;
        unsigned int node_free_mask_ = 0xFFFFFFFFu;    // bit i = 节点 i 留在热循环
        int n_static_nodes_ = 0;                       // 折进表的节点数（诊断）
        int resonance_count;
        std::vector<int> res_dF_offset_;               // per-resonance: d_dF_tab local free index offset
        std::vector<int> res_dF_count_;                // per-resonance: number of free params
        int site;                                     // gls_index，对应 d_all_amplitudes 的列偏移
        int nFree = 0;                                // 该块自由参数数（own∪ghost∪广播并集）
        std::vector<int> free_global_idx;             // d_dF[j] → slots_[j] 全局索引（host）
        std::vector<int> free_param_idx;              // d_dF[j] → 参数下标（host，d_param_map）
        // ---- 持久化映射缓冲（懒分配；内容在 addBlock 后固定，避免每次调用 cudaMalloc/cudaFree）----
        std::vector<int*> d_res_idx_;                 // 每 GPU：本块 slot → 共振态索引（updateResonanceParams 用）
        std::vector<int*> d_param_idx_;               // 每 GPU：本块 slot → params[] 下标
        std::vector<int*> d_global_offset_;           // 每 GPU：本块 slot → 全局 slot 下标
        std::vector<int*> d_param_map_;               // 每 GPU：free_param_idx 设备副本（符号微分 kernel 用）
        std::vector<int*> d_global_idx_;              // 每 GPU：free_global_idx 设备副本（梯度累加用）
        // Phase 2C：上述原始指针持久缓冲的实际分配字节/卡（报告用；0=未分配；
        // DevBuffer 成员直接由 bytes() 给出，不需要记录）。
        std::vector<std::size_t> d_res_idx_bytes_;
        std::vector<std::size_t> d_param_idx_bytes_;
        std::vector<std::size_t> d_global_offset_bytes_;
        std::vector<std::size_t> d_param_map_bytes_;
        std::vector<std::size_t> d_global_idx_bytes_;
        // ---- JIT（NVRTC 字节码→原生代码物化；失败回退解释器）----
        JitBlockState jit;
    };

    // 只读诊断：自由 block 的结构（供新路径/离线原型使用，不参与计算）
    struct FreeBlockDesc {
        int cas_idx = 0, site = 0;
        int nSL = 0, nEv = 0, nSigma = 0, nPolar = 0, nNodes = 0;
        unsigned int node_free_mask = 0xFFFFFFFFu;
        std::vector<int> L;                       // [sl][node] 展平
        std::vector<int> S;                       // [sl][node] 展平（2s+1）
        // 每节点元数据（重算模型所需）
        std::vector<double> node_mass;            // [node][3] 展平
        std::vector<double> node_bfd;             // [node]
        std::vector<int> node_lmin;               // [node]
        std::vector<int> node_hasbf;              // [node]
        std::vector<int> node_type;               // [node] ResModelType
        std::vector<int> node_param_off;          // [node] -1 表示无参数
        std::vector<int> node_param_cnt;          // [node]
        std::vector<int> node_particle;           // [node] 母粒子索引
        std::vector<int> node_daug1;              // [node]
        std::vector<int> node_daug2;              // [node]
        std::vector<std::string> slot_names;      // 该块的自由参数名
        std::vector<double> all_params;           // 该 block 的 flat 参数（d_all_params 的 host 副本）
    };
    std::vector<FreeBlockDesc> describeFreeBlocks(int gpu = 0) const;

    // ---- Phase 2C（P2C.2）：AmpCalc 持久缓存设备内存报告（只读；无设备调用）----
    // 范围（每 GPU）：
    //   dF/prop6/kin/static_factors：reComputeAmps 懒分配的 batch 相关缓存；
    //   d_T：computeEffectiveCoupling 懒分配的耦合表；
    //   block_metadata：d_resonances + d_all_params + d_all_channels；
    //   mapping：d_res_idx_/d_param_idx_/d_global_offset_/d_param_map_/d_global_idx_；
    //   offset_cache：d_ev_off_cache_ + d_amp_off_cache_（computeBlockAmplitudes /
    //                 reComputeAmps 上传；n_theta==0 也计入，供 getAmps 持久复用）；
    //   params_per_gpu：d_params_per_gpu_ + d_grad_per_gpu_（MultiGpuStorage）；
    //   ad_desc：d_ad_desc_（统一符号微分 kernel 的描述数组）；
    //   jit：per-GPU JIT 物化缓冲（默认关闭；仅 CTPWA_JIT=1 时非零）。
    // 不含：cas 的 SL 表/动量（见 AmpCasDecay::currentDeviceBytesPerGpu /
    //       slTablePeakBytesPerGpu，由 runtime/ledger 汇总）、computeUnifiedHessian
    //       内即用即弃的瞬时缓冲（归 Hessian/scan workspace 预算）、JIT 进程级
    //       module 缓存。
    struct CacheBytesBreakdown {
        std::size_t dF = 0;
        std::size_t prop6 = 0;
        std::size_t kin = 0;
        std::size_t static_factors = 0;
        std::size_t d_T = 0;
        std::size_t resonances = 0;        // d_resonances（DeviceResonance 数组）
        std::size_t all_params = 0;        // d_all_params（flat 参数数组）
        std::size_t channel_masses = 0;    // d_all_channels 中的 Flatte 道质量（2*8B/道）
        std::size_t model_aux = 0;         // d_all_channels 中的模型 AST aux + aux2
        std::size_t mapping = 0;           // d_res_idx_/d_param_idx_/d_global_offset_/d_param_map_/d_global_idx_
        std::size_t offset_cache = 0;      // d_ev_off_cache_ + d_amp_off_cache_
        std::size_t params_per_gpu = 0;    // d_params_per_gpu_ + d_grad_per_gpu_
        std::size_t ad_desc = 0;           // d_ad_desc_
        std::size_t jit = 0;               // per-GPU JIT 物化缓冲（默认关闭）
        std::size_t blockMetadata() const
        {
            return resonances + all_params + channel_masses + model_aux;
        }
        std::size_t total() const
        {
            return dF + prop6 + kin + static_factors + d_T + blockMetadata() +
                   mapping + offset_cache + params_per_gpu + ad_desc + jit;
        }
    };
    std::vector<CacheBytesBreakdown> persistentCacheBreakdownPerGpu() const;
    // 每卡当前持久缓存总字节（= persistentCacheBreakdownPerGpu 的 total）。
    std::vector<std::size_t> persistentCacheBytesPerGpu() const;
    // 每卡持久缓存峰值（高水位；在 computeBlockAmplitudes/reComputeAmps/
    // computeEffectiveCoupling/computeResonanceGradient/computeUnifiedHessian
    // 及释放前更新；不含 cas 表）。
    std::vector<std::size_t> persistentCachePeakBytesPerGpu() const;

    // 参数槽：一个自由参数 → 对应哪个 block 的哪个共振态的哪个 params 下标
    struct ParamSlot {
        int block_idx;   // 哪个 ResBlock
        int res_idx;     // 该 block 的哪个共振态
        int param_idx;   // params[] 下标 (0=mass, 1=width, 2=r/g_pi, 3=g_K)
        double init_value;  // 初始值
        double lower;       // 下界
        double upper;       // 上界
        std::string name;   // 可读名: "resonance_param"（trans 折叠后唯一）
    };

    AmpCalc();
    ~AmpCalc();

    // Phase 2C 复审加固：冻结执行策略（必须在 addBlock 之前调用；RuntimeContext 在
    // 构造 context 时用 plan.policy / 一次 env 快照调用）。默认构造也会从 env 冻结
    // 一次，以兼容独立 AmpCalc（旧测试/旧路径）；applyExecutionPolicy 覆盖之。
    // 之后执行路径（JIT/prop6/kin/static/AD/lift/lift_grad/bwr_spec/SL batch/
    // Hessian chunks/keep_slamp 等）只消费成员，不再懒读 env（纯诊断 env 除外）。
    void applyExecutionPolicy(const ctpwa::ExecutionPolicy& policy);
    const ctpwa::ExecutionPolicy& executionPolicy() const { return policy_; }
    bool jitExecutionEnabled() const { return jit_enabled_; }
    bool prop6ExecutionEnabled() const { return prop6_enabled_; }
    bool kinExecutionEnabled() const { return kin_enabled_; }
    bool staticExecutionEnabled() const { return static_enabled_; }
    bool keepSlampEnabled() const { return keep_slamp_; }
    bool adExecutionEnabled() const { return ad_enabled_; }
    bool liftExecutionEnabled() const { return lift_enabled_; }
    bool liftGradExecutionEnabled() const { return lift_grad_enabled_; }
    bool bwrSpecExecutionEnabled() const { return bwr_spec_enabled_; }

    // 由 calculateAmplitudes 调用：接管 cas 和共振态组合
    // free_indices: 与 resonances 对应，每个共振态的自由参数下标；空=不拟合，{-1}=全部
    // free_ranges:  与 resonances 对应，每个共振态的 [[lower,upper],...]; 空=使用默认
    void addBlock(std::shared_ptr<AmpCasDecay> cas,
                  const std::vector<Resonance>& resonances,
                  int site,
                  const std::vector<std::vector<int>>& free_indices,
                  const std::vector<std::vector<std::vector<double>>>& free_ranges,
                  const std::set<std::string>& skip_slots_for = {},
                  const std::map<std::string, std::string>& conjugate_name_map = {},
                  const std::map<std::string, std::pair<double, double>>& var_range_override = {});

    // 应用 var_equal 约束：每组 [n1, n2, ...] 共享一个参数槽。
    // owner = 组内第一个有槽的名字；其余成员移除自己的槽，
    // 并在 reComputeAmps 中把 owner 的参数值广播到成员的 DeviceResonance。
    // 必须在所有 addBlock 之后、首次使用参数之前调用。
    void applyVarEqual(const std::vector<std::vector<std::string>>& var_equal_groups);
    // 构造期 A 全部物化后调用：释放无自由参数链组合的静态 SL 表（大样本省数 GB/卡）。
    // 逃生阀 keep_slamp 仅由 env CTPWA_KEEP_SLAMP 冻结而来；trans/var_equal 的
    // early=false 只跳过逐 JP 早释放，末尾仍由本函数释放固定链。须在 initialize
    // 尾部（所有 block 振幅物化之后）。
    void releaseStaticCasData();

    // 显式释放本实例持有的全部持久化设备缓冲，并清空 block/slot/cas 状态。
    // 供 DIYMC 的“临时 AmpCalc”在每批强度计算后调用：析构函数故意不 free
    // （进程退出期 CUDA 上下文已销毁，裸 cudaFree 会段错误），长进程必须显式 release。
    // 调用后实例可再次 addBlock 复用。
    void release();
    // M2/2A：清空与“当前 batch 的事件数/四动量”绑定的懒缓存表
    // （d_dF / d_prop6 / d_T / d_kin / d_static 及 kin_ready / static_ready），
    // 保留 block 注册、slots、resonance 模板、cas 与 JIT 计划（与 batch 无关）。
    // 运行期每次 evaluate 更换 momenta / 事件数前调用；旧 analysis resident 路径
    // 固定同一批 momenta，不调用时行为不变。
    void invalidateBatchCaches();

    // 用新参数重算所有振幅
    // params_dev: d_params 所在设备（调用方的主 GPU）。不能依赖运行时当前设备——
    // torch 的 .to(cuda:1) 等操作会把它切走，导致广播从错误设备读取（双卡 NaN 根因）。
    void reComputeAmps(std::vector<ctComplex*>& d_amplitudes,
                       const double* d_params,             // GPU [nFreeResParams]
                       int n_amplitudes,
                       const std::vector<std::vector<int>>& event_offsets,
                       const std::vector<std::vector<int>>& amp_offsets,
                       size_t n_polar,
                       int params_dev,
                       // true = 全量（ToyMC/fit 默认路径不变）；false = 只算 A 值，
                       // 不分配/不写 d_dF 导数表（forward-only A1：模型内核仍算一阶中间量）。
                       bool need_derivatives = true);
    // 仅把 θ 写入所有 GPU 的 DeviceResonance 参数（不重算 A、不分配 dF）。
    // 旧 reComputeAmps 与 forward-only 值路径共用，保证参数更新语义只有一份。
    void updateResonanceParametersOnly(const double* d_params, int n_gpu,
                                       int primary_dev);
    // forward-only 值路径：更新 θ 后用 value kernel 重算全部 block 的 A，
    // 不分配/不写 d_dF、不跑 AD kernel（模型求值也只算值，不算导数）。
    // 用于 ToyMC 的任意 θ；fit/NLL/Hessian 仍走 reComputeAmps(..., true)。
    void reComputeAmpsValueOnly(std::vector<ctComplex*>& d_amplitudes,
                                const double* d_params,
                                int n_amplitudes,
                                const std::vector<std::vector<int>>& event_offsets,
                                const std::vector<std::vector<int>>& amp_offsets,
                                int params_dev,
                                bool out_float);

    // 复审阻断②（task-36）：用持久 block metadata + 持久 offset cache 计算单个
    // block 的振幅（AmpCasDecay::getAmps 的零瞬态替代入口）。
    //   block_idx      : program.blocks() / addBlock 注册顺序下标
    //   d_amplitudes   : 每 GPU 振幅输出表（active k = d_amplitudes.size()）
    //   event_offsets  : 每 GPU 事件偏移（至少 k 行）；上传/复用到持久 d_ev_off_cache_
    //   amp_offsets    : 每 GPU 振幅元素偏移（至少 k 行）；上传/复用到持久 d_amp_off_cache_
    //   n_amplitudes   : A 表每事件每极化的振幅列数
    //   out_float      : true = A 写 float2（混合精度）；false = ctComplex
    // 契约：零瞬态 cudaMalloc/cudaFree；offset cache 首次/内容变化时才上传并计入
    // persistentCacheBreakdownPerGpu().offset_cache（n_theta==0 也会分配/报告）。
    void computeBlockAmplitudes(std::size_t block_idx,
                                std::vector<ctComplex*>& d_amplitudes,
                                const std::vector<std::vector<int>>& event_offsets,
                                const std::vector<std::vector<int>>& amp_offsets,
                                int n_amplitudes,
                                bool out_float);
    // 复审阻断②：block_idx → 所属 AmpCasDecay（与 RuntimeContext::cas_per_chain
    // 做一致性校验用；越界/非法 cas_idx 显式抛错）。
    const std::shared_ptr<AmpCasDecay>& blockCas(std::size_t block_idx) const;

    // 预计算有效耦合 T_{r,e,p} = Σ_i v_i * sl_i （对每个 block）
    // 必须在 computeResonanceGradient 之前调用，且在耦合向量 v 改变后重新调用
    void computeEffectiveCoupling(const ctComplex* d_v, int n_amplitudes);

    // 计算共振态参数梯度 ∂NLL/∂θ
    // d_w: 来自 computeFactorNLL 的 w = S/I [nEvents × nPolar]（每 GPU 一份）
    // d_grad_res: 输出 [nFreeResParams] double，在 primary GPU 上
    // d_v_per_gpu: 每GPU的耦合向量指针，避免跨设备访问
    void computeResonanceGradient(
        int primary_dev,                    // d_grad_res / 耦合表所在设备（显式传入，勿猜 current）
        const std::vector<ctComplex*>& d_w,
        const std::vector<int>& n_events,
        double* d_grad_res,
        double sign = 1.0,
        const std::vector<int>& t_offset = {},
        const std::vector<ctComplex*>& d_v_per_gpu = {});

    // θ 交叉导数矩阵（矩阵误差传播用）：用当前 A / d_dF / SL 表，在 host 累加
    //   theta_dI[g][p][q] = dI_pq/dθ_g（原始积分口径，与 Gram B 同 scale）。
    // 仅消费已存在的 d_dF（reComputeAmps(..., need_derivatives=true)）；不分配
    // 任何持久表。A 表按 [event][polar][amp] 布局；事件范围
    // [event_begin, event_begin + n_events_sample)，A 事件起点由 amp_ev0_offset
    // 指定（第 event_begin 个事件的 A 行在 d_A 中的元素偏移）。
    // weights 可空（=1），按样本事件 local 下标索引。out_dI 长度须为
    // n_global_theta * npartials²，调用方清零；本方法只累加。
    void accumulateThetaDerivativeMatricesOnGpu(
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
        std::vector<double>& out_dI);

    // 计算共振态参数 Hessian 增量贡献 ∂²L/∂θ∂θ
    // L = Σ_e w_e · log I_e (per-event 加权 log-likelihood)
    // d_hess: 累加到 [P×P]，在 GPU 0，列存储
    // d_event_weights[gpu]: per-event 权重数组（null=使用 default_weight）
    // default_weight: 当 d_event_weights[gpu] 为 null 时使用（如 data=-1, bkg=+0.5）
    // d_v_per_gpu: 每GPU的耦合向量指针（interleaved格式）
    // d_amp_per_gpu: 每GPU的振幅指针
    void computeUnifiedHessian(
        int primary_dev,                    // d_hess / phsp 矩阵所在设备（显式传入，勿猜 current）
        const std::vector<int>& n_events,
        double* d_hess, int hess_ld,
        const std::vector<int>& t_offset,
        double default_weight,
        const std::vector<ctComplex*>& d_v_per_gpu,
        const std::vector<ctComplex*>& d_amp_per_gpu,
        int n_amp_total,
        const std::vector<double*>& d_event_weights = {},
        double* d_phsp_I = nullptr,
        double* d_phsp_grad = nullptr,
        double* d_phsp_hessA = nullptr,
        double* d_mixed_out = nullptr,
        double* d_phsp_mixed_sum = nullptr,
        double* d_phsp_mixed_t3 = nullptr,
        // Phase 2C 复审加固：θ-Hessian 事件窗口（0 → 冻结 policy 的
        // hessian_unified_chunk_events；不再读 CTPWA_UH_CHUNK）；transient_peak
        // 可选回报每 GPU 本函数内部实际瞬态峰值（max 累计；不含调用方基座，
        // 由 FullHessian 叠加）。
        int chunk_events = 0,
        std::vector<std::size_t>* transient_peak = nullptr);

    int nFreeResParams() const { return static_cast<int>(slots_.size()); }
    bool empty() const { return blocks_.empty(); }
    const std::vector<ParamSlot>& slots() const { return slots_; }
    // host 侧：block bi 的 (res_idx, param_idx, 全局θ下标) 绑定表，顺序即本地
    // d_dF 布局（按共振态分组；本块自己的槽 / var_equal ghost / 广播 owner 槽
    // 的并集，见 rebuildBlockThetaLayouts）。
    // 用途：从配置粒子对象重建振幅时（calculateAmplitudes），必须按同一张表
    // 覆盖 θ，否则伙伴共振态会留在配置初值（实测多链配置差 1e-2~1e-1）。
    std::vector<std::array<int, 3>> paramBindings(int block_idx) const;
    const std::vector<std::shared_ptr<AmpCasDecay>>& casList() const { return cas_list_; }
    // 混合精度: 振幅缓冲按 float2 存储（double .so 上 precision:float 或默认 auto）。
    // 由 analysis initialize 设置；reComputeAmps 的写出与读取按此选实例。
    void setFloatOutput(bool v) { float_out_ = v; }
    // dF_float_: 常驻 d_dF 表存 float2（仅 Float 档; hybrid 的 dF 保持 double）
    void setDFloat(bool v) { dF_float_ = v; }
    bool dFFloat() const { return dF_float_; }
    bool floatOutput() const { return float_out_; }

private:
    // Phase 2C：更新持久缓存峰值（分配/释放路径调用；不访问设备）。
    void updatePersistentCachePeaks();
    // 重建每个 block 的本地自由参数布局：按共振态分组，条目 = 本块自己的槽 /
    // var_equal ghost / conjugate broadcast 的 owner 槽。既是 owner 又是广播成员
    // 的 block 得到两者并集（旧实现按 owner 整体覆盖会丢掉本块自己的槽）。
    // addBlock / applyVarEqual 末尾调用；不访问设备。
    void rebuildBlockThetaLayouts();
    // 复审阻断②（task-36）：把 event_offsets/amp_offsets 上传/复用到持久
    // d_ev_off_cache_/d_amp_off_cache_（active n_gpu 行；按 cap 只增不缩；
    // 内容不变复用；分配/内容变化时更新 bytes 与 cached_* 副本）。
    // computeBlockAmplitudes（含 n_theta==0）与 reComputeAmps 共用。
    void ensureAmpOffsets(const std::vector<std::vector<int>>& event_offsets,
                          const std::vector<std::vector<int>>& amp_offsets,
                          int n_gpu);

    bool float_out_ = false;
    bool dF_float_ = false;   // d_dF 表 float2 存储（precision:float 全 float 档）
    std::vector<std::shared_ptr<AmpCasDecay>> cas_list_;   // 持有所有权，SL 数据不释放
    std::vector<ResBlock> blocks_;
    std::vector<ParamSlot> slots_;
    // 主机端模板（固定参数值用于恢复）
    std::vector<std::vector<DeviceResonance>> h_templates_;
    std::vector<std::vector<double>> h_param_templates_;
    std::vector<std::vector<double>> h_channel_templates_;
    // conjugate_broadcast_: 跨链同名共振态参数共享
    // {conjugate_block_idx, conjugate_res_idx} → {owner_block_idx, owner_res_idx}
    std::map<std::pair<int,int>, std::pair<int,int>> conjugate_broadcast_;
    // var_equal ghost: 被合并成员的 (block, res, param) → owner 的全局槽下标。
    // ghost 条目挂到成员所在 block 的自由参数列表尾部：updateResonanceParamsKernel
    // 用 owner 槽的值写成员参数（值广播），梯度/Hessian 的导数累加到 owner 槽。
    struct VarEqualGhost {
        int member_block, member_res, member_param;
        int owner_global;
    };
    std::vector<VarEqualGhost> var_equal_ghosts_;
    // Track which (block_idx, res_idx) first registered each resonance name
    std::map<std::string, std::pair<int,int>> resonance_owners_;
    // ---- 持久化跨调用缓冲（懒分配；避免每次调用 cudaMalloc/cudaFree + 隐含同步）----
    ctpwa::MultiGpuStorage<double> d_params_per_gpu_; // 每 GPU：d_params 广播副本（n_free 固定）
    ctpwa::MultiGpuStorage<double> d_grad_per_gpu_;   // computeResonanceGradient 的每 GPU 临时梯度
    // amp/event offsets 内容缓存（fit 循环中内容不变，内容变化时自动重传）
    std::vector<std::vector<int>> cached_ev_off_;     // 每 GPU 上次上传的 event_offsets 副本
    std::vector<std::vector<int>> cached_amp_off_;    // 每 GPU 上次上传的 amp_offsets 副本
    std::vector<int*> d_ev_off_cache_;                // 每 GPU 设备端 event_offsets（懒分配）
    std::vector<int*> d_amp_off_cache_;               // 每 GPU 设备端 amp_offsets（懒分配）
    // Phase 2C：上述 offset 缓存与 Hessian 路径懒分配的 d_param_map_ 字节记录
    // （供 persistentCacheBreakdownPerGpu 精确报告；0=未分配）。
    std::vector<std::size_t> d_ev_off_bytes_;
    std::vector<std::size_t> d_amp_off_bytes_;
    // 合并符号微分 kernel 的 block 描述缓冲（每 GPU 一份，懒分配）
    std::vector<ADBlockDesc*> d_ad_desc_;             // 每 GPU：desc 数组
    int d_ad_desc_cap_ = 0;                           // 每 GPU 已分配容量（block 数）
    // Phase 2C：持久缓存峰值高水位（每 GPU 总字节；分配/释放路径更新，报告只读）。
    mutable std::vector<std::size_t> persistent_cache_peak_bytes_;
    // ---- Phase 2C 复审加固：冻结执行策略与派生态（构造/applyExecutionPolicy 设定；
    // 运行期只读，不再 getenv）----
    ctpwa::ExecutionPolicy policy_;
    bool jit_enabled_ = false;
    bool jit_hessian_env_ = false;      // CTPWA_JIT_HESSIAN 仅在构造时快照
    bool jit_hessian_enabled_ = false;  // policy.jit && jit_hessian_env_
    bool prop6_enabled_ = true;
    bool kin_enabled_ = true;
    bool static_enabled_ = true;
    bool keep_slamp_ = false;
    bool ad_enabled_ = true;
    bool lift_enabled_ = true;
    bool lift_grad_enabled_ = false;
    bool bwr_spec_enabled_ = true;
};

// 核函数声明
__global__ void addSLAmpsKernel(
    thrust::complex<double>* d_amp,
    const thrust::complex<double>* d_add,
    int total_size, double sign);

// nPolar 分块实验变体（CHUNK=0 全量 / CHUNK>0 分块，CTPWA_POL_MODE 分派）
template<int CHUNK, int MAXPOL, typename Out = ctComplex>
__global__ void
computeAmpsKernelT(Out* amplitudes,                      // 输出振幅(计算恒 double, Out=float2 时混合精度存储)
    const DeviceMomenta* d_momenta,        // 所有事件的四动量数据
    const SL* slCombinations,              // SL组合数据
    const thrust::complex<double>* slamp_tab, // SL振幅 [nSigma × nSL×nPol×nEv]
    int nSigma,                            // 置换项数（含恒等）
    const DeviceMomenta* d_mom_tab,        // [nSigma] 重建动量数组
    const double* d_sign_tab,              // [nSigma]
    const DeviceResonance* resonances,     // 共振态数组
    int resonance_count,                   // 共振态数量
    const double* d_all_params,            // 所有共振态的自由参数（flat）
    const double* d_all_channels,          // Flatte channel masses（flat）
    const DecayNode* decayChain,           // 衰变链信息
    int decayChain_size, int nEvents, int nSLComb, int nPolar,
    const int* amp_offsets, const int* event_offsets,
    int num_amp_offsets, int n_amplitudes, int site, int k_start);

// 共振态参数梯度 kernel：对 block 的 Nfree 个自由参数计算 ∂NLL/∂θ
// （d_dF 由 reComputeAmps 的 computeCustomAmpsKernel 预计算；本 kernel 纯读取）
template <int Nfree>
__global__ void resonanceGradientKernel(
    const ctComplex* d_w,                  // [nEvents × nPolar] w = S/I
    const thrust::complex<double>* d_slamp_tab,  // [nSigma × nSL×nPol×nEv_total]
    const ctComplex* d_v,                  // 耦合向量（site 偏移）
    const ctComplex* d_dF_tab,             // [nSigma × nEv_total×nSL×Nfree]
    const int* d_global_idx,               // [Nfree]：全局 slots_ 下标
    double* d_grad,                        // 输出（累加）
    int nEvents, int nPolar, int nSLComb, double sign,
    int evt_off, int site, int n_events_total,
    int nSigma, const double* d_sign_tab); // 置换拓扑（σ=0 恒等 +1）


// Cross-TU kernel declarations（rdc 多 TU 链接需要）
__global__ void daxpy_kernel(double* y, const double* x, double alpha, int n);

__global__ void multiplicativeCouplingKernel(
    ctComplex* d_v, const double* d_params,
    const int* d_amp_chain,
    const int* d_step_offsets,
    const int* d_step_data,
    const double* d_amp_chain_ratio,
    int n_amps, int n_step_free, int n_free);

__global__ void multiplicativeGradientKernel(
    double* d_grad_p,
    const ctComplex* d_grad_v,
    const ctComplex* d_v,
    const double* d_params,
    const int* d_amp_chain,
    const int* d_step_offsets,
    const int* d_step_data,
    int n_amps, int n_step_free, int n_free);

#endif // AMPGEN_CUH
