// KernelDump.h — 生产振幅 kernel 的输入快照格式（host-only）
//
// CTPWA_DUMP_BLOCK=<path> 在 reComputeAmps 首次调用时把 30 个 block 的
// ADBlockDesc 输入（momenta/slamp/slComb/nodes/res/params/static/prop6/offsets）
// 原样写成二进制；tmp/ctpwa-kernel-bench/bench.cu 读同一份文件、用同一个 kernel
// 启动，从而做到“输入相同、kernel 相同、结果逐位相同”。
#pragma once

#include <cstdint>

namespace ctpwa {
namespace kdump {

constexpr uint32_t kMagic = 0x314B4457u;   // "WDK1"
constexpr int32_t kVersion = 1;

struct Header {
    uint32_t magic;
    int32_t version;
    int32_t n_blocks;
    int32_t n_amp;        // n_amplitudes
    int32_t n_pol;
    int32_t max_evt;
    int32_t sl_total;     // Σ nSL
    int32_t num_offsets;  // amp_offsets 大小
    int32_t n_ev_offsets; // event_offsets 大小（= num_offsets+1）
};

struct BlockHeader {
    int32_t nSL;
    int32_t nEv;
    int32_t nSigma;
    int32_t nPolar;
    int32_t nRes;
    int32_t nFree;
    int32_t nNodes;
    int32_t site;
    int32_t sl_start;
    uint32_t node_free_mask;
    uint32_t node_free_daughter_mask;
    int32_t nPropRes;
    int32_t has_static;
    int32_t has_prop6;
    int32_t nParts;       // DeviceMomenta.n_particles_per_event
    int32_t nChannels;
    int32_t nParams;      // Σ res.param_count
    int32_t has_kin;      // 是否有运动学标量表
    int32_t kin_nNodes;
};

}  // namespace kdump
}  // namespace ctpwa
