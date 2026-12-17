// include/app/AppSupport.h — app 层 host support helper（P1.5 / INV-09）
//
// 这些函数原先定义在 include/app 下 analysis 编排头（class analysis 所在文件）的
// helper 区。ResultBuilder.cu 只需要 convertToLorentzVectors / sanitizeROOTName，却
// 不得不反向 include 上层编排头；Initialize.cu 等调用者也通过该编排头间接获得这些符号。
//
// P1.5 把它们迁到本头：
//   * 上层编排头 include 本头（保持对既有调用者的可见性）；
//   * ResultBuilder.cu 直接 include 本头（不再依赖上层编排头）；
//   * 行为、函数名与链接语义（static / inline）保持不变。
//
// 约束：本文件不得 include 上层 analysis 编排头（INV-09）。
#pragma once

#include <Amplitude.cuh>   // LorentzVector
#include <DataReader.h>    // readWeightValuesFromFile（纯 host 读取）
#include <DeviceGuard.h>   // ctpwa::device_set / ctpwa::ensure_device

#include <cuda_runtime.h>  // cudaMalloc / cudaMemcpy / cudaFree / cudaGetErrorString

#include <algorithm>       // std::fill
#include <cctype>          // std::isalnum
#include <iostream>        // std::cerr / std::endl
#include <map>
#include <string>
#include <vector>

//////////////////////////////////////////////
////////////////////////////////////////
// 诊断辅助：2J+1 记号 -> "J^P" 字符串（如 "3/2+"）
static std::string jpLabel(int two_j_plus_1, int parity)
{
    int two_j = two_j_plus_1 - 1;
    std::string j;
    if (two_j % 2 == 0)
        j = std::to_string(two_j / 2);
    else
        j = std::to_string(two_j) + "/2";
    return j + (parity > 0 ? "+" : "-");
}



// 读取权重文件的全部数值到主机内存（不做 GPU 切分）。
// 支持三种写法（与 data_weights / bkg_weights / phsp_weights 一致）:
//   [<常数>]                          → 展开成 expected 个相同权重
//   [dat, <file>]                     → 每行一个权重
//   [ROOT, <file>, <tree>, <branch>]  → 每事件一个权重
// expected < 0 表示长度未知（仅 dat/ROOT 可省略；常数形式必须给）。
// 失败返回空 vector，由调用方决定是报错还是降级。


inline std::vector<double*> readWeightsFromFile(const std::vector<std::string>& fileinfo, const std::vector<int>& events_per_gpu)
{
    int total_weights = 0;
    for (int ev : events_per_gpu)
    {
        total_weights += ev;
    }

    // 读取所有权重到主机内存
    std::vector<double> weights = readWeightValuesFromFile(fileinfo, total_weights);
    if (weights.empty() && total_weights > 0) {
        // 读取失败（文件缺失/类型未知/空文件）: 保持旧行为——调用方按"无权重"
        // 处理。绝不在这里补零：全零权重会让 NLL 恒为 0，拟合看起来"收敛"。
        std::cerr << "Warning: failed to read weights; falling back to equal weights."
                  << std::endl;
        return {};
    }

    // 检查权重数量是否匹配
    if (weights.size() != static_cast<size_t>(total_weights))
    {
        std::cerr << "Error: Weights size " << weights.size() << " does not match total events " << total_weights << std::endl;
        // 不足补零，多余截断（保持旧行为：权重文件长度错位时不静默换布局）
        if (weights.size() < static_cast<size_t>(total_weights))
        {
            std::cerr << "Warning: Not enough weights in file. Padding with zeros." << std::endl;
            weights.resize(total_weights, 0.0);
        }
        else
        {
            std::cerr << "Warning: Too many weights in file. Truncating." << std::endl;
            weights.resize(total_weights);
        }
    }

    // 为每个GPU分配设备内存并复制数据
    std::vector<double*> d_weights_ptrs(events_per_gpu.size(), nullptr);
    size_t offset = 0;
    for (size_t i = 0; i < events_per_gpu.size(); ++i)
    {
        int n_weights = events_per_gpu[i];
        if (n_weights <= 0)
        {
            // 该GPU没有权重，保持nullptr
            continue;
        }

        // 设置当前GPU设备
        // 用带检查的入口：失败时 device_set 内部会打印设备号与原因
        if (!ctpwa::device_set((int)i))
        {
            std::cerr << "Error: 切到 GPU " << i << " 失败" << std::endl;
            // 清理已分配的内存
            for (size_t j = 0; j < i; ++j)
            {
                if (d_weights_ptrs[j] != nullptr)
                {
                    ctpwa::ensure_device(j);
                    cudaFree(d_weights_ptrs[j]);
                }
            }
            return {};
        }

        // 分配设备内存
        double* d_weights_i = nullptr;
        cudaError_t cudaStatus = cudaMalloc(&d_weights_i, n_weights * sizeof(double));
        if (cudaStatus != cudaSuccess)
        {
            std::cerr << "Error: cudaMalloc failed for GPU " << i << ": " << cudaGetErrorString(cudaStatus) << std::endl;
            // 清理已分配的内存
            for (size_t j = 0; j < i; ++j)
            {
                if (d_weights_ptrs[j] != nullptr)
                {
                    ctpwa::ensure_device(j);
                    cudaFree(d_weights_ptrs[j]);
                }
            }
            return {};
        }

        // 复制数据到设备
        cudaStatus = cudaMemcpy(d_weights_i, weights.data() + offset, n_weights * sizeof(double),
            cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess)
        {
            std::cerr << "Error: cudaMemcpy failed for GPU " << i << ": " << cudaGetErrorString(cudaStatus) << std::endl;
            cudaFree(d_weights_i);
            // 清理已分配的内存
            for (size_t j = 0; j < i; ++j)
            {
                if (d_weights_ptrs[j] != nullptr)
                {
                    ctpwa::ensure_device(j);
                    cudaFree(d_weights_ptrs[j]);
                }
            }
            return {};
        }

        d_weights_ptrs[i] = d_weights_i;
        offset += n_weights;
    }

    return d_weights_ptrs;
}

inline std::vector<LorentzVector*> convertToLorentzVectors(
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>& finalMomenta,
    const std::map<std::string, int>& particleToIndex)
{
    std::vector<LorentzVector*> d_momenta(finalMomenta.size(), nullptr);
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

        // 第二步：将数据复制到设备
        // 在设备端分配四动量数组
        LorentzVector* d_momenta_i;
        cudaMalloc(&d_momenta_i, host_momenta.size() * sizeof(LorentzVector));
        cudaMemcpy(d_momenta_i, host_momenta.data(), host_momenta.size() * sizeof(LorentzVector), cudaMemcpyHostToDevice);

        d_momenta[i] = d_momenta_i;
    }

    return d_momenta;
}


inline std::vector<std::map<std::string, std::vector<LorentzVector>>> mergeMaps(
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>& maps, std::vector<std::vector<int>>& events)
{
    if (maps.empty())
        return {};

    // 结果 map
    std::vector<std::map<std::string, std::vector<LorentzVector>>> result;

    // 跟踪每种数据类型在各GPU间的全局偏移
    int n_types = maps.size();
    std::vector<int> global_offset(n_types, 0);

    for (size_t gpu = 0; gpu < events.size(); ++gpu)
    {
        std::map<std::string, std::vector<LorentzVector>> tmp;

        // 为当前GPU切出每种数据类型的对应事件
        for (int t = 0; t < n_types; ++t) {
            int n_ev = events[gpu][t];
            if (n_ev <= 0) continue;
            const auto& m = maps[t];
            for (const auto& [key, vec] : m) {
                auto& target = tmp[key];
                target.insert(target.end(),
                    vec.begin() + global_offset[t],
                    vec.begin() + global_offset[t] + n_ev);
            }
            global_offset[t] += n_ev;
        }

        result.push_back(tmp);
    }

    return result;
}

//////////////////////////////////////////////////////////////
// Replace ROOT-unsafe chars in object names
static std::string sanitizeROOTName(const std::string& s) {
    // → is UTF-8 \xE2\x86\x92 (3 bytes), iterate as bytes
    std::string r = s;
    for (size_t i = 0; i < r.size(); ) {
        unsigned char c = static_cast<unsigned char>(r[i]);
        if (c == 0xE2 && i + 2 < r.size() &&
            static_cast<unsigned char>(r[i+1]) == 0x86 &&
            static_cast<unsigned char>(r[i+2]) == 0x92) {
            r.replace(i, 3, "_"); continue;  // →
        }
        // if (!std::isalnum(c) && c != '_' && c != '.' && c != '-') {
        if (!std::isalnum(c) && c != '_') {
            r[i] = '_';
        }
        ++i;
    }
    return r;
}
