// include/DataReader.h — 输入数据读取（纯 host：文本 .dat 与 ROOT TTree）
//
// modularization-plan P4 的第一刀：这两个函数原本以自由函数形式住在
// `Analysis.cu`（6300 行 god class 所在的那个 TU）里，虽然逻辑上早已与设备无关，
// 但仍然随 `analysis` 一起编译、一起被 12.8k 行的 TU 拖着。
//
// 抽出来之后：
//   * 新增一种输入格式 = 改这个模块，不碰拟合/振幅/设备代码；
//   * 可以脱离 GPU 单独测（返回值是 STL 容器）；
//   * `Analysis.cu` 少 330 行（7624 行）。
//
// ROOT 输入（TTree/TLorentzVector）经 `ctpwa::rootio::Reader`（rootio C ABI）读取，
// 本模块不直接 include/link ROOT。`.dat` 路径仍是纯标准库实现，不触发 rootio。
//
// 注意：把权重**上传到设备**的 `readWeightsFromFile` 位于 AppSupport.h（P1.5 从
// Analysis.h 迁出）——它返回 `std::vector<double*>`（设备指针），属于 loader/device
// 层，不是纯 io；本模块只保留纯 host 的 `readWeightValuesFromFile`。
#pragma once

#include <Amplitude.cuh>   // LorentzVector
#include <rootio/RootIO.h> // ctpwa::rootio::Reader（可选共享句柄；纯 host 声明）

#include <map>
#include <string>
#include <vector>

// 从 .dat / ROOT 读取四动量。
//   fileinfo      : {类型, 文件名[, TTree 名[, 分支名0..N-1]]}，类型为 "dat" 或 "ROOT"。
//                   ROOT 分支名覆盖需要 fileinfo.size() >= 3 + particleNames.size()。
//   particleNames : **决定每事件行数与行→粒子映射**，并作为 ROOT 默认分支名列表
//                   （调用方传 data_order；实现以该参数为准，不是只读粒子名）。
//   particlelists : 返回 map 的键集合；其中**不在 particleNames 里的名字**被当作
//                   初态合成总动量（调用方传全部粒子名 particles_names）。
//   shared_reader : 可选的、调用方已打开的 ROOT reader。非空且 is_open() 时直接复用
//                   （调用方保证它打开的就是 fileinfo 指定的文件/TTree；本函数不关闭）；
//                   为空或未打开时在本次调用内自行打开并 RAII 关闭。
//                   `.dat` 路径忽略该参数。
// 返回 name -> 每事件四动量；出错时返回已读到的部分（并打印原因），与旧行为一致
// （非抛异常返回约定；不要改成抛异常，除非单独 PR 并同步测试）。
std::map<std::string, std::vector<LorentzVector>> readMomentaFromDat(
    const std::vector<std::string>& fileinfo,
    const std::vector<std::string>& particleNames,
    const std::vector<std::string>& particlelists,
    int nEvents = -1,
    int offset = 0,
    ctpwa::rootio::Reader* shared_reader = nullptr);

// 从 .dat / ROOT 读取权重（纯 host）。
// expected 仅在**常量权重**分支（fileinfo.size()==1）生效（构造 expected 个常量）；
// .dat 与 ROOT 分支返回文件内全部权重（不截断/不补零），长度由调用方校验
// （如 BatchIntegrals 的 h_weights.size() == total_events）。
// shared_reader 语义同 readMomentaFromDat：非空且已打开时复用（调用方保证是同一
// 文件/TTree），否则本次调用内自行打开并 RAII 关闭。
std::vector<double> readWeightValuesFromFile(
    const std::vector<std::string>& fileinfo,
    long expected,
    ctpwa::rootio::Reader* shared_reader = nullptr);
