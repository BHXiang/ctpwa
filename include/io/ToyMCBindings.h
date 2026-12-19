// include/io/ToyMCBindings.h — Phase 3 / G3：独立 ToyMC Python 绑定入口
//
// 由 main.cu 在模块初始化时调用：
//     #include <ToyMCBindings.h>
//     ...
//     bind_toymc(m);
// 前提：DecayInfo / ParameterPlan / RuntimeSpec 等既有类型已在同一 module 注册
// （即在 bind_ctpwa(m) 的类型注册之后调用）。
//
// 暴露：
//   PhaseSpaceBatch / PhaseSpaceSource / GenbodPhaseSpaceSource /
//   TGenPhaseSpaceSource / ToyMC / 模块级 writeMC(decay_or_config, ...) 等；
//   不覆盖既有 analysis.generateMC / analysis.writeMC。
#pragma once

#include <pybind11/pybind11.h>

// 全局命名空间（与 main.cu 的 bind_ctpwa(m) 风格一致；lead 直接调用 bind_toymc(m)）。
void bind_toymc(pybind11::module_& m);
