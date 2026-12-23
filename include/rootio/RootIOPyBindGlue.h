/* include/rootio/RootIOPyBindGlue.h — pybind11 胶水注册入口（仅扩展构建编译）
 *
 * RootIO.cpp（纯 C++ STL）不依赖 pybind11/libpython；Python builder 回调通过
 * 本头声明的注册函数由扩展初始化路径（src/app/main.cu 的 bind_ctpwa）注入。
 * 纯 C++ 测试二进制不编译 RootIOPyBindGlue.cu，也不调用本函数。
 */
#pragma once

namespace ctpwa::rootio {

/* 把 pybind 回调（import ctpwa.rootio_builder 调 build_descriptor()）注册进 facade。
 * 幂等；由 bind_ctpwa() 在模块初始化时调用一次。 */
void register_rootio_pybind_glue();

}  // namespace ctpwa::rootio
