// src/app/RootIOPyBindGlue.cu — rootio Python builder 的 pybind11 回调胶水
//
// 单独 TU（只编进 _cpu/_cuda 扩展）：RootIO.cpp 只持纯 C 函数指针，不出现
// pybind11/Python 符号，纯 C++ main() 测试可独立链接。
//
// 回调约定（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3 / §5.7，CONTRACT §5）：
//   * 第一行 pybind11::gil_scoped_acquire：外层即使 gil_scoped_release 也安全；
//   * import ctpwa.rootio_builder -> build_descriptor() -> 填 BuildDescriptor；
//   * 不反向调用 ctpwa::rootio::bind()/ensure_bound()（由 facade 统一绑定）；
//   * 任何失败写入 err 缓冲区并返回非零，不跨 C ABI 抛异常。

#include <RootIOPyBindGlue.h>

#include <rootio/RootIO.h>

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

namespace py = pybind11;

namespace {

void set_err(char* err, size_t errcap, const std::string& message)
{
    if (err == nullptr || errcap == 0) return;
    const size_t n = message.size() < errcap - 1 ? message.size() : errcap - 1;
    if (n > 0) std::memcpy(err, message.data(), n);
    err[n] = '\0';
}

std::string get_str(const py::dict& d, const char* key, bool required)
{
    if (!d.contains(key)) {
        if (!required) return {};
        throw std::runtime_error(std::string("rootio_builder.build_descriptor() result "
                                             "is missing key '") +
                                 key + "'");
    }
    py::object v = d[key];
    if (v.is_none()) {
        if (!required) return {};
        throw std::runtime_error(std::string("rootio_builder.build_descriptor() key '") +
                                 key + "' is None (expected str)");
    }
    if (!py::isinstance<py::str>(v)) {
        throw std::runtime_error(std::string("rootio_builder.build_descriptor() key '") +
                                 key + "' must be a str");
    }
    return v.cast<std::string>();
}

int get_int(const py::dict& d, const char* key, int fallback)
{
    if (!d.contains(key)) return fallback;
    py::object v = d[key];
    if (v.is_none()) return fallback;
    if (py::isinstance<py::bool_>(v) || !py::isinstance<py::int_>(v)) {
        throw std::runtime_error(std::string("rootio_builder.build_descriptor() key '") +
                                 key + "' must be an int");
    }
    try {
        return v.cast<int>();
    } catch (const py::cast_error&) {
        throw std::runtime_error(std::string("rootio_builder.build_descriptor() key '") +
                                 key + "' is out of int range");
    }
}

int py_builder_cb(ctpwa::rootio::BuildDescriptor* out, char* err, size_t errcap)
{
    pybind11::gil_scoped_acquire gil;
    try {
        if (out == nullptr) {
            set_err(err, errcap, "rootio builder callback: null descriptor output");
            return 1;
        }
        py::object module = py::module_::import("ctpwa.rootio_builder");
        py::object result = module.attr("build_descriptor")();
        if (!py::isinstance<py::dict>(result)) {
            const std::string type_name =
                py::str(py::type::of(result).attr("__name__")).cast<std::string>();
            throw std::runtime_error(
                "ctpwa.rootio_builder.build_descriptor() must return a dict, got '" +
                type_name + "'");
        }
        const py::dict d = result.cast<py::dict>();

        ctpwa::rootio::BuildDescriptor desc;
        desc.so_path = get_str(d, "so_path", true);
        desc.root_prefix = get_str(d, "root_prefix", true);
        desc.root_libdir = get_str(d, "root_libdir", true);
        desc.root_version = get_str(d, "root_version", true);
        desc.abi_version = get_str(d, "abi_version", true);
        desc.backend = get_str(d, "backend", true);
        desc.endpoint = get_str(d, "endpoint", false);
        desc.helper_log = get_str(d, "helper_log", false);
        desc.protocol_version = get_int(d, "protocol_version", 1);
        desc.abi_major = get_int(d, "abi_major", 2);
        *out = std::move(desc);
        return 0;
    } catch (py::error_already_set& e) {
        set_err(err, errcap,
                std::string("ctpwa.rootio_builder.build_descriptor() raised a Python "
                            "exception: ") +
                    e.what());
        return 1;
    } catch (const std::exception& e) {
        set_err(err, errcap,
                std::string("rootio builder callback failed: ") + e.what());
        return 1;
    } catch (...) {
        set_err(err, errcap, "rootio builder callback failed: unknown exception");
        return 1;
    }
}

}  // namespace

namespace ctpwa::rootio {

void register_rootio_pybind_glue()
{
    register_builder_callback(&py_builder_cb);
}

}  // namespace ctpwa::rootio
