#!/usr/bin/env python
from setuptools import setup, find_packages
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
from setuptools.command.build_py import build_py as _build_py
import datetime
import os
import subprocess

# 获取环境变量中的路径
conda_prefix = os.environ.get("CONDA_PREFIX")
cuda_dir = os.environ.get("CUDA_HOME")
project_dir = os.path.dirname(os.path.abspath(__file__))


def _write_build_info_header():
    """生成编译期构建标识（git 短哈希 + UTC 构建时间）。

    用生成头而不是 -D 宏，避免 ninja/nvcc 对字符串宏引号的转义差异；该目录
    只加入 include_dirs，不进入源码树。
    """
    rev = "unknown"
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_dir, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=project_dir, stderr=subprocess.DEVNULL, text=True).strip()
        if dirty:
            rev += "-dirty"
    except Exception:
        pass
    build_time = os.environ.get("CTPWA_BUILD_TIME")
    if not build_time:
        build_time = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
    gen_dir = os.path.join(project_dir, "build", "generated")
    os.makedirs(gen_dir, exist_ok=True)
    path = os.path.join(gen_dir, "ctpwa_build_info.h")
    with open(path, "w", encoding="utf-8") as f:
        f.write("// 自动生成：setup.py；不要手改。\n")
        f.write("#pragma once\n")
        f.write(f'#define CTPWA_GIT_REVISION "{rev}"\n')
        f.write(f'#define CTPWA_BUILD_TIME "{build_time}"\n')
    return gen_dir


_BUILD_INFO_DIR = _write_build_info_header()


class ForceBuildExtension(BuildExtension):
    """多文件编译构建扩展（不再每次清 build_temp，ninja 跟踪依赖）。"""
    def run(self):
        super().run()


# ============================================================================
# rootio helper（最小 C++ 常驻 daemon，不链接 ROOT / Python / torch）
#   随 wheel 分发到 ctpwa/bin/ctpwa-rootio-helper；只 dlopen 运行期编译的
#   _rootio.so。与 ROOT 版本无关，ROOT 升级后复用同一 helper 二进制。
# ============================================================================
_ROOTIO_HELPER_SRC = os.path.join(project_dir, "src", "rootio", "helper_main.cpp")
_ROOTIO_HELPER_OUT = os.path.join(project_dir, "ctpwa", "bin", "ctpwa-rootio-helper")
_ROOTIO_HELPER_DEPS = [
    _ROOTIO_HELPER_SRC,
    os.path.join(project_dir, "include", "rootio", "RootIOProtocol.h"),
    os.path.join(project_dir, "include", "rootio", "rootio_abi.h"),
    os.path.join(project_dir, "ctpwa", "rootio_src", "rootio_abi.h"),
]


def build_rootio_helper():
    """构建 ctpwa/bin/ctpwa-rootio-helper（幂等；源文件不存在时跳过并提示）。"""
    if not os.path.isfile(_ROOTIO_HELPER_SRC):
        print("[ctpwa] 跳过 rootio helper：缺少 %s（尚未实现？）" % _ROOTIO_HELPER_SRC)
        return None
    if os.path.isfile(_ROOTIO_HELPER_OUT):
        out_mtime = os.path.getmtime(_ROOTIO_HELPER_OUT)
        deps_mtime = max(
            [os.path.getmtime(p) for p in _ROOTIO_HELPER_DEPS if os.path.isfile(p)] or [0]
        )
        if out_mtime >= deps_mtime:
            return _ROOTIO_HELPER_OUT
    os.makedirs(os.path.dirname(_ROOTIO_HELPER_OUT), exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    cmd = [
        cxx, "-std=c++17", "-O2", "-pthread",
        "-I" + os.path.join(project_dir, "include"),
        "-I" + os.path.join(project_dir, "include", "rootio"),
        "-I" + os.path.join(project_dir, "ctpwa", "rootio_src"),
        _ROOTIO_HELPER_SRC,
        "-o", _ROOTIO_HELPER_OUT,
        "-ldl",
    ]
    print("[ctpwa] 构建 rootio helper: %s" % _ROOTIO_HELPER_OUT)
    try:
        subprocess.run(cmd, check=True, cwd=project_dir)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(
            "[ctpwa] rootio helper 构建失败（需要 g++/CXX）：%s" % e
        ) from e
    return _ROOTIO_HELPER_OUT


class BuildPyWithRootIOHelper(_build_py):
    """在打包 package_data 之前构建 helper，确保 wheel 内带 ctpwa/bin 二进制。"""
    def run(self):
        build_rootio_helper()
        super().run()


class BuildExtWithRootIOHelper(ForceBuildExtension):
    """inplace / build_ext 时同时保证 source 树 ctpwa/bin/ctpwa-rootio-helper 存在。"""
    def run(self):
        build_rootio_helper()
        super().run()


# 获取当前 CUDA 环境支持的 SM 架构，生成 gencode 编译选项
# 测试构建打开 libstdc++ 的边界断言：std::vector::operator[] 越界会直接 abort，
# 而不是静默读相邻内存（v0.3.25 那个 B̄ 越界就是这么漏过去的）。
# 发布构建默认关闭，避免额外开销。
_GLIBCXX_ASSERT = os.environ.get("CTPWA_GLIBCXX_ASSERTIONS", "0") == "1"
_GLIBCXX_ASSERT_FLAGS = ["-D_GLIBCXX_ASSERTIONS"] if _GLIBCXX_ASSERT else []


def get_cuda_gencode_flags():
    """检测当前 nvcc 支持的 SM 架构，只对存在的架构生成 -gencode 选项"""
    # 期望支持的目标架构（主版本号对应 compute capability）
    desired_sm = [70, 75, 80, 86, 89, 90, 100, 120]
    # desired_sm = [120]

    try:
        output = subprocess.check_output(
            ["nvcc", "--list-gpu-arch"], universal_newlines=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        # nvcc 不可用时返回空
        return []

    # 解析 nvcc --list-gpu-arch 输出，提取 compute_XX 中的 XX
    available = set()
    for line in output.strip().split("\n"):
        line = line.strip()
        if line.startswith("compute_"):
            try:
                available.add(int(line.split("_")[1]))
            except ValueError:
                continue

    flags = []
    for sm in desired_sm:
        if sm in available:
            flags.append(f"-gencode=arch=compute_{sm},code=sm_{sm}")

    if not flags:
        # 全部都不支持时，回退到最高的一个可用架构
        if available:
            max_sm = max(available)
            flags.append(f"-gencode=arch=compute_{max_sm},code=sm_{max_sm}")

    return flags


# ============================================================================
# 构建哪些后端
#   CTPWA_BACKEND=both (默认)  同时编 _cuda.so 与 _cpu.so（发布用）
#   CTPWA_BACKEND=cuda         只编 GPU 后端（本地开发快）
#   CTPWA_BACKEND=cpu          只编 CPU 后端（无卡机器 / 只在本地调试 CPU）
#
# 产物是 Python 包 ctpwa/：
#   ctpwa/__init__.py    门面：import 时探测并挑选后端
#   ctpwa/_cuda.so       GPU 后端
#   ctpwa/_cpu.so        CPU 后端
# 两者互斥加载（见 ctpwa/__init__.py），所以同名符号不会互相干扰。
# ============================================================================
_RAW_BACKENDS = os.environ.get("CTPWA_BACKEND", "both").strip().lower()
if _RAW_BACKENDS in ("both", "", "all"):
    BACKENDS = ["cuda", "cpu"]
elif _RAW_BACKENDS in ("cuda", "cpu"):
    BACKENDS = [_RAW_BACKENDS]
else:
    raise SystemExit(
        f"CTPWA_BACKEND={_RAW_BACKENDS!r} 无效；只能是 'both' | 'cuda' | 'cpu'")

# ---- 分配台账（仅开发/测试构建）----
# `include/device/AllocWrap.h` 把 cudaMalloc/cudaFree 改名成记账版本，供
# tests/test_device_leak.py 用"存活分配个数"检测泄漏。它是**测试设施**，不该进
# 发布产物：一来没必要，二来会给 wheel 构建多带两个编译器开关（nvcc 的
# --pre-include 在 CUDA 12.9 上还没验证过）。所以默认关闭，需要时：
#     CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda python setup.py build_ext --inplace
# CPU 后端的台账（src/device/Backend.cpp 的 alloc/dealloc）不受影响，始终可用。
_LEDGER_ON = os.environ.get("CTPWA_ALLOC_LEDGER") == "1"
_ALLOC_LEDGER_HEADER = os.path.join(project_dir, "include", "device", "AllocWrap.h")
_ALLOC_LEDGER_CXX_FLAGS = (
    ["-DCTPWA_ALLOC_LEDGER", "-include", _ALLOC_LEDGER_HEADER] if _LEDGER_ON else [])
_ALLOC_LEDGER_NVCC_FLAGS = (
    ["-DCTPWA_ALLOC_LEDGER", "--pre-include=" + _ALLOC_LEDGER_HEADER] if _LEDGER_ON else [])

# ---- 源文件清单 ----
# P1（真 TU）：DeviceManager / Config / PhaseSpace / Info / ResModel / Resonance
# 已是独立翻译单元，各自编译（此前由 main.cu 以 #include "*.cu" 文本内联）。
# 仍然内联的只有 Analysis.cu —— 它没有头文件（analysis 类只给 pybind 绑定用），
# 由 main.cu 包含。**不要**把 Analysis.cu 列在这里（会重复符号）。
# Backend.cpp 两种后端共用（内部按 CTPWA_HAS_CUDA 分流）。
SOURCES_CORE = [
    "src/app/main.cu",
    "src/amplitude/Amplitude.cu",
    "src/fit/ComputeHessian.cu",
    "src/amplitude/AmpGen.cu",
    "src/fit/EventCounts.cu",
    "src/fit/ComputeNLL.cu",
    "src/fit/ComputeResults.cu",
    "src/fit/ComputeBF.cu",
    "src/output/Figure.cu",
    "src/parameters/Parameters.cu",
    "src/model/CustomExpr.cu",
    "src/model/JITCustom.cu",
    # P1：原 main.cu 内联的 6 个 host 侧文件，现各自成 TU
    "src/device/AllocLedger.cu",
    "src/device/DeviceManager.cu",
    "src/config/Config.cu",
    "src/config/ParameterPlan.cu",  # M1：ParameterPlan 纯 host 派生算法
    "src/config/CouplingMatrix.cu", # M1 底座：耦合矩阵宿主实现（纯 host）
    "src/config/ModelHost.cu",      # M1 底座：Amp2BD/SL/全同组单份推导（纯 host）
    "src/runtime/ExecutionPlan.cu", # M2/2A：RuntimeSpec/BatchExecutionPlan
    "src/runtime/AmpProgram.cu",    # M2/2A：不可变 host 振幅程序
    "src/runtime/Runtime.cu",       # M2/2A：AmplitudeRuntime/AmpEvaluator/RuntimeBuilder
    "src/io/RejectionSampler.cu",
    "src/io/GPUBatchSampler.cu",   # PR3：内部 GPU mask/compaction 舍选（host 语义参考在 RejectionSampler）
    "src/io/ToyMC.cu",          # DIYMC 生成编排（与 analysis 解耦）
    "src/io/PhaseSpaceSource.cu",   # Phase 3：PhaseSpaceSource/PhaseSpaceBatch（GENBOD）
    "src/io/TGenPhaseSpaceSource.cu",  # Phase 3：ROOT TGenPhaseSpace 适配器
    "src/io/EventWriter.cu",         # Phase 3：事件写出（仅依赖末态顺序）
    "src/io/ToyMCBindings.cu",       # Phase 3：独立 ToyMC/PhaseSpaceSource Python 绑定
    "src/io/IntensityEvaluator.cu",
    "src/io/PhaseSpace.cu",
    "src/config/Info.cu",
    "src/model/ResModel.cu",
    "src/model/Resonance.cu",
    "src/amplitude/PermTopology.cu",   # P3：置换拓扑（纯 host）
    "src/config/DecayDesc.cu",      # P3：Amp2BD 实现（纯 host）
    "src/io/DataReader.cu",     # P4：数据文件读取（纯 host）
    "src/fit/MatrixStats.cu",    # P4：矩阵统计（纯张量数学）
    "src/fit/MatrixIntegrator.cu", # P4：干涉矩阵积分
    "src/fit/PhspGramBuild.cu",
    "src/fit/PhspGram.cu",       # P4：phsp Gram → 干涉矩阵
    "src/fit/MatrixErrors.cu",   # P4：干涉矩阵统计误差
    "src/output/SLAmpsIO.cu",       # P4：SL 振幅表导出
    "src/fit/TruthIntegrals.cu", # P4：产生侧分波积分
    "src/fit/BatchIntegrals.cu", # P4：分批全样本积分
    "src/fit/FitFractions.cu",   # P4：份额/效率/按样本矩阵
    "src/amplitude/Polarization.cu",   # P4：初态极化索引映射（纯 host）
    "src/fit/HessianContrib.cu", # P4：单段 Hessian 贡献
    "src/fit/CouplingHessian.cu", # P4：耦合方向 Hessian
    "src/fit/FullHessian.cu",    # P4：统一 Hessian（685 行）
    "src/fit/Objective.cu",      # Phase 4：Objective/LikelihoodTerm（value/grad/Hessian）
    "src/output/OutputWorkspace.cu",
    "src/output/RootResultWriter.cu",
    # rootio v2：主程序侧 facade + helper RPC 客户端 + in-process backend。
    # 纯 host C++（无 ROOT / torch / pybind 依赖）；真正 ROOT I/O 在运行期
    # 按目标 ROOT 现场编译的 _rootio.so 里（默认经常驻 helper 进程）。
    "src/rootio/RootIO.cpp",
    "src/rootio/RootIOBackendHelper.cpp",
    "src/rootio/RootIOBackendInprocess.cpp",
    # pybind 胶水单独 TU：只注册 C 回调（RootIO.cpp 本身不含 libpython/pybind）
    "src/app/RootIOPyBindGlue.cu",
    "src/app/AnalysisWrite.cu",   # P4：writeResult / writeInterfResult（1836 行）
    "src/app/ResultBuilder.cu",   # P4：writeResult 的结果构建/直方图填充
    "src/app/Initialize.cu",     # P4：initialize / initializeDecayChains / getIntensity
    "src/app/AnalysisMethods.cu", # P4：剩余成员实现（装配层）
    "src/app/AnalysisObjective.cu", # Phase 4：analysis 的 ModelObjectiveBackend 适配器
    "src/app/ObjectiveBindings.cu", # Phase 4：Objective/LikelihoodTerm Python 绑定
    "src/app/EventData.cu",      # M2/2B：不可变数据侧状态（权重/四动量/布局/Σw）
    "src/app/AnalysisState.cu",  # M2/2B：θ/A/Gram 两级同步与 FitSnapshot
]
SOURCES_BACKEND = ["src/device/Backend.cpp", "src/device/JitStubs_cpu.cpp"]

# CPU 后端不编译 JITCustom.cu（NVRTC 运行时 JIT，无 CPU 对应物）。
# ComputeHessian.cu 会编译，但其 T3 块归约 kernel 尚未移植（P3），
# CPU 侧调用会经 ctpwa::not_implemented() 明确失败。
SOURCES_CPU = [s for s in SOURCES_CORE if not s.endswith("JITCustom.cu")]


def _existing_dirs(paths):
    return [p for p in paths if p and os.path.isdir(p)]


# 复数精度（cxx 与 nvcc 必须一致：ComplexType.h 同时被 .cu 与 .cpp 包含）
if os.environ.get("CTPWA_COMPLEX", "double") != "float" and \
        os.environ.get("CTPWA_DOUBLE_COMPLEX", "1") != "0":
    define_complex = ["-DCTPWA_DOUBLE_COMPLEX"]
else:
    define_complex = []


# CPU 构建必须把 .cu 交给 C++ 编译器。gcc 只按扩展名判语言，而 -x c++ 无法经由
# extra_compile_args 生效（distutils 把 extra args 放在源文件之后）。因此生成一层
# "影子源文件" build/cpu_src/<name>.cpp, 其内容只有一行 #include "<绝对路径>.cu"。
# 被包含文件内的 #include "xxx.cu" 仍按原目录解析，不影响内联结构。
def make_cpu_shadow_sources(sources):
    out_dir = os.path.join(project_dir, "build", "cpu_src")
    os.makedirs(out_dir, exist_ok=True)
    shadow = []
    for src in sources:
        base = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(out_dir, base + ".cpp")
        content = ("// auto-generated by setup.py (CPU backend)\n"
                   '#include "%s"\n' % os.path.abspath(src))
        # 只在内容变化时写：无条件写会更新 mtime，ninja 因此每次都全量重编。
        # 单 TU 时代这不是瓶颈（本来就一个大文件），P1 拆成真 TU 之后它就是
        # 增量编译的唯一天花板——改一个 .cu 却重编 17 个。
        same = False
        try:
            with open(dst, encoding="utf-8") as f:
                same = f.read() == content
        except OSError:
            same = False
        if not same:
            with open(dst, "w", encoding="utf-8") as f:
                f.write(content)
        shadow.append(dst)
    return shadow


def _torch_bits():
    """torch 的头文件/库/ABI 版本（纯 Extension 不走 torch 构建机制，需自己接）。"""
    import torch  # noqa: E402
    from torch.utils.cpp_extension import include_paths as _inc
    from torch.utils.cpp_extension import library_paths as _libs
    from torch.utils.cpp_extension import TORCH_LIB_PATH as _libpath

    abi = "1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"
    return _inc(), list(_libs()), _libpath, abi


def make_cuda_extension():
    from torch.utils.cpp_extension import CUDAExtension

    # 头文件目录。CUDA 13 起 thrust 位于 targets/<arch>/include/cccl，
    # 而 src/Backend.cpp 由 g++ 编译且包含 ComplexType.h（用到 thrust::complex），
    # 所以这些路径必须显式给全（nvcc 自己知道，g++ 不知道）。
    cuda_inc = _existing_dirs([
        os.path.join(cuda_dir, "include") if cuda_dir else "",
        os.path.join(cuda_dir, "targets/x86_64-linux/include") if cuda_dir else "",
        os.path.join(cuda_dir, "targets/x86_64-linux/include/cccl") if cuda_dir else "",
        os.path.join(cuda_dir, "targets/aarch64-linux/include") if cuda_dir else "",
        os.path.join(cuda_dir, "targets/aarch64-linux/include/cccl") if cuda_dir else "",
    ])

    # JIT 运行时 NVRTC 直接链 CUDA_HOME 的 libnvrtc（与 nvcc 同版本）。
    return CUDAExtension(
        name="ctpwa._cuda",
        sources=SOURCES_CORE + SOURCES_BACKEND,
        include_dirs=[
            _BUILD_INFO_DIR,
            os.path.join(project_dir, "include"),
            os.path.join(project_dir, "include", "config"),
            os.path.join(project_dir, "include", "runtime"),
            os.path.join(project_dir, "include", "model"),
            os.path.join(project_dir, "include", "device"),
            os.path.join(project_dir, "include", "amplitude"),
            os.path.join(project_dir, "include", "parameters"),
            os.path.join(project_dir, "include", "fit"),
            os.path.join(project_dir, "include", "io"),
            os.path.join(project_dir, "include", "output"),
            os.path.join(project_dir, "include", "app"),
            os.path.join(project_dir, "include", "rootio"),
            *cuda_inc,
            *([os.path.join(conda_prefix, "include")] if conda_prefix else []),
            "/usr/local/include",   # CI 静态 yaml-cpp
        ],
        library_dirs=[
            os.path.join(cuda_dir, "lib64"),
            os.path.join(cuda_dir, "lib64", "stubs"),
            *([os.path.join(conda_prefix, "lib")] if conda_prefix else []),
            *([os.path.join(conda_prefix, "lib/python3.12/site-packages/torch/lib")]
              if conda_prefix else []),
            "/usr/local/lib",       # CI 静态 yaml-cpp
        ],
        libraries=[
            "yaml-cpp",
            "dl",
            "cudart", "cublas", "nvrtc", "cuda",
        ],
        extra_compile_args={
            "cxx": [
                "-fPIC", "-std=c++17", "-pthread",
                *_GLIBCXX_ASSERT_FLAGS,
                "-D_GLIBCXX_USE_CXX11_ABI=1",
                "-DCTPWA_BACKEND_CUDA",
                "-DCTPWA_MODULE_CUDA",
                # 分配台账：把 cudaMalloc/cudaFree 改名为带记账的版本
                # （链接期 --wrap 对 nvcc TU 无效，实测过）
                *_ALLOC_LEDGER_CXX_FLAGS,
                *define_complex,
            ],
            "nvcc": [
                "-rdc=true",
                "--expt-relaxed-constexpr",
                "-std=c++17",
                "--extended-lambda",
                "-DCTPWA_BACKEND_CUDA",
                "-DCTPWA_MODULE_CUDA",
                *_ALLOC_LEDGER_NVCC_FLAGS,
                *define_complex,
            ],
            "nvcc_dlink": ["-dlink"],
        },
        extra_link_args=["-pthread", "-Wl,--no-as-needed"],
    )


def make_cpu_extension():
    from setuptools import Extension

    torch_inc, torch_libdirs, torch_libpath, torch_abi = _torch_bits()

    # 设计约束：**不依赖任何外部数值库**（无 OpenBLAS / MKL / Eigen）。
    # BLAS 形状全部由 src/Backend.cpp 的 hw:: 自实现，保证 wheel 在任何 x86_64
    # 机器上都能跑，不会因为 BLAS ABI / 线程嵌套出问题。
    return Extension(
        name="ctpwa._cpu",
        sources=make_cpu_shadow_sources(SOURCES_CPU + SOURCES_BACKEND),
        include_dirs=[
            _BUILD_INFO_DIR,
            # CUDA Runtime / cuBLAS / thrust / cub 的 CPU 垫片。必须排在 include/ 之前。
            os.path.join(project_dir, "include", "cpu_shims"),
            os.path.join(project_dir, "include"),
            os.path.join(project_dir, "include", "config"),
            os.path.join(project_dir, "include", "runtime"),
            os.path.join(project_dir, "include", "model"),
            os.path.join(project_dir, "include", "device"),
            os.path.join(project_dir, "include", "amplitude"),
            os.path.join(project_dir, "include", "parameters"),
            os.path.join(project_dir, "include", "fit"),
            os.path.join(project_dir, "include", "io"),
            os.path.join(project_dir, "include", "output"),
            os.path.join(project_dir, "include", "app"),
            os.path.join(project_dir, "include", "rootio"),
            *torch_inc,
            *([os.path.join(conda_prefix, "include")] if conda_prefix else []),
            "/usr/local/include",
        ],
        library_dirs=[
            *torch_libdirs,
            *([os.path.join(conda_prefix, "lib")] if conda_prefix else []),
            "/usr/local/lib",
        ],
        libraries=[
            "yaml-cpp",
            "dl",
            # torch 运行时（pybind11 里 return at::Tensor 需要）。
            # 这 4 个库在 cpu / cu126 两种 torch 发行版里都存在，故本 .so 在
            # 无 CUDA 的机器上同样能加载（已用 nm -D 确认零 CUDA 符号引用）。
            "torch", "torch_cpu", "torch_python", "c10",
        ],
        extra_compile_args=[
            "-fPIC", "-std=c++17", "-O3", "-fopenmp", "-pthread",
            *_GLIBCXX_ASSERT_FLAGS,
            f"-D_GLIBCXX_USE_CXX11_ABI={torch_abi}",
            "-DCTPWA_BACKEND_CPU",
            "-DCTPWA_MODULE_CPU",
            "-DCTPWA_DOUBLE_COMPLEX",   # CPU 后端固定 double（float 档位是为省显存）
        ],
        extra_link_args=[
            "-fopenmp",
            "-pthread",
            "-Wl,--no-as-needed",
            f"-Wl,-rpath,{torch_libpath}",
        ],
    )


ext_modules = []
if "cuda" in BACKENDS:
    ext_modules.append(make_cuda_extension())
if "cpu" in BACKENDS:
    ext_modules.append(make_cpu_extension())
print("[ctpwa] 构建后端: %s" % ", ".join(BACKENDS))

# long_description 读 README.md（PyPI 页面渲染用）
try:
    with open(os.path.join(project_dir, "README.md"), encoding="utf-8") as _f:
        _long_desc = _f.read()
except Exception:
    _long_desc = "A CUDA-Torch partial wave analysis package for high-energy physics"

setup(
    name="ctpwa",
    version="0.3.31rc2",
    author="Benhou Xiang",
    description="CUDA-Torch Partial Wave Analysis",
    long_description=_long_desc,
    long_description_content_type="text/markdown",
    packages=["ctpwa"],
    py_modules=["ctpwa_rootio_runtime"],
    package_data={
        "ctpwa": [
            "rootio_src/*.cpp",
            "rootio_src/*.h",
            "bin/ctpwa-rootio-helper",
        ],
    },
    entry_points={
        "console_scripts": [
            "ctpwa-rootio-runtime = ctpwa_rootio_runtime:main",
        ],
    },
    ext_modules=ext_modules,
    cmdclass={
        # ForceBuildExtension: 清 build_temp 强制全量重编 + ninja 依赖跟踪。
        # 单文件架构（main.cu #include 全部 .cu）下 setuptools 增量编译不跟踪
        # include 依赖（use_ninja=False 时改 .cu 不触发重编），会链接新旧混合
        # 的 .so（实测 Hessian 慢 27×）。清空后每次全量编译，保证产物一致。
        "build_ext": BuildExtWithRootIOHelper.with_options(
            use_ninja=True,
            no_python_abi_suffix=True,  # 不添加 Python ABI 后缀
        ),
        "build_py": BuildPyWithRootIOHelper,
    },
    install_requires=[
        "numpy>=1.20.0",
        "pyyaml>=5.4.0",
    ],
    python_requires=">=3.7",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
    ],
)
