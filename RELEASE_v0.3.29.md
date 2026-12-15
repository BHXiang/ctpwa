# v0.3.29

## 升级

- **Flatte、GS 等内置共振态线形的 F/dF 改用 forward AD**，默认启用；`CTPWA_AD=0` 可回退到原字节码路径。
- Flatte 支持 1–4 个耦合道（P ≤ 5），GS 为 P = 2；两者要求 L ≤ 3。
- Custom 不启用 AD，仍走符号微分 + 字节码/JIT；本版只把 Custom 的 F/dF/NLL 参数上限从 16 提到 32（Hessian 仍为 16）。
- 修复 P>16 时跨共振 q0/Bf 扰动与梯度 kernel 中的数组越界。

## 背景

项目早期使用 AD；为支持用户自定义公式（Custom DSL），模型求值改为
AST → 符号微分 → 字节码/JIT。本版把内置 Flatte/GS 切回 forward AD，
Custom 保留符号路径，二者按模型类型选择。

## 为什么快

旧路径把符号导数展开成 `aux[]` 字节码，逐事例解释执行；GS 的 `sqrt/log/pow/q0`
展开较长，解释开销明显。forward AD 用 `Dual<P>` 一次求出 F 和全部 `∂F/∂p`，
编译成直线代码，没有字节码分派、栈操作和符号表达式膨胀。

120k 事例 NLL+grad：

| 模型 | 旧路径 | AD | 加速 |
|---|---:|---:|---:|
| Flatte 2ch | 7.22 ms | 2.71 ms | 2.7× |
| Flatte 4ch | 23.14 ms | 3.18 ms | 7.3× |
| GS | 151.81 ms | 3.40 ms | 44.7× |

A/B 与 `CTPWA_AD=0` 一致到 ~1e-16（NLL）/ ~1e-11（梯度）。

## 范围与测试

- 嵌套自由子质量、BWR、Custom 走原路径；Hessian 仍用符号 d²F。
- 多 GPU 不受影响（按 device 独立求值，无跨 GPU AD 状态）。
- 新增 `tests/test_forward_ad.py`；CPU/GPU 全量门禁均通过：
  282 passed, 63 skipped, 1 xfailed。
