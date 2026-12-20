"""ctpwa 测试共享支撑层（见 doc/pytest-development-guide.md §9.1）。

约定：测试代码不复制私有 helper，路径/参数/ROOT/FD/账本/静态审计/性能/产物
统一从这里取。模块本身不写仓库文件、不在 import 期做重活。
"""
