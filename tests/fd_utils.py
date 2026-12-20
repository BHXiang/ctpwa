"""兼容转发：``fd_utils`` 已迁移到 ``tests/support/fd.py``。

测试请改为 ``from support.fd import ...``；本文件只保留给旧脚本/命令行入口。
"""

from support.fd import *  # noqa: F401,F403
from support.fd import _main  # noqa: F401

if __name__ == "__main__":
    import sys

    sys.exit(_main())
