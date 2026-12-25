/* 转发到包内唯一的 rootio ABI 头（随 wheel 分发的权威副本在 ctpwa/rootio_src/）。
 * facade 与测试通过 <rootio/rootio_abi.h> 引用；rootio.cpp 在缓存编译时使用
 * ctpwa/rootio_src/rootio_abi.h。两者是同一文件，勿分别修改。 */
#pragma once
#include "../../ctpwa/rootio_src/rootio_abi.h"
