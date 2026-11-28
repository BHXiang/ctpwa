// include/FitWorkspace.h — NLL 单次 forward 的临时设备工作区
//
// 目前只收纳 d_P_vec 与二次型标量；跨 analysis 复用的静态梯度缓冲仍由原路径管理。
// 这样先把异常路径的手动释放收拢，后续再迁移持久 workspace。
#pragma once

#include <DevBuffer.h>
#include <ComplexType.h>

namespace ctpwa {

struct FitWorkspace {
    DevBuffer<ctComplex> d_P_vec;
    DevBuffer<ctPhspReal> d_phsp_r;
    DevBuffer<ctPhspReal> d_phsp_i;

    void clear()
    {
        d_phsp_i.reset();
        d_phsp_r.reset();
        d_P_vec.reset();
    }
};

}  // namespace ctpwa
