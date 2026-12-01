// tests/cpu_backend/test_event_counts.cpp — 跨卡计数与 Σw 的纯 host 部分（阶段 4.3）
#include <EventCounts.h>

#include <cstdio>
#include <vector>

static int failures = 0;
static void check(bool ok, const char* what)
{
    if (!ok) { std::printf("  ❌ %s\n", what); ++failures; }
    else     { std::printf("  ✅ %s\n", what); }
}

int main()
{
    std::printf("[test_event_counts]\n");

    // 单卡
    {
        auto c = ctpwa::countEvents({{100, 20, 5}});
        check(c.phsp == 100 && c.data == 20 && c.bkg == 5 && c.n_gpus == 1,
              "单卡计数");
        check(c.total() == 125, "total() = 三类之和");
    }
    // 多卡求和
    {
        auto c = ctpwa::countEvents({{100, 20, 5}, {50, 10, 0}});
        check(c.phsp == 150 && c.data == 30 && c.bkg == 5, "多卡按类求和");
    }
    // 缺字段的卡（只有 {nPhsp}）不应越界
    {
        auto c = ctpwa::countEvents({{7}, {3, 4}});
        check(c.phsp == 10 && c.data == 4 && c.bkg == 0, "缺字段按 0 处理");
    }
    // 无权重时 Σw = 事件数
    {
        const std::vector<std::vector<int>> ev = {{100, 0, 0}, {50, 0, 0}};
        const std::vector<double*> no_w(2, nullptr);
        check(ctpwa::totalPhspWeight(ev, no_w) == 150.0, "无权重 → Σw = nPhsp");
    }
    // totalWeightSum：无权重按事件数、slot 区分数据/本底
    {
        const std::vector<std::vector<int>> ev = {{100, 20, 5}, {50, 10, 7}};
        const auto no_w = ctpwa::absentWeights(ev.size());
        check(ctpwa::totalWeightSum(ev, no_w, 0) == 150.0, "Σw(phsp) 无权重 = 150");
        check(ctpwa::totalWeightSum(ev, no_w, 1) == 30.0,  "Σw(data) 无权重 = 30");
        check(ctpwa::totalWeightSum(ev, no_w, 2) == 12.0,  "Σw(bkg) 无权重 = 12");
        check(no_w.size() == 2 && no_w[0] == nullptr, "absentWeights 全空");
    }
    // residentEventsPerGpu：流式模式下 phsp 不计入常驻
    {
        const std::vector<std::vector<int>> ev = {{100, 20, 5}, {50, 10, 7}};
        auto r_all = ctpwa::residentEventsPerGpu(ev, false);
        auto r_str = ctpwa::residentEventsPerGpu(ev, true);
        check(r_all[0] == 125 && r_all[1] == 67, "常驻(全驻留) = 三类之和");
        check(r_str[0] == 25 && r_str[1] == 17, "常驻(流式) = data+bkg");
    }

    // 空输入
    {
        check(ctpwa::countEvents({}).phsp == 0, "空布局 → 0");
        check(ctpwa::totalPhspWeight({}, {}) == 0.0, "空布局 → Σw = 0");
    }

    if (failures) { std::printf("[test_event_counts] %d 项失败\n", failures); return 1; }
    std::printf("[test_event_counts] all checks passed\n");
    return 0;
}
