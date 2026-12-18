// include/runtime/MemoryLedger.h — Fit/Resident 内存账本（M2 / Phase 2C、INV-05）
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §5 P2C.2/P2C.4、INV-05）：
//   * 由 FitExecutionPlan 构造：按 (device, region) 记录 planned 字节与 exact/budget
//     属性；实际分配完成后由调用方 record(region, device, actual)；
//   * verify()：exact 区域必须已记录且 actual == planned（不相等抛
//     std::runtime_error）；budget 区域若已记录则要求 actual <= planned（超出抛错）；
//     未记录的 budget 区域跳过（尚不可观测/未执行该路径），未记录的 exact 区域抛错；
//   * 只做纯 host 记账（无 torch/CUDA/设备调用）；可默认构造/拷贝/赋值，便于
//     analysis 把它作为可重置成员。
//
// 用法：
//   ctpwa::MemoryLedger ledger(fit_plan);
//   ledger.record("resident_a", 0, actual_resident_a_bytes);
//   ...
//   ledger.verify();                  // 不满足抛 std::runtime_error
//   auto rows = ledger.to_rows();     // 汇总/测试/日志
//
// 注意：region 名与 FitExecutionPlan::per_gpu[g].regions[i].name 一致；device 为
// per_gpu 下标（0..n_gpus-1）。重复 record 同一 (region, device) 时以最后一次为准。
#pragma once

#include <runtime/ExecutionPlan.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

// 账本一行：一条 (device, region) 的预算与实际记录。recorded=false 表示尚未记录
// 实际值（actual=0 仅占位）。
struct MemoryLedgerRow {
    int device = -1;
    std::string region;
    std::size_t planned = 0;
    std::size_t actual = 0;
    bool exact = false;
    bool recorded = false;
};

class MemoryLedger {
public:
    MemoryLedger() = default;
    explicit MemoryLedger(const FitExecutionPlan& plan) { reset(plan); }

    // 从计划重建全部行（清空既有记录）。重复 region 名视为计划错误，抛错。
    void reset(const FitExecutionPlan& plan)
    {
        rows_.clear();
        for (std::size_t gi = 0; gi < plan.per_gpu.size(); ++gi) {
            const GpuMemoryPlan& gpu = plan.per_gpu[gi];
            for (const RegionBudget& r : gpu.regions) {
                MemoryLedgerRow row;
                row.device = gpu.device >= 0 ? gpu.device : static_cast<int>(gi);
                row.region = r.name;
                row.planned = r.bytes;
                row.exact = r.exact;
                for (const auto& prev : rows_) {
                    if (prev.device == row.device && prev.region == row.region)
                        throw std::runtime_error(
                            "MemoryLedger::reset: duplicate region '" + row.region +
                            "' on device " + std::to_string(row.device));
                }
                rows_.push_back(std::move(row));
            }
        }
    }

    // 记录某设备某区域的实际分配字节。未在计划中声明的 (region, device) 抛错
    // （防止拼写错误导致对账静默漏项）。
    void record(const std::string& region, int device, std::size_t actual)
    {
        for (MemoryLedgerRow& row : rows_) {
            if (row.device == device && row.region == region) {
                row.actual = actual;
                row.recorded = true;
                return;
            }
        }
        throw std::runtime_error(
            "MemoryLedger::record: unknown region '" + region + "' on device " +
            std::to_string(device));
    }

    // 按 exact/budget 规则对账；不满足抛 std::runtime_error。
    void verify() const
    {
        for (const MemoryLedgerRow& row : rows_) {
            const std::string where =
                "region '" + row.region + "' on device " + std::to_string(row.device);
            if (!row.recorded) {
                if (row.exact)
                    throw std::runtime_error(
                        "MemoryLedger::verify: exact " + where +
                        " has no recorded actual (planned=" +
                        std::to_string(row.planned) + ")");
                continue;
            }
            if (row.exact) {
                if (row.actual != row.planned)
                    throw std::runtime_error(
                        "MemoryLedger::verify: exact " + where +
                        " mismatch (planned=" + std::to_string(row.planned) +
                        ", actual=" + std::to_string(row.actual) + ")");
            } else if (row.actual > row.planned) {
                throw std::runtime_error(
                    "MemoryLedger::verify: " + where + " actual (" +
                    std::to_string(row.actual) + ") exceeds planned budget (" +
                    std::to_string(row.planned) + ")");
            }
        }
    }

    std::vector<MemoryLedgerRow> to_rows() const { return rows_; }

    std::size_t plannedTotal() const
    {
        std::size_t sum = 0;
        for (const MemoryLedgerRow& row : rows_) sum += row.planned;
        return sum;
    }

    // 已记录区域的实际字节总和（未记录区域按 0 计；用于诊断/测试）。
    std::size_t actualTotal() const
    {
        std::size_t sum = 0;
        for (const MemoryLedgerRow& row : rows_) {
            if (row.recorded) sum += row.actual;
        }
        return sum;
    }

    bool hasActual(const std::string& region, int device) const
    {
        for (const MemoryLedgerRow& row : rows_) {
            if (row.device == device && row.region == region)
                return row.recorded;
        }
        return false;
    }

    bool allRecorded() const
    {
        for (const MemoryLedgerRow& row : rows_) {
            if (!row.recorded) return false;
        }
        return true;
    }

    const std::vector<MemoryLedgerRow>& rows() const { return rows_; }

private:
    std::vector<MemoryLedgerRow> rows_;
};

}  // namespace ctpwa
