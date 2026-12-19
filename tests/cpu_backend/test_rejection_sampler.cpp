// tests/cpu_backend/test_rejection_sampler.cpp — 舍选抽样（纯 host、无 GPU/ROOT）
//
// 用解析强度验证：接受率、weighted/unweighted 两条分支、Imax 自适应抬高后的无偏重判、
// max_trials 截断。这里不涉及分波模型，只测抽样器本身。
// Phase 3 追加：generate_next 批次来源 + base_weights 统一权重语义
// w_eff = base_weight * intensity（1-D 玩具，忽略 base weight 会得到错误均值）。
#include <PhaseSpaceSource.h>
#include <RejectionSampler.h>

#include <torch/extension.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const char* what)
{
    if (!ok) { std::printf("  ❌ %s\n", what); ++failures; }
    else     { std::printf("  ✅ %s\n", what); }
}

static bool throws_with(const std::function<void()>& fn, const char* needle)
{
    try {
        fn();
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (needle != nullptr && msg.find(needle) != std::string::npos) return true;
        std::printf("     [info] thrown message: %s\n", msg.c_str());
        return false;
    }
    return false;
}

namespace {

// 候选事件：x∈[0,1) 放在 (E,0,0,0)；base_weights 可选 b(x)=1+x。
ctpwa::PhaseSpaceBatch make_batch(const std::vector<double>& xs,
    const std::vector<double>* base_weights)
{
    ctpwa::PhaseSpaceBatch b;
    b.momenta.n_events = static_cast<int>(xs.size());
    b.momenta.n_final = 1;
    b.momenta.data.assign(xs.size() * 4, 0.0);
    for (std::size_t i = 0; i < xs.size(); ++i)
        b.momenta.data[4 * i] = xs[i];
    b.final_state_order = { "x" };
    b.frame.name = "mother_rest";
    b.trials = static_cast<int64_t>(xs.size());
    if (base_weights != nullptr) b.base_weights = *base_weights;
    return b;
}

// 1-D 玩具：x ~ U[0,1)，b(x)=1+x，f(x)=1+2x。
// 目标密度 ∝ b*f => E[x] = ∫x b f / ∫b f = (1/3+3/4+2/5)/(1+3/2+2/3) = 12/19。
// 若忽略 b：目标密度 ∝ f => E[x] = 7/12（与 12/19 差 ~0.048，测试可区分）。
constexpr double kTargetMean = 12.0 / 19.0;
constexpr double kDroppedMean = 7.0 / 12.0;
constexpr double kMeanBf = 19.0 / 6.0;  // E[(1+x)(1+2x)]

torch::Tensor toy_intensity(const torch::Tensor& ev)
{
    auto x = ev.select(-1, 0).squeeze(-1);
    return 1.0 + 2.0 * x;
}

}  // namespace

int main()
{
    std::printf("[test_rejection_sampler]\n");
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);

    // 平坦候选：每个事件是 [u, 0, 0, 0]，u∈[0,1)
    auto gen = [](int64_t n, uint64_t seed) {
        torch::manual_seed(static_cast<int64_t>(seed));
        return torch::rand({n, 1, 4}, torch::TensorOptions().dtype(torch::kFloat64));
    };
    // 强度 = 2u ∈ [0,2)：Accepted 比例应 ≈ mean(I)/Imax = 1/2
    // 注意返回形状必须是 [n]（ev 是 [n,1,4]）
    auto inten = [](const torch::Tensor& ev) {
        return 2.0 * ev.select(-1, 0).squeeze(-1).contiguous();
    };

    // 1) 已知 max_weight 的 unweighted：接受率 ≈ 0.5
    {
        ctpwa::RejectionSamplerCtx ctx;
        ctx.generate_flat = gen;
        ctx.intensity = inten;
        // 用较小的批，否则第一批 20000 个候选就抽满 1000，接受率被摊薄
        ctx.batch = 500;
        ctx.max_weight = 2.0;
        ctx.seed = 12345;
        auto r = ctpwa::runRejectionSampler(ctx, 1000);
        check(r.events.size(0) == 1000, "unweighted 得到请求的事件数");
        check(!r.truncated, "未截断");
        const double acc = (double)r.events.size(0) / (double)r.n_flat;
        std::printf("     [info] accepted=%lld n_flat=%lld acc=%.4f Imax=%.4f\n",
                    (long long)r.events.size(0), (long long)r.n_flat, acc, r.max_weight);
        // 理论接受率 = mean(I)/Imax ≈ 1/2.1 ≈ 0.476。实测 0.40 是因为**抽满即停**：
        // 最后一批只取到刚好够 n，分母却按整批计，比值会系统性偏低。
        // 这里只钉"量级正确"，精确的 sto落偏差不是抽样器的语义。
        check(acc > 0.35 && acc < 0.52, "接受率在理论值量级（含抽满即停的偏差）");
        // 接受的事件应满足 I >= u*Imax（等价于 u 落在 [0, I/Imax)）
        auto I = inten(r.events);
        check((I <= 2.0 + 1e-12).all().item<bool>(), "接受事件的强度不超过 Imax");
    }

    // 2) 不给 max_weight：自动估计 Imax（≥ max I * 1.05）
    {
        ctpwa::RejectionSamplerCtx ctx;
        ctx.generate_flat = gen;
        ctx.intensity = inten;
        ctx.batch = 20000;
        ctx.seed = 999;
        auto r = ctpwa::runRejectionSampler(ctx, 500);
        check(r.max_weight >= 2.0 * 0.99, "自动估计的 Imax 覆盖真实最大值");
        check(r.events.size(0) == 500, "自动估计也能抽满");
    }

    // 3) weighted 模式：直接返回前 n 个候选 + 权重
    {
        ctpwa::RejectionSamplerCtx ctx;
        ctx.generate_flat = gen;
        ctx.intensity = inten;
        ctx.batch = 1000;
        ctx.weighted = true;
        ctx.seed = 7;
        auto r = ctpwa::runRejectionSampler(ctx, 300);
        check(r.events.size(0) == 300, "weighted 得到 n 个事件");
        check(r.weights.numel() == 300, "weighted 返回同长度权重");
        check(r.n_flat == 300, "weighted 只生成请求数量（want=min(batch, n)）");
    }

    // 4) max_trials 截断
    {
        ctpwa::RejectionSamplerCtx ctx;
        ctx.generate_flat = gen;
        ctx.intensity = inten;
        ctx.batch = 1000;
        ctx.max_weight = 2.0;
        ctx.max_trials = 3000;
        ctx.seed = 42;
        auto r = ctpwa::runRejectionSampler(ctx, 100000);
        check(r.truncated, "max_trials 触发截断");
        check(r.n_flat <= 3000, "平坦候选不超过 max_trials");
        check(r.events.size(0) < 100000, "事件数少于请求（截断后）");
    }

    // 5) 强度全零 → 明确报错（而不是死循环）
    {
        ctpwa::RejectionSamplerCtx ctx;
        ctx.generate_flat = gen;
        ctx.intensity = [](const torch::Tensor& ev) { return torch::zeros({ev.size(0)}); };
        ctx.batch = 100;
        ctx.seed = 1;
        bool threw = false;
        try {
            ctpwa::runRejectionSampler(ctx, 10);
        } catch (const std::exception&) { threw = true; }
        check(threw, "强度全零时抛异常");
    }

    // 6) Phase 3 generate_next + base_weights：weighted w_eff = b*f 精确成立
    {
        auto rng = std::make_shared<std::mt19937_64>(20261219ULL);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        ctpwa::RejectionSamplerCtx ctx;
        ctx.batch = 20000;
        ctx.weighted = true;
        ctx.seed = 7;
        ctx.generate_next = [rng, &unif](int64_t n) {
            std::vector<double> xs(static_cast<std::size_t>(n));
            std::vector<double> bs(static_cast<std::size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                xs[static_cast<std::size_t>(i)] = unif(*rng);
                bs[static_cast<std::size_t>(i)] = 1.0 + xs[static_cast<std::size_t>(i)];
            }
            return make_batch(xs, &bs);
        };
        ctx.intensity = toy_intensity;
        auto r = ctpwa::runRejectionSampler(ctx, 20000);
        check(r.events.size(0) == 20000, "generate_next weighted 得到请求事件数");
        check(r.weights.numel() == 20000, "generate_next weighted 返回同长度权重");
        check(r.base_weights.size() == 20000, "generate_next 保留选中事件的 base_weights");
        check(r.n_source_trials == 20000 && r.n_source_batches == 1,
              "generate_next 聚合 trials/batch 计数");

        auto x = r.events.select(-1, 0).squeeze(-1).contiguous();
        auto b = 1.0 + x;
        auto f = 1.0 + 2.0 * x;
        auto w_expected = b * f;
        check(torch::allclose(r.weights, w_expected, 1e-12, 1e-12),
              "weighted 输出 weights == base_weight * intensity（精确）");
        auto b_t = torch::from_blob(r.base_weights.data(),
            { (long long)r.base_weights.size() },
            torch::TensorOptions().dtype(torch::kFloat64)).clone();
        check(torch::allclose(b_t, b, 1e-12, 1e-12),
              "结果 base_weights 与候选 b(x)=1+x 对齐");

        const double mean = (x * r.weights).sum().item<double>() /
                            r.weights.sum().item<double>();
        std::printf("     [info] weighted base-weight mean=%.5f (target=%.5f, dropped=%.5f)\n",
                    mean, kTargetMean, kDroppedMean);
        check(std::fabs(mean - kTargetMean) < 0.012,
              "weighted 加权均值符合 b*f 目标（12/19）");
        check(std::fabs(mean - kDroppedMean) > 0.02,
              "weighted 均值明显偏离忽略 base weight 的 7/12");
    }

    // 7) generate_next unweighted：接受概率 ∝ b*f/Imax；忽略 base weight 会失败
    {
        auto rng = std::make_shared<std::mt19937_64>(777ULL);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        ctpwa::RejectionSamplerCtx ctx;
        ctx.batch = 50000;
        ctx.max_trials = 50000;
        ctx.max_weight = 6.5;  // b*f 最大值 6（x→1），6.5 覆盖 1.05 抬高余量
        ctx.seed = 11;
        ctx.generate_next = [rng, &unif](int64_t n) {
            std::vector<double> xs(static_cast<std::size_t>(n));
            std::vector<double> bs(static_cast<std::size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                xs[static_cast<std::size_t>(i)] = unif(*rng);
                bs[static_cast<std::size_t>(i)] = 1.0 + xs[static_cast<std::size_t>(i)];
            }
            return make_batch(xs, &bs);
        };
        ctx.intensity = toy_intensity;
        auto r = ctpwa::runRejectionSampler(ctx, 100000);
        check(r.truncated, "generate_next unweighted 达到 max_trials 截断");
        check(r.n_flat == 50000, "generate_next unweighted n_flat 聚合正确");
        check(r.events.size(0) > 20000, "generate_next unweighted 接受足够事件");
        check(r.base_weights.size() == (std::size_t)r.events.size(0),
              "unweighted 结果保留接受事件的 base_weights");

        auto x = r.events.select(-1, 0).squeeze(-1).contiguous();
        auto b = 1.0 + x;
        auto f = 1.0 + 2.0 * x;
        auto w_eff = b * f;
        check((w_eff <= r.max_weight + 1e-9).all().item<bool>(),
              "接受事件满足 w_eff <= Imax");
        const double acc = (double)r.events.size(0) / (double)r.n_flat;
        const double expected_acc = kMeanBf / r.max_weight;
        std::printf("     [info] unweighted acc=%.4f (expected=%.4f) Imax=%.4f\n",
                    acc, expected_acc, r.max_weight);
        check(std::fabs(acc - expected_acc) < 0.02,
              "接受率符合 E[b*f]/Imax（base weight 进入接受概率）");
        const double mean = x.mean().item<double>();
        std::printf("     [info] unweighted accepted mean=%.5f (target=%.5f, dropped=%.5f)\n",
                    mean, kTargetMean, kDroppedMean);
        check(std::fabs(mean - kTargetMean) < 0.012,
              "unweighted 接受样本均值符合 b*f 目标（12/19）");
        check(std::fabs(mean - kDroppedMean) > 0.02,
              "unweighted 均值明显偏离忽略 base weight 的 7/12");
    }

    // 8) generate_next：base_weights 为空 => 全部为 1（w_eff == intensity）
    {
        auto rng = std::make_shared<std::mt19937_64>(99ULL);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        ctpwa::RejectionSamplerCtx ctx;
        ctx.batch = 1000;
        ctx.weighted = true;
        ctx.seed = 3;
        ctx.generate_next = [rng, &unif](int64_t n) {
            std::vector<double> xs(static_cast<std::size_t>(n));
            for (int64_t i = 0; i < n; ++i) xs[static_cast<std::size_t>(i)] = unif(*rng);
            return make_batch(xs, nullptr);  // 平权来源：base_weights 空
        };
        ctx.intensity = toy_intensity;
        auto r = ctpwa::runRejectionSampler(ctx, 700);
        auto x = r.events.select(-1, 0).squeeze(-1).contiguous();
        check(r.base_weights.empty(), "平权来源结果 base_weights 为空");
        check(torch::allclose(r.weights, 1.0 + 2.0 * x, 1e-12, 1e-12),
              "base_weights 空时 weighted 输出 weights == intensity");
    }

    // 9) generate_next：已知 max_weight 偏低时 Imax 自适应抬高 + 重判（无偏）
    {
        auto rng = std::make_shared<std::mt19937_64>(4242ULL);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        ctpwa::RejectionSamplerCtx ctx;
        ctx.batch = 4000;
        ctx.max_trials = 40000;
        ctx.max_weight = 2.0;  // 真 max(b*f)≈6；第一/后续批次会抬高 Imax 并重判
        ctx.seed = 5;
        ctx.generate_next = [rng, &unif](int64_t n) {
            std::vector<double> xs(static_cast<std::size_t>(n));
            std::vector<double> bs(static_cast<std::size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                xs[static_cast<std::size_t>(i)] = unif(*rng);
                bs[static_cast<std::size_t>(i)] = 1.0 + xs[static_cast<std::size_t>(i)];
            }
            return make_batch(xs, &bs);
        };
        ctx.intensity = toy_intensity;
        auto r = ctpwa::runRejectionSampler(ctx, 100000);
        check(r.max_weight > 5.0, "偏低 max_weight 被自适应抬高（Imax > 5）");
        auto x = r.events.select(-1, 0).squeeze(-1).contiguous();
        auto w_eff = (1.0 + x) * (1.0 + 2.0 * x);
        check((w_eff <= r.max_weight + 1e-9).all().item<bool>(),
              "重判后所有接受事件 w_eff <= 最终 Imax");
        check(r.n_source_batches >= 2, "多批候选聚合（n_source_batches >= 2）");
        if (r.events.size(0) > 500) {
            const double mean = x.mean().item<double>();
            std::printf("     [info] recheck accepted mean=%.5f (n=%lld)\n",
                        mean, (long long)r.events.size(0));
            check(std::fabs(mean - kTargetMean) < 0.03,
                  "Imax 抬高重判后接受样本仍无偏（≈12/19）");
        }
    }

    // 10) 共享元数据校验 helper（PhaseSpaceSource.h 纯 host inline）
    {
        using ctpwa::FinalStateOrder;
        using ctpwa::ReferenceFrame;
        using ctpwa::formatFinalStateOrder;
        using ctpwa::validatePhaseSpaceReferenceFrame;
        using ctpwa::validatePhaseSpaceSourceMetadata;
        const FinalStateOrder order = { "Kp", "Km", "eta" };
        const FinalStateOrder wrong = { "Km", "Kp", "eta" };
        const ReferenceFrame mother;
        const ReferenceFrame lab{ "lab" };

        bool ok = true;
        try {
            validatePhaseSpaceSourceMetadata(order, 3, mother, 0.639, order,
                "mother_rest", "helper-test");
            // 6 参数便捷重载（n_final 取 source_order.size()）
            validatePhaseSpaceSourceMetadata(order, mother, 0.639, order,
                "mother_rest", "helper-test");
        } catch (const std::exception& e) {
            ok = false;
            std::printf("     [info] valid metadata threw: %s\n", e.what());
        }
        check(ok, "metadata helper 接受合法 mother_rest/order/weightMax");
        check(formatFinalStateOrder(order) == "[Kp,Km,eta]",
              "formatFinalStateOrder 输出 [Kp,Km,eta]");

        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 3, lab, 0.639, order,
                      "mother_rest", "helper-test");
              }, "mother_rest"),
              "helper 拒绝非 mother_rest 的 source frame");
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 3, mother, 0.639, order,
                      "lab", "helper-test");
              }, "mother_rest"),
              "helper 拒绝非 mother_rest 的 expected frame");
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 3, ReferenceFrame{ "" },
                      0.639, order, "mother_rest", "helper-test");
              }, "mother_rest"),
              "helper 拒绝空 source frame");
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(wrong, 3, mother, 0.639, order,
                      "mother_rest", "helper-test");
              }, "final_state_order"),
              "helper 拒绝 order 与期望不匹配");
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 2, mother, 0.639, order,
                      "mother_rest", "helper-test");
              }, "nFinal"),
              "helper 拒绝 nFinal 与 expected order 尺寸不一致");
        for (double bad : { 0.0, -1.0,
                            std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN() }) {
            check(throws_with([&] {
                      validatePhaseSpaceSourceMetadata(order, 3, mother, bad,
                          order, "mother_rest", "helper-test");
                  }, "weightMax"),
                  "helper 拒绝非正/非有限 weightMax");
        }
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 3, mother, 0.639,
                      FinalStateOrder{}, "mother_rest", "helper-test");
              }, "expected final_state_order"),
              "helper 拒绝空 expected order");
        check(throws_with([&] {
                  validatePhaseSpaceSourceMetadata(order, 3, mother, 0.639,
                      FinalStateOrder{ "a", "a" }, "mother_rest", "helper-test");
              }, "duplicate"),
              "helper 拒绝重复 expected order 名");
        check(throws_with([&] {
                  validatePhaseSpaceReferenceFrame(lab, "mother_rest",
                      "helper-test");
              }, "mother_rest"),
              "helper 单独校验非 mother_rest frame 被拒绝");
    }

    // 11) generate_next：每批 order/frame 必须匹配期望（仅 mother_rest），且保留
    //     批次间一致性检查。fake source 用于模拟不合规的 C++ 自定义 source。
    {
        auto ones_intensity = [](const torch::Tensor& ev) {
            return torch::ones({ ev.size(0) },
                torch::TensorOptions().dtype(torch::kFloat64));
        };
        auto run_fake = [&](const std::function<ctpwa::PhaseSpaceBatch(int64_t, int64_t)>& make_b,
                            bool set_expected, const char* what,
                            const char* needle) {
            ctpwa::RejectionSamplerCtx ctx;
            ctx.batch = 2;
            ctx.weighted = true;   // weighted 模式保证会请求第二批（n=8 > batch=2）
            ctx.seed = 17;
            ctx.intensity = ones_intensity;
            ctx.expected_final_state_order = ctpwa::FinalStateOrder{ "x" };
            ctx.expected_frame = ctpwa::kMotherRestFrameName;
            if (!set_expected) {
                ctx.expected_final_state_order.reset();
                ctx.expected_frame.reset();
            }
            int64_t call = 0;
            ctx.generate_next = [make_b, &call](int64_t n) {
                return make_b(n, call++);
            };
            check(throws_with([&] {
                      (void)ctpwa::runRejectionSampler(ctx, 8);
                  }, needle), what);
        };

        const auto flat_batch = [](int64_t n) {
            return make_batch(std::vector<double>(static_cast<std::size_t>(n), 0.5),
                nullptr);
        };

        run_fake([&](int64_t n, int64_t) {
            auto b = flat_batch(n);
            b.frame.name = "lab";
            return b;
        }, true, "fake source 非 mother_rest frame 被拒绝（expected 已设置）",
            "mother_rest");
        run_fake([&](int64_t n, int64_t) {
            auto b = flat_batch(n);
            b.frame.name = "lab";
            return b;
        }, false, "fake source 非 mother_rest frame 被拒绝（expected 未设置）",
            "mother_rest");
        run_fake([&](int64_t n, int64_t) {
            auto b = flat_batch(n);
            b.final_state_order = { "y" };
            return b;
        }, true, "fake source order 与期望不符被拒绝（含 batch 信息）",
            "final_state_order");
        run_fake([&](int64_t n, int64_t call) {
            auto b = flat_batch(n);
            if (call == 1) b.final_state_order = { "y" };
            return b;
        }, true, "fake source 批次间 order 不一致被拒绝（batch #2）", "batch #2");
        run_fake([&](int64_t n, int64_t call) {
            auto b = flat_batch(n);
            if (call == 1) b.frame.name = "lab";
            return b;
        }, true, "fake source 批次间 frame 不一致被拒绝（batch #2）", "batch #2");
        run_fake([&](int64_t n, int64_t call) {
            auto b = flat_batch(n);
            if (call == 1) b.final_state_order = { "y" };
            return b;
        }, false, "expected 未设置时仍保留批次间 order 一致性检查", "batch #2");
        run_fake([&](int64_t n, int64_t call) {
            auto b = flat_batch(n);
            if (call == 1) b.frame.name = "lab";
            return b;
        }, false, "expected 未设置时仍拒绝批次间非法 frame", "batch #2");

        // expected_frame 非法（非 mother_rest）：即使 batch frame 相同也显式拒绝
        {
            ctpwa::RejectionSamplerCtx ctx;
            ctx.batch = 2;
            ctx.weighted = true;
            ctx.seed = 19;
            ctx.intensity = ones_intensity;
            ctx.expected_final_state_order = ctpwa::FinalStateOrder{ "x" };
            ctx.expected_frame = "lab";
            ctx.generate_next = [&](int64_t n) {
                auto b = flat_batch(n);
                b.frame.name = "lab";
                return b;
            };
            check(throws_with([&] {
                      (void)ctpwa::runRejectionSampler(ctx, 8);
                  }, "mother_rest"),
                  "expected_frame 非 mother_rest 在进批次前显式报错");
        }
        // expected_final_state_order 为空：显式报错
        {
            ctpwa::RejectionSamplerCtx ctx;
            ctx.batch = 2;
            ctx.weighted = true;
            ctx.seed = 23;
            ctx.intensity = ones_intensity;
            ctx.expected_final_state_order = ctpwa::FinalStateOrder{};
            ctx.generate_next = [&](int64_t n) { return flat_batch(n); };
            check(throws_with([&] {
                      (void)ctpwa::runRejectionSampler(ctx, 8);
                  }, "expected_final_state_order"),
                  "expected_final_state_order 为空显式报错");
        }
    }

    if (failures) { std::printf("[test_rejection_sampler] %d 项失败\n", failures); return 1; }
    std::printf("[test_rejection_sampler] all checks passed\n");
    return 0;
}
