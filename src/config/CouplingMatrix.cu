// src/config/CouplingMatrix.cu — 耦合矩阵构造/打印实现（纯 host，无设备依赖）
//
// M1 底座修复：原实现位于 src/parameters/Parameters.cu（该 TU 依赖 torch/CUDA）。
// CouplingMatrixBuilder::buildWithTrans 与 CouplingMatrixResult::print 只使用
// 标准库，搬到本 TU 后 Info.cu 的静态模型构建可完全脱离设备层链接。
#include <CouplingMatrix.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

// chain_key 结构: <chain.name> + ("_" + <中间态名> + "[" + <共振态名> + "]")*
struct TransKeyParts {
    std::string group;                                       // chain.name
    std::vector<std::pair<std::string, std::string>> elems;  // (中间态名, 共振态名)
};

// 删除 name 在 s 中的所有出现并规整 '_' 分隔（归一化 chain.name 用）
std::string transStripName(const std::string& s, const std::string& name)
{
    if (name.empty()) return s;
    std::string raw;
    size_t pos = 0;
    while (true) {
        size_t f = s.find(name, pos);
        if (f == std::string::npos) { raw += s.substr(pos); break; }
        raw += s.substr(pos, f - pos);
        pos = f + name.size();
    }
    std::string out;
    for (char c : raw) {
        if (c == '_' && (out.empty() || out.back() == '_')) continue;
        out += c;
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

}  // namespace

CouplingMatrixResult CouplingMatrixBuilder::buildWithTrans(
    const std::vector<std::vector<std::string>>& trans_names,
    const std::vector<std::vector<double>>& trans_ratios) const
{
    CouplingMatrixResult r;
    r.steps = steps_;
    r.amp_map = amp_map_;
    r.n_amps = static_cast<int>(amp_map_.size());

    // --- 收集链级参数 ---
    std::vector<std::string> chain_keys;
    for (const auto& am : amp_map_) {
        auto it = std::find(chain_keys.begin(), chain_keys.end(), am.chain_key);
        if (it == chain_keys.end()) chain_keys.push_back(am.chain_key);
    }

    // chain_key → (chain.name, 元素表)。chain.name 自身可能含 '_'（如 R_Keta），
    // 不能从 '[' 反推, 用已知链名（chain_step_order_ 的键）做最长前缀匹配。
    auto parseKey = [&](const std::string& key) {
        TransKeyParts p;
        for (const auto& kv : chain_step_order_) {
            const std::string& nm = kv.first;
            if (key.size() >= nm.size() && key.compare(0, nm.size(), nm) == 0 &&
                nm.size() > p.group.size())
                p.group = nm;
        }
        size_t pos = p.group.size();
        while (pos < key.size() && key[pos] == '_') {
            size_t lb = key.find('[', pos);
            if (lb == std::string::npos) break;
            size_t rb = key.find(']', lb);
            if (rb == std::string::npos) break;
            p.elems.emplace_back(key.substr(pos + 1, lb - pos - 1),
                                 key.substr(lb + 1, rb - lb - 1));
            pos = rb + 1;
        }
        return p;
    };

    // --- 应用 trans 约束 ---
    std::map<int, std::pair<int, double>> step_fold_map;
    std::map<int, std::pair<int, double>> chain_fold_map;  // cB → {cA, ratio}

    // 折叠一对链: chain_fold_map + 两组 step 按注册顺序逐位折叠
    auto foldPair = [&](int cB, int cA, double ratio) -> bool {
        if (cB == cA || chain_fold_map.count(cB)) return false;
        chain_fold_map[cB] = {cA, ratio};
        for (const auto& kvB : chain_step_order_) {
            if (chain_keys[cB].compare(0, kvB.first.size(), kvB.first) != 0) continue;
            for (const auto& kvA : chain_step_order_) {
                if (chain_keys[cA].compare(0, kvA.first.size(), kvA.first) != 0) continue;
                if (kvA.first == kvB.first) break;
                const auto& sB_list = kvB.second;
                const auto& sA_list = kvA.second;
                for (size_t pi = 0; pi < sB_list.size() && pi < sA_list.size(); ++pi)
                    if (!step_fold_map.count(sB_list[pi]))
                        step_fold_map[sB_list[pi]] = {sA_list[pi], ratio};
                break;
            }
        }
        return true;
    };

    for (size_t ti = 0; ti < trans_names.size(); ++ti) {
        const std::vector<std::string>& names = trans_names[ti];
        if (names.size() < 2) {
            if (!names.empty())
                fprintf(stderr, "[ctpwa] warn: trans 约束至少需要 2 个链名, 跳过 [%s]\n",
                        names[0].c_str());
            continue;
        }
        // 比值: names[1..] 依次对应 trans_ratios[ti][0..]（names[0] 为基准, 比值 1）
        const std::vector<double> no_ratio;
        const std::vector<double>& vals =
            (ti < trans_ratios.size()) ? trans_ratios[ti] : no_ratio;
        std::vector<double> ratios(names.size(), 1.0);
        for (size_t j = 1; j < names.size(); ++j)
            if (j - 1 < vals.size()) ratios[j] = vals[j - 1];
        if (vals.size() > names.size() - 1)
            fprintf(stderr,
                "[ctpwa] warn: trans 约束 [%s, ...] 有 %zu 个链名但给了 %zu 个比值; 多余的忽略\n",
                names[0].c_str(), names.size(), vals.size());

        // 每条匹配链: group（chain.name）/ groupKey（去掉被约束点名部分后的归一化
        // 链名, 作为"同一拓扑"的配对键）/ elems（各层 (中间态, 共振态)）
        struct Hit {
            int ci;
            std::string groupKey;
            std::vector<std::pair<std::string, std::string>> elems;
        };
        std::vector<std::vector<Hit>> hits(names.size());

        // 去掉链名的 "_<序号>" 实例后缀（深层子中间态的实例语义用）
        auto stripInstanceSuffix = [](std::string s) {
            auto us = s.rfind('_');
            if (us == std::string::npos || us + 1 >= s.size()) return s;
            std::string num = s.substr(us + 1);
            if (num.find_first_not_of("0123456789") != std::string::npos) return s;
            s.erase(us);
            return s;
        };

        for (size_t j = 0; j < names.size(); ++j) {
            const std::string& nm = names[j];
            std::vector<int> matched;
            for (size_t ci = 0; ci < chain_keys.size(); ++ci)
                if (chain_keys[ci].find(nm) != std::string::npos)
                    matched.push_back(static_cast<int>(ci));
            if (matched.empty()) {
                // 实例语义回退: "<中间态名>_<出现序号>" —— 该中间态是深层子中间态
                // （链名不含此串）时, 按包含它的链组出现次序定位。
                std::string base = nm;
                int inst = -1;
                auto us = nm.rfind('_');
                if (us != std::string::npos) {
                    std::string num = nm.substr(us + 1);
                    if (!num.empty() && num.find_first_not_of("0123456789") == std::string::npos) {
                        base = nm.substr(0, us);
                        inst = atoi(num.c_str());
                    }
                }
                if (inst >= 0) {
                    std::string tag = "_" + base + "[";
                    std::map<int, std::vector<int>> grp_chains;  // 组序号 → [链 id…]
                    std::map<std::string, int> grp_of;           // 链前缀 → 组序号
                    for (size_t ci = 0; ci < chain_keys.size(); ++ci) {
                        if (chain_keys[ci].find(tag) == std::string::npos) continue;
                        auto first_br = chain_keys[ci].find('[');
                        if (first_br == std::string::npos) continue;
                        std::string prefix = chain_keys[ci].substr(0, first_br);
                        auto git = grp_of.find(prefix);
                        int gi;
                        if (git == grp_of.end()) { gi = (int)grp_chains.size(); grp_of[prefix] = gi; }
                        else gi = git->second;
                        grp_chains[gi].push_back(static_cast<int>(ci));
                    }
                    if (inst < (int)grp_chains.size()) matched = grp_chains[inst];
                }
            }
            if (matched.empty()) {
                fprintf(stderr,
                    "[ctpwa] warn: trans 约束 [%s, ...] 的名字 \"%s\" 未匹配到任何链; 忽略该名字\n",
                    names[0].c_str(), nm.c_str());
                continue;
            }
            for (int ci : matched) {
                TransKeyParts p = parseKey(chain_keys[ci]);
                Hit h;
                h.ci = ci;
                // 配对键 = 链名去掉被约束点名的部分（约束名可能是中间态名, 也可能是
                // "omega_Rx_rho0" 这类链名/子链片段）。名字没出现在链名里（深层子中
                // 间态的实例语义）时, 再去掉 "_<序号>" 实例后缀。
                h.groupKey = transStripName(p.group, nm);
                if (p.group.find(nm) == std::string::npos)
                    h.groupKey = stripInstanceSuffix(h.groupKey);
                h.elems = p.elems;
                hits[j].push_back(std::move(h));
            }
        }
        if (hits[0].empty()) continue;

        // groupKey → names[0] 的下标（保持 chain_keys 顺序）
        std::map<std::string, std::vector<int>> gA;
        for (size_t a = 0; a < hits[0].size(); ++a) gA[hits[0][a].groupKey].push_back((int)a);

        // 逐位比较两条链的共振组合差异（长度不同每缺一位记 2, 更贵）
        auto elemDiff = [](const std::vector<std::pair<std::string, std::string>>& a,
                           const std::vector<std::pair<std::string, std::string>>& b) {
            int d = 0;
            size_t n = std::max(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                if (i >= a.size() || i >= b.size()) { d += 2; continue; }
                if (a[i].first != b[i].first || a[i].second != b[i].second) ++d;
            }
            return d;
        };
        struct Cand { int diff; size_t ai, bi; };
        auto candLess = [](const Cand& x, const Cand& y) {
            if (x.diff != y.diff) return x.diff < y.diff;
            if (x.ai != y.ai) return x.ai < y.ai;
            return x.bi < y.bi;
        };

        int paired = 0, folded = 0;
        std::vector<bool> noted_diff(names.size(), false);  // 每个名字只提示一次
        for (const auto& kv : gA) {
            const std::string& gk = kv.first;
            const std::vector<int>& a_idx = kv.second;
            for (size_t j = 1; j < names.size(); ++j) {
                std::vector<int> b_idx;
                for (size_t b = 0; b < hits[j].size(); ++b)
                    if (hits[j][b].groupKey == gk) b_idx.push_back((int)b);
                if (b_idx.empty()) continue;
                // 最小差异贪心配对: 同共振组合（差异 0/1, 差异处就是被约束点名的
                // 那一层）优先一一对应, 不会把 f0_2020 配到 f2_2340 上。
                std::vector<Cand> cand;
                for (size_t ai = 0; ai < a_idx.size(); ++ai)
                    for (size_t bi = 0; bi < b_idx.size(); ++bi)
                        cand.push_back({elemDiff(hits[0][a_idx[ai]].elems,
                                                 hits[j][b_idx[bi]].elems), ai, bi});
                std::sort(cand.begin(), cand.end(), candLess);
                std::vector<bool> usedA(a_idx.size(), false), usedB(b_idx.size(), false);
                for (const auto& c : cand) {
                    if (usedA[c.ai] || usedB[c.bi]) continue;
                    usedA[c.ai] = usedB[c.bi] = true;
                    const Hit& ha = hits[0][a_idx[c.ai]];
                    const Hit& hb = hits[j][b_idx[c.bi]];
                    ++paired;
                    if (c.diff > 1)
                        fprintf(stderr,
                            "[ctpwa] warn: trans [%s, %s] 配对的两条链差异较大 (%d 处不同): "
                            "%s ↔ %s\n",
                            names[0].c_str(), names[j].c_str(), c.diff,
                            chain_keys[ha.ci].c_str(), chain_keys[hb.ci].c_str());
                    if (foldPair(hb.ci, ha.ci, ratios[j])) {
                        ++folded;
                        if (!noted_diff[j] && c.diff > 0) {
                            std::string da, db;
                            size_t n = std::max(ha.elems.size(), hb.elems.size());
                            for (size_t k = 0; k < n; ++k) {
                                const std::string ea = k < ha.elems.size()
                                    ? ha.elems[k].first + "[" + ha.elems[k].second + "]" : "-";
                                const std::string eb = k < hb.elems.size()
                                    ? hb.elems[k].first + "[" + hb.elems[k].second + "]" : "-";
                                if (ea == eb) continue;
                                if (!da.empty()) { da += ", "; db += ", "; }
                                da += ea; db += eb;
                            }
                            noted_diff[j] = true;
                            fprintf(stderr,
                                "[ctpwa] note: trans [%s, %s] = %g: 配对链在 %s vs %s 处不同 "
                                "（只共享耦合/步参数, 该层线形各自独立）\n",
                                names[0].c_str(), names[j].c_str(), ratios[j],
                                da.c_str(), db.c_str());
                        }
                    }
                }
                size_t leftA = 0, leftB = 0;
                for (bool u : usedA) if (!u) ++leftA;
                for (bool u : usedB) if (!u) ++leftB;
                if (leftA || leftB)
                    fprintf(stderr,
                        "[ctpwa] warn: trans [%s, %s] 链组 \"%s\" 两侧组合数不同 (剩 %zu vs %zu); "
                        "未配对的链保持独立\n",
                        names[0].c_str(), names[j].c_str(), gk.c_str(), leftA, leftB);
            }
        }
        if (paired == 0)
            fprintf(stderr,
                "[ctpwa] warn: trans 约束 [%s, ...] 匹配到链但未配成任何一对 "
                "(检查链名/中间态名与共振组合是否对应); 忽略\n",
                names[0].c_str());
    }

    // --- 跨约束链式折叠: [A,B] + [B,C] → C 折到 A（比值相乘）---
    // 成环（约束自相矛盾）时断环: 环内最小下标保留为 origin, 环内其它条目删除,
    // 保证解析后的 origin 一定不是被折叠链（否则 amp_chain 会拿到无效下标）。
    auto resolveFolds = [](const std::map<int, std::pair<int, double>>& in)
        -> std::map<int, std::pair<int, double>> {
        std::map<int, std::pair<int, double>> out;
        std::set<int> drop;
        for (const auto& kv : in) {
            int cur = kv.second.first;
            double ratio = kv.second.second;
            std::set<int> seen{kv.first};
            while (in.count(cur)) {
                if (!seen.insert(cur).second) {
                    fprintf(stderr, "[ctpwa] warn: trans 折叠成环 (含下标 %d), 已断环\n", cur);
                    for (int m : seen) if (in.count(m)) drop.insert(m);
                    cur = *seen.begin();
                    break;
                }
                ratio *= in.at(cur).second;
                cur = in.at(cur).first;
            }
            out[kv.first] = {cur, ratio};
        }
        for (int m : drop) out.erase(m);
        return out;
    };
    chain_fold_map = resolveFolds(chain_fold_map);
    step_fold_map = resolveFolds(step_fold_map);

    // --- 分配步级参数 (跳过被折叠的步) ---
    int sp_idx = 0;
    for (size_t si = 0; si < steps_.size(); ++si) {
        auto& s = r.steps[si];
        s.first_free_idx = -1;
        if (step_fold_map.find((int)si) != step_fold_map.end()) continue;
        if (s.n_sl() > 1) { s.first_free_idx = sp_idx; sp_idx += s.n_sl() - 1; }
    }

    // --- 清理无振幅引用的步 ---
    {
        std::set<int> ref_steps;
        for (const auto& am : amp_map_) {
            for (const auto& [step_idx, sl_idx] : am.step_sl) {
                if (sl_idx > 0) {
                    int origin = step_idx;
                    auto sf = step_fold_map.find(step_idx);
                    if (sf != step_fold_map.end()) origin = sf->second.first;
                    ref_steps.insert(origin);
                }
            }
        }
        int new_sp = 0;
        for (size_t si = 0; si < r.steps.size(); ++si) {
            if (r.steps[si].first_free_idx < 0) continue;
            if (ref_steps.find((int)si) == ref_steps.end()) {
                r.steps[si].first_free_idx = -1;
            } else {
                int n = r.steps[si].n_sl() - 1;
                r.steps[si].first_free_idx = new_sp;
                new_sp += n;
            }
        }
        sp_idx = new_sp;
    }
    r.n_step_free = sp_idx;

    // --- 收集折叠后的链参数 ---
    std::vector<std::string> active_chains;
    for (size_t ci = 0; ci < chain_keys.size(); ++ci)
        if (chain_fold_map.find((int)ci) == chain_fold_map.end())
            active_chains.push_back(chain_keys[ci]);
    r.chain_names = active_chains;
    r.n_chain_free = static_cast<int>(active_chains.size());
    r.n_free = r.n_step_free + r.n_chain_free;

    // --- 振幅映射到折叠后的参数 ---
    r.amp_chain.assign(r.n_amps, -1);
    r.amp_step_params.resize(r.n_amps);
    r.amp_chain_ratio.assign(r.n_amps, 1.0);
    for (const auto& am : amp_map_) {
        int ai = am.amp_idx;
        if (ai < 0 || ai >= r.n_amps) continue;

        // chain param (with trans ratio)
        auto cit = std::find(chain_keys.begin(), chain_keys.end(), am.chain_key);
        int oc = static_cast<int>(cit - chain_keys.begin());
        double chain_ratio = 1.0;
        int fc = oc;
        if (chain_fold_map.count(oc)) {
            fc = chain_fold_map[oc].first;
            chain_ratio = chain_fold_map[oc].second;
        }
        auto acit = std::find(active_chains.begin(), active_chains.end(), chain_keys[fc]);
        r.amp_chain[ai] = static_cast<int>(acit - active_chains.begin());
        r.amp_chain_ratio[ai] = chain_ratio;

        // step params
        for (const auto& [step_idx, sl_idx] : am.step_sl) {
            if (step_idx < 0 || step_idx >= (int)r.steps.size() || sl_idx <= 0) continue;
            int origin = step_idx;
            auto sf = step_fold_map.find(step_idx);
            if (sf != step_fold_map.end()) origin = sf->second.first;
            if (r.steps[origin].first_free_idx >= 0)
                r.amp_step_params[ai].push_back(r.steps[origin].first_free_idx + sl_idx - 1);
        }
    }

    return r;
}

void CouplingMatrixResult::print(std::ostream& os) const {
    os << "\n=== Coupling params ===" << std::endl;
    os << "  total: " << n_free << " free (" << n_chain_free
       << " chain + " << n_step_free << " step)" << std::endl;

    os << "\n  [Chain-level params]" << std::endl;
    for (size_t ci = 0; ci < chain_names.size(); ++ci) {
        os << "    chain[" << ci << "] " << chain_names[ci];
        os << "  → amps: [";
        bool first = true;
        for (int ai = 0; ai < n_amps; ++ai)
            if (amp_chain[ai] == (int)ci) {
                if (!first) os << ","; first = false; os << ai;
            }
        os << "]" << std::endl;
    }

    os << "\n  [Step-level SL params]" << std::endl;
    for (size_t si = 0; si < steps.size(); ++si) {
        const auto& s = steps[si];
        if (s.first_free_idx < 0 && s.n_sl() <= 1) continue;
        os << "    step[" << si << "] " << s.label;
        if (s.n_sl() <= 1) os << "  [all fixed 1.0]";
        os << std::endl;
        for (int sli = 0; sli < s.n_sl(); ++sli) {
            os << "      S=" << s.sl_list[sli].S << ",L=" << s.sl_list[sli].L;
            if (sli == 0 || s.first_free_idx < 0) os << "  → 1.0 (fixed)";
            else os << "  → step_param[" << (s.first_free_idx + sli - 1) << "]";
            os << std::endl;
        }
    }

    os << "\n  [Per-amplitude] coupling = chain × Π step_params" << std::endl;
    for (int i = 0; i < n_amps && i < 10; ++i) {
        os << "    amp[" << i << "] = chain[" << amp_chain[i] << "]";
        if (amp_step_params[i].empty()) os << " × 1.0";
        else for (int p : amp_step_params[i]) os << " × step[" << p << "]";
        os << std::endl;
    }
    if (n_amps > 10) os << "    ... (" << (n_amps - 10) << " more)" << std::endl;
}
