// FactorPlan.h — 振幅因子的登记表（host-only，Step 1）
//
// 目的：把"哪些量按什么粒度算/存"从散落的 if (d_prop6) / if (d_static)
// 变成一张可 dump、可断言的表。Step 1 只登记已有的两张表（core / static），
// kernel 仍按原字段读取，数值逐位不变；Step 2 起再把 kin / vertex / cross-res
// 登记进来，并让热循环改读这张表。
//
// 两个正交属性：
//   SLKey    : 在 SL 索引上有几个不同取值（None=1, L=n_L, FullSL=nSL）
//   Lifetime : Dataset（数据集一次） / Iter（每轮 θ） / PerSL（每轮每 SL）
#pragma once

#include <cstdio>
#include <string>
#include <vector>

namespace ctpwa {

enum class FactorKind { Core, Static, Kin, Vertex, CrossRes };
enum class SLKey { None, L, FullSL };
enum class Lifetime { Dataset, Iter, PerSL };

inline const char* factor_kind_name(FactorKind k) {
    switch (k) {
    case FactorKind::Core:     return "core";
    case FactorKind::Static:   return "static";
    case FactorKind::Kin:      return "kin";
    case FactorKind::Vertex:   return "vertex";
    case FactorKind::CrossRes: return "crossres";
    }
    return "?";
}

inline const char* sl_key_name(SLKey k) {
    switch (k) {
    case SLKey::None:   return "none";
    case SLKey::L:      return "L";
    case SLKey::FullSL: return "fullsl";
    }
    return "?";
}

inline const char* lifetime_name(Lifetime l) {
    switch (l) {
    case Lifetime::Dataset: return "dataset";
    case Lifetime::Iter:    return "iter";
    case Lifetime::PerSL:   return "persl";
    }
    return "?";
}

struct FactorEntry {
    FactorKind kind;
    SLKey key;
    Lifetime life;
    int n_values = 0;   // 表长（不含事件维）：None→1，L→n_L，FullSL→nSL
    int n_ev = 0;       // 事件维
};

class FactorPlan {
public:
    int bi = -1;        // block 索引
    int gpu = -1;
    int nSL = 0, nEv = 0, nSigma = 1;
    std::vector<FactorEntry> factors;

    void add(FactorKind kind, SLKey key, Lifetime life, int n_values, int n_ev) {
        factors.push_back(FactorEntry{kind, key, life, n_values, n_ev});
    }

    std::string to_json() const {
        std::string s = "{\"bi\":" + std::to_string(bi) +
                        ",\"gpu\":" + std::to_string(gpu) +
                        ",\"nSL\":" + std::to_string(nSL) +
                        ",\"nEv\":" + std::to_string(nEv) +
                        ",\"nSigma\":" + std::to_string(nSigma) +
                        ",\"factors\":[";
        for (size_t i = 0; i < factors.size(); ++i) {
            const auto& f = factors[i];
            if (i) s += ",";
            s += "{\"kind\":\"";  s += factor_kind_name(f.kind);
            s += "\",\"key\":\""; s += sl_key_name(f.key);
            s += "\",\"life\":\""; s += lifetime_name(f.life);
            s += "\",\"n_values\":" + std::to_string(f.n_values);
            s += ",\"n_ev\":" + std::to_string(f.n_ev) + "}";
        }
        s += "]}";
        return s;
    }
};

}  // namespace ctpwa
