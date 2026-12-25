#include "Config.cuh"
#include <complex>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <sstream>
#include <string>

// ---- 统一观测表达式解析: "M(p,pbar)" / "CosAngle(p; [p,pbar])" / "Phi(p)" ----
static std::string trimStr(const std::string &s)
{
    size_t b = s.find_first_not_of(" \t\r\n");
    size_t e = s.find_last_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, e - b + 1);
}

static std::vector<std::string> splitComma(const std::string &s)
{
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == ',') { out.push_back(trimStr(cur)); cur.clear(); }
        else cur += ch;
    }
    out.push_back(trimStr(cur));
    return out;
}

// ================================================================
// 解析/校验辅助（P1.1 / INV-06）：显式失败而不是 warning 后半构造
// ================================================================

// 读取 YAML scalar 并转成 string；失败返回 false 而不抛异常。
static bool yamlScalarToString(const YAML::Node &node, std::string &out)
{
    if (!node || !node.IsScalar()) return false;
    try {
        out = node.as<std::string>();
    } catch (...) {
        return false;
    }
    return true;
}

// 严格解析整数 scalar（拒绝小数/布尔/非数字），失败时给出原因。
static bool yamlStrictInt(const YAML::Node &node, int &out, std::string &err)
{
    if (!node) { err = "missing value"; return false; }
    if (!node.IsScalar()) { err = "expected an integer scalar"; return false; }
    std::string raw;
    try {
        raw = node.as<std::string>();
    } catch (...) {
        err = "expected an integer scalar";
        return false;
    }
    std::string s = trimStr(raw);
    if (s.empty()) { err = "expected an integer scalar"; return false; }
    errno = 0;
    char *end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str()) {
        err = "invalid integer \"" + raw + "\"";
        return false;
    }
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (end && *end != '\0') {
        err = "invalid integer \"" + raw + "\"";
        return false;
    }
    if (v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max()) {
        err = "integer out of range \"" + raw + "\"";
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

// 严格解析有限浮点数 scalar。
static bool yamlStrictDouble(const YAML::Node &node, double &out, std::string &err)
{
    if (!node) { err = "missing value"; return false; }
    if (!node.IsScalar()) { err = "expected a numeric scalar"; return false; }
    try {
        out = node.as<double>();
    } catch (...) {
        err = "expected a numeric scalar";
        return false;
    }
    if (!std::isfinite(out)) { err = "must be finite"; return false; }
    return true;
}

// 严格解析 bool scalar。
static bool yamlStrictBool(const YAML::Node &node, bool &out, std::string &err)
{
    if (!node) { err = "missing value"; return false; }
    if (!node.IsScalar()) { err = "expected true/false"; return false; }
    try {
        out = node.as<bool>();
    } catch (...) {
        err = "expected true/false";
        return false;
    }
    return true;
}

// 严格解析数字文本（支持 "1/2" 分数与小数）。allow_negative 为 false 时要求 >= 0。
static bool parseHalfIntegerText(const std::string &raw, double &value,
                                 bool allow_negative, std::string &err)
{
    std::string s = trimStr(raw);
    if (s.empty()) { err = "empty number"; return false; }
    auto parseFull = [](const std::string &t, double &v) -> bool {
        if (t.empty()) return false;
        errno = 0;
        char *end = nullptr;
        v = std::strtod(t.c_str(), &end);
        if (errno != 0 || end == t.c_str()) return false;
        while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        return end && *end == '\0' && std::isfinite(v);
    };

    double v = 0.0;
    size_t slash = s.find('/');
    if (slash != std::string::npos) {
        if (s.find('/', slash + 1) != std::string::npos) {
            err = "invalid fraction \"" + raw + "\"";
            return false;
        }
        double a = 0.0, b = 0.0;
        if (!parseFull(trimStr(s.substr(0, slash)), a) ||
            !parseFull(trimStr(s.substr(slash + 1)), b)) {
            err = "invalid fraction \"" + raw + "\"";
            return false;
        }
        if (b == 0.0) { err = "division by zero in \"" + raw + "\""; return false; }
        v = a / b;
    } else if (!parseFull(s, v)) {
        err = "invalid number \"" + raw + "\"";
        return false;
    }

    if (!std::isfinite(v)) { err = "number must be finite"; return false; }
    if (!allow_negative && v < 0.0) {
        err = "must be >= 0 (got \"" + raw + "\")";
        return false;
    }
    double two_v = 2.0 * v;
    if (std::fabs(two_v - std::round(two_v)) > 1e-9) {
        err = "must be an integer or half-integer (got \"" + raw + "\")";
        return false;
    }
    value = v;
    return true;
}

// YAML scalar（int/float/string 均可）→ 半整数；失败时给出原因。
static bool yamlHalfInteger(const YAML::Node &node, double &value,
                            bool allow_negative, std::string &err)
{
    if (!node) { err = "missing value"; return false; }
    if (!node.IsScalar()) { err = "expected a number or half-integer string"; return false; }
    std::string raw;
    if (!yamlScalarToString(node, raw)) {
        err = "expected a number or half-integer string";
        return false;
    }
    return parseHalfIntegerText(raw, value, allow_negative, err);
}

// JP 块解析：YAML 语法 [J: 1, P: -1]（解析成两项单键映射的序列）或
// [{J: 1, P: -1}] 都接受；必须同时给出 J 与 P。
static bool parseJpSequence(const YAML::Node &jp_node, int &spin_2j1,
                            int &parity, std::string &err)
{
    if (!jp_node || !jp_node.IsSequence()) {
        err = "JP block must be a sequence like [J: 1, P: -1]";
        return false;
    }
    bool has_j = false, has_p = false, ok = true;
    double j_val = 0.0;
    int p_val = 0;
    auto takeJ = [&](const YAML::Node &jn) {
        double v = 0.0;
        std::string jerr;
        if (has_j) { err = "duplicate J in JP block"; ok = false; return; }
        if (!yamlHalfInteger(jn, v, false, jerr)) {
            err = "invalid J in JP block: " + jerr;
            ok = false;
            return;
        }
        has_j = true;
        j_val = v;
    };
    auto takeP = [&](const YAML::Node &pn) {
        int v = 0;
        std::string perr;
        if (has_p) { err = "duplicate P in JP block"; ok = false; return; }
        if (!yamlStrictInt(pn, v, perr) || (v != 1 && v != -1)) {
            err = "invalid P in JP block: expected +1 or -1";
            ok = false;
            return;
        }
        has_p = true;
        p_val = v;
    };
    for (const auto &item : jp_node) {
        if (item.IsMap()) {
            for (const auto &kv : item) {
                std::string key;
                if (!yamlScalarToString(kv.first, key)) {
                    err = "JP block key must be J or P";
                    ok = false;
                    continue;
                }
                if (key == "J") takeJ(kv.second);
                else if (key == "P") takeP(kv.second);
                else {
                    err = "unknown key \"" + key + "\" in JP block";
                    ok = false;
                }
            }
        } else if (item.IsScalar()) {
            // 兼容把 J 与 P 直接写在同一映射里的变体（[{J: 1, P: -1}] 已由 IsMap 分支处理）；
            // 序列里出现裸标量无法确定是 J 还是 P，明确报错。
            err = "JP block entries must be mappings like J: 1 / P: -1";
            ok = false;
        } else {
            err = "JP block entries must be mappings like J: 1 / P: -1";
            ok = false;
        }
    }
    if (!ok) return false;
    if (!has_j) { err = "JP block is missing J"; return false; }
    if (!has_p) { err = "JP block is missing P"; return false; }
    spin_2j1 = static_cast<int>(std::lround(2.0 * j_val + 1.0));
    parity = p_val;
    return true;
}

// JP 块的人类可读标签（告警用）；spin_2j1 为内部记号的 2J+1。
static std::string jpBlockLabel(int spin_2j1, int parity)
{
    const int two_j = spin_2j1 - 1;
    const std::string js = (two_j % 2 == 0) ? std::to_string(two_j / 2)
                                            : std::to_string(two_j) + "/2";
    return "J=" + js + ", P=" + (parity > 0 ? "+1" : "-1");
}

// chains_exact 单项基本语法检查：形如 "[a->b+c, b->d+e]"。
static bool isChainExactPattern(const std::string &pat, std::string &err)
{
    std::string s = trimStr(pat);
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') {
        err = "chains_exact entry must be a bracketed chain like "
              "\"[Jpsi->eta+R, R->Kp+Km]\": \"" + pat + "\"";
        return false;
    }
    std::string inner = trimStr(s.substr(1, s.size() - 2));
    if (inner.empty()) {
        err = "chains_exact entry is empty: \"" + pat + "\"";
        return false;
    }
    // 顶层逗号分步；每一步必须含 "->" 且右侧含 "+"。
    int depth = 0;
    std::string step;
    auto checkStep = [&](const std::string &raw_step) -> bool {
        std::string st = trimStr(raw_step);
        if (st.empty()) {
            err = "chains_exact entry has an empty decay step: \"" + pat + "\"";
            return false;
        }
        size_t arrow = st.find("->");
        if (arrow == std::string::npos || arrow == 0) {
            err = "chains_exact decay step missing \"->\": \"" + st + "\"";
            return false;
        }
        std::string rhs = st.substr(arrow + 2);
        size_t plus = rhs.find('+');
        if (plus == std::string::npos || plus == 0 || plus + 1 >= rhs.size()) {
            err = "chains_exact decay step must have two daughters (a->b+c): \"" + st + "\"";
            return false;
        }
        return true;
    };
    for (char ch : inner) {
        if (ch == '[') ++depth;
        else if (ch == ']') --depth;
        if (ch == ',' && depth == 0) {
            if (!checkStep(step)) return false;
            step.clear();
        } else {
            step += ch;
        }
    }
    if (!checkStep(step)) return false;
    return true;
}

// 分波白名单解析 → 内部统一存 {2S+1, L}（S 为物理自旋, 可为半整数 0.5）:
//   sl: [[S, L], ...] 或扁平 [S, L]   —— S 在前
//   ls: [[L, S], ...] 或扁平 [L, S]   —— L 在前（TFPWA ls_list 同序）
// 内部 SL.S 用 2S+1 记号（整数方便）; 用户侧始终用物理自旋。
static bool parseSLFilterChecked(const YAML::Node &node, bool ls_first,
                                 std::vector<std::vector<int>> &out,
                                 std::string &err)
{
    out.clear();
    if (!node) { err = "missing value"; return false; }
    if (!node.IsSequence() || node.size() == 0) {
        err = "must be a non-empty sequence of [S, L] pairs";
        return false;
    }
    std::vector<std::vector<double>> rows;
    if (node[0].IsSequence()) {
        for (size_t i = 0; i < node.size(); ++i) {
            if (!node[i].IsSequence()) {
                err = "row " + std::to_string(i) + " must be a sequence";
                return false;
            }
            std::vector<double> row;
            try {
                row = node[i].as<std::vector<double>>();
            } catch (...) {
                err = "row " + std::to_string(i) + " must contain numbers";
                return false;
            }
            if (row.size() < 2) {
                err = "row " + std::to_string(i) + " must have at least 2 numbers";
                return false;
            }
            rows.push_back(std::move(row));
        }
    } else {
        std::vector<double> row;
        try {
            row = node.as<std::vector<double>>();
        } catch (...) {
            err = "must be a numeric [S, L] pair";
            return false;
        }
        if (row.size() < 2) {
            err = "must have at least 2 numbers [S, L]";
            return false;
        }
        rows.push_back(std::move(row));
    }
    for (const auto &row : rows) {
        double s_phys = ls_first ? row[1] : row[0]; // ls: [L,S]→S=row[1]; sl: [S,L]→S=row[0]
        double L      = ls_first ? row[0] : row[1];
        if (!std::isfinite(s_phys) || !std::isfinite(L)) {
            err = "contains non-finite number";
            return false;
        }
        if (s_phys < 0.0 || std::fabs(2.0 * s_phys - std::round(2.0 * s_phys)) > 1e-9) {
            err = "S must be a non-negative integer or half-integer";
            return false;
        }
        if (L < 0.0 || std::fabs(L - std::round(L)) > 1e-9) {
            err = "L must be a non-negative integer";
            return false;
        }
        out.push_back({(int)std::lround(2.0 * s_phys + 1.0), (int)std::lround(L)});
    }
    return true;
}

// ================================================================
// 链过滤器共享工具（chains_exact 过滤器与 ConfigParser::getExactChainStrings
// 共用同一实现 —— 保证"看到的完整链串 = 能匹配的链串"）
// ================================================================
// 组合构建: 每个 intermediate 选一个共振态的笛卡尔积
static std::vector<std::map<std::string, std::string>> buildCombos(
    const DecayChainConfig &dc)
{
    std::vector<std::pair<std::string, std::vector<std::string>>> choices;
    for (const auto &rc : dc.resonance_chains) {
        std::vector<std::string> res;
        for (const auto &sc : rc.spin_chains)
            for (const auto &r : sc.resonances) res.push_back(r);
        if (!res.empty()) choices.push_back({rc.intermediate, std::move(res)});
    }
    std::vector<std::map<std::string, std::string>> combos = {{}};
    for (const auto &[iname, res] : choices) {
        std::vector<std::map<std::string, std::string>> next;
        next.reserve(combos.size() * res.size());
        for (const auto &c : combos)
            for (const auto &r : res) {
                auto c2 = c;
                c2[iname] = r;
                next.push_back(std::move(c2));
            }
        combos = std::move(next);
    }
    return combos;
}

// 中间态名 → 该组合选中的共振态名（未选中的保持原名）
static std::string comboSub(const std::map<std::string, std::string> &combo,
                            const std::string &n)
{
    auto it = combo.find(n);
    return it != combo.end() ? it->second : n;
}

// 下划线平铺路径串（h_ 波名无前缀; chains 子串匹配用）
static std::string flattenPath(const DecayChainConfig &dc,
                               const std::map<std::string, std::string> &combo)
{
    std::string p;
    for (const auto &step : dc.decay_steps) {
        p += comboSub(combo, step.mother) + "_";
        for (const auto &d : step.daughters) p += comboSub(combo, d) + "_";
    }
    return p;
}

// TFPWA 式完整链串 "[a->b+c, b->d+e, ...]"（chains_exact 精确匹配用）
static std::string tfpwaString(const DecayChainConfig &dc,
                               const std::map<std::string, std::string> &combo)
{
    std::string s = "[";
    bool first = true;
    for (const auto &step : dc.decay_steps) {
        if (!first) s += ", ";
        first = false;
        s += comboSub(combo, step.mother) + "->"
           + comboSub(combo, step.daughters[0]) + "+"
           + comboSub(combo, step.daughters[1]);
    }
    s += "]";
    return s;
}

static int mapObsFunc(const std::string &name)
{
    std::string n;
    for (char c : name) n += (char)std::toupper(c);
    if (n == "M")  return OBS_M;
    if (n == "M2") return OBS_M2;
    if (n == "P")  return OBS_P;
    if (n == "E")  return OBS_E;
    if (n == "PERP" || n == "PT") return OBS_PERP;
    if (n == "THETA") return OBS_THETA;
    if (n == "PHI")   return OBS_PHI;
    if (n == "COSTHETA" || n == "COS_THETA") return OBS_COSTHETA;
    if (n == "ANGLE") return OBS_ANGLE;
    if (n == "COSANGLE" || n == "COS_ANGLE") return OBS_COSANGLE;
    return -1;
}

static bool parseObsExpr(const std::string &expr, ObsSpec &spec_out,
                         std::string &err)
{
    ObsSpec spec;
    std::string raw = trimStr(expr);
    if (raw.empty()) {
        err = "empty observation expression";
        return false;
    }
    size_t lp = expr.find('(');
    size_t rp = expr.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp) {
        err = "observation expression must look like Func(args): \"" + expr + "\"";
        return false;
    }
    if (rp != raw.size() - 1) {
        err = "unexpected trailing characters after ')': \"" + expr + "\"";
        return false;
    }
    std::string fname = trimStr(expr.substr(0, lp));
    std::string inner = trimStr(expr.substr(lp + 1, rp - lp - 1));

    // 语法: Func([主体系统], [帧系统], [轴系统])  (";" 与 "," 等价, 帧/轴可省)
    //   第1组=主体, 第2组=帧(缺省=顶层母粒子静系), 第3组=轴(缺省=顶层母粒子; 角度类)
    //   例: M([p,pbar]) / M(p,pbar) / CosAngle([p], [p,pbar], [psip]) / CosAngle(p; [p,pbar])
    std::vector<std::string> groups;
    std::string cur;
    char sep = 0;  // 0=未定, ',' 或 ';'
    int depth = 0; // 括号深度: 深度内的 , 不分割 ([p,pbar] 内部逗号是粒子分隔)
    for (char ch : inner) {
        if (ch == '[') ++depth;
        else if (ch == ']') --depth;
        if ((ch == ';' || ch == ',') && depth == 0) {
            if (sep != 0 && ch != sep) continue;  // 只认第一个分隔符
            sep = ch;
            groups.push_back(trimStr(cur));
            cur.clear();
        } else {
            cur += ch;
        }
    }
    groups.push_back(trimStr(cur));

    // 识别显式 [...] 组
    auto isBracket = [](const std::string &g) {
        return g.size() >= 2 && g.front() == '[' && g.back() == ']';
    };
    auto flatNames = [](const std::string &g, std::vector<std::string> &out) {
        std::string s = g;
        if (!s.empty() && s.front() == '[' && s.back() == ']')
            s = s.substr(1, s.size() - 2);
        for (auto &t : splitComma(s))
            if (!t.empty()) out.push_back(t);
    };

    std::vector<std::string> brack;
    std::vector<std::string> loose;
    for (const auto &g : groups) {
        if (!g.empty() && isBracket(g)) brack.push_back(g);
        else if (!g.empty()) loose.push_back(g);
    }
    if (brack.size() >= 1) flatNames(brack[0], spec.args);  // 主体
    for (const auto &g : loose) spec.args.push_back(g);       // 无括号名并入主体
    if (brack.size() >= 2) flatNames(brack[1], spec.boost);  // 帧
    if (brack.size() >= 3) flatNames(brack[2], spec.axis);   // 轴

    spec.func = mapObsFunc(fname);
    if (spec.func < 0) {
        err = "unknown observation function \"" + fname +
              "\" (supported: M/M2/P/E/Perp/Pt/Theta/Phi/CosTheta/Angle/CosAngle)";
        return false;
    }
    if (spec.args.empty()) {
        err = "observation expression has no particle/system argument: \"" + expr + "\"";
        return false;
    }
    spec_out = std::move(spec);
    return true;
}

float transJValue(const std::string &str)
{
    // 先检查是否有斜杠
    if (str.find('/') != std::string::npos) {
        size_t slash_pos = str.find('/');
        float num = std::stof(str.substr(0, slash_pos));
        float den = std::stof(str.substr(slash_pos + 1));
        return (den != 0) ? num / den : 0.0f;
    }

    // 尝试直接转换为浮点数
    std::stringstream ss(str);
    float value;
    if (ss >> value) {
        return value;
    }

    return 0.0f; // 默认值
}

ConfigParser::ConfigParser(const std::string &config_file)
{
    config_file_ = config_file;
    parsed_ok = false;
    errors_.clear();

    // ---- 1) 加载配置文件：缺失/语法错/根不是 mapping 一律显式失败 ----
    YAML::Node config;
    try {
        config = YAML::LoadFile(config_file);
    } catch (const YAML::Exception &e) {
        addError("failed to load config file \"" + config_file + "\": " + e.what());
        return;
    } catch (const std::exception &e) {
        addError("failed to load config file \"" + config_file + "\": " + e.what());
        return;
    } catch (...) {
        addError("failed to load config file \"" + config_file + "\": unknown error");
        return;
    }
    if (!config || !config.IsMap()) {
        addError("config file \"" + config_file +
                 "\" must contain a top-level YAML mapping");
        return;
    }

    // 各 section 的兜底 catch：解析函数内部已尽量逐项记录，这里防止任何未预期
    // 异常逃出构造器并留下"半有效"状态。
    auto runSection = [&](const std::string &name, const std::function<void()> &fn) {
        try {
            fn();
        } catch (const YAML::Exception &e) {
            addError(name + ": " + e.what());
        } catch (const std::exception &e) {
            addError(name + ": " + e.what());
        } catch (...) {
            addError(name + ": unknown exception");
        }
    };

    try {
        // ---- 2) Particles（必需）----
        const YAML::Node particles_node = config["Particles"];
        if (!particles_node) {
            addError("Particles section is missing");
        } else if (particles_node.IsNull()) {
            addError("Particles section is empty");
        } else {
            runSection("Particles", [&]() { parseParticles(particles_node); });
        }

        // ---- 3) Data（可选；只校验类型，不检查文件是否存在）----
        const YAML::Node data_node = config["Data"];
        if (data_node) {
            if (data_node.IsNull()) addError("Data section is empty");
            else runSection("Data", [&]() { parseData(data_node); });
        }

        // Constraints 类型提前判断：identical / chains / chains_exact 都在这里读取。
        const YAML::Node constraints_node = config["Constraints"];
        bool constraints_is_map = false;
        if (constraints_node) {
            if (constraints_node.IsNull()) addError("Constraints section is empty");
            else if (!constraints_node.IsMap()) addError("Constraints must be a mapping");
            else constraints_is_map = true;
        }

        // Parse identical groups from Constraints BEFORE DecayChains
        // so that symmetrization auto-detection can see them.
        if (constraints_is_map && constraints_node["identical"]) {
            runSection("Constraints.identical", [&]() {
                parseIdenticalGroups(constraints_node["identical"]);
            });
        }

        // 链过滤器（Constraints.chains / chains_exact）早提：需在 DecayChains 解析前读取。
        // 显式外部文件缺失、不可读、空、语法非法 → 记录 error 并置 parsed_ok=false。
        if (constraints_is_map) {
            auto loadPatternFile = [&](const YAML::Node &node, const char *key,
                                       std::vector<std::string> &out,
                                       bool exact) -> bool {
                std::string raw;
                if (!yamlScalarToString(node, raw) || trimStr(raw).empty()) {
                    addError(std::string("Constraints.") + key +
                             ": external file path is empty or invalid");
                    return false;
                }
                std::filesystem::path path;
                try {
                    path = std::filesystem::path(config_file_).parent_path() / raw;
                } catch (const std::exception &e) {
                    addError(std::string("Constraints.") + key +
                             ": invalid external file path \"" + raw + "\": " + e.what());
                    return false;
                }
                std::ifstream f(path);
                if (!f.is_open()) {
                    addError(std::string("Constraints.") + key + ": external file \"" +
                             path.string() + "\" not found or unreadable");
                    return false;
                }
                std::string line;
                bool bad = false;
                while (std::getline(f, line)) {
                    size_t b = line.find_first_not_of(" \t\r\n");
                    if (b == std::string::npos) continue;
                    size_t e = line.find_last_not_of(" \t\r\n");
                    std::string pat = line.substr(b, e - b + 1);
                    if (pat.empty() || pat[0] == '#') continue;
                    if (exact) {
                        std::string perr;
                        if (!isChainExactPattern(pat, perr)) {
                            addError(std::string("Constraints.") + key +
                                     ": external file \"" + path.string() + "\": " + perr);
                            bad = true;
                            continue;
                        }
                    }
                    out.push_back(pat);
                }
                if (f.bad()) {
                    addError(std::string("Constraints.") + key +
                             ": failed reading external file \"" + path.string() + "\"");
                    return false;
                }
                if (out.empty()) {
                    addError(std::string("Constraints.") + key + ": external file \"" +
                             path.string() + "\" is empty (no patterns)");
                    return false;
                }
                return !bad;
            };

            auto loadInlinePatterns = [&](const YAML::Node &node, const char *key,
                                          std::vector<std::string> &out,
                                          bool exact) {
                if (!node.IsSequence()) {
                    addError(std::string("Constraints.") + key +
                             " must be a sequence of strings or a file path");
                    return;
                }
                if (node.size() == 0) {
                    addError(std::string("Constraints.") + key + " is an empty list");
                    return;
                }
                for (size_t i = 0; i < node.size(); ++i) {
                    std::string pat;
                    if (!yamlScalarToString(node[i], pat)) {
                        addError(std::string("Constraints.") + key + "[" +
                                 std::to_string(i) + "] must be a string");
                        continue;
                    }
                    if (trimStr(pat).empty()) {
                        addError(std::string("Constraints.") + key + "[" +
                                 std::to_string(i) + "] is empty");
                        continue;
                    }
                    if (exact) {
                        std::string perr;
                        if (!isChainExactPattern(pat, perr)) {
                            addError(std::string("Constraints.") + key + "[" +
                                     std::to_string(i) + "]: " + perr);
                            continue;
                        }
                    }
                    out.push_back(pat);
                }
            };

            if (constraints_node["chains"]) {
                const YAML::Node ch = constraints_node["chains"];
                if (ch.IsScalar()) loadPatternFile(ch, "chains", chain_filter_, false);
                else if (ch.IsSequence()) loadInlinePatterns(ch, "chains", chain_filter_, false);
                else addError("Constraints.chains must be a sequence of strings or a file path");
            }
            // 链精确整链过滤器（Constraints.chains_exact, TFPWA chains.inp 兼容）：
            // 每条 = 一条完整衰变链串 "[a->b+c, b->d+e, ...]"（中间态名用共振态名替换），
            // 精确匹配 → 该完整组合保留为一个独立链实例；支持内联列表或外部文件。
            if (constraints_node["chains_exact"]) {
                const YAML::Node ce = constraints_node["chains_exact"];
                if (ce.IsScalar()) loadPatternFile(ce, "chains_exact", chain_exact_filter_, true);
                else if (ce.IsSequence()) loadInlinePatterns(ce, "chains_exact", chain_exact_filter_, true);
                else addError("Constraints.chains_exact must be a sequence of strings or a file path");
            }
        }

        // ---- 6) Resonances（可选；外部文件显式声明时缺失/非法即失败）----
        const YAML::Node res_node = config["Resonances"];
        if (res_node) {
            if (res_node.IsNull()) {
                addError("Resonances section is empty");
            } else if (res_node.IsScalar()) {
                // 外部共振态文件: Resonances 栏写文件名 → 从该文件读取（相对 config.yml 所在目录）
                std::string raw;
                if (!yamlScalarToString(res_node, raw) || trimStr(raw).empty()) {
                    addError("Resonances: external file path is empty or invalid");
                } else {
                    std::filesystem::path res_path;
                    try {
                        res_path = std::filesystem::path(config_file).parent_path() / raw;
                    } catch (const std::exception &e) {
                        addError("Resonances: invalid external file path \"" + raw +
                                 "\": " + e.what());
                    }
                    if (!res_path.empty()) {
                        try {
                            YAML::Node external = YAML::LoadFile(res_path.string());
                            if (!external || external.IsNull()) {
                                addError("Resonances: external file \"" + res_path.string() +
                                         "\" is empty");
                            } else if (!external.IsMap()) {
                                addError("Resonances: external file \"" + res_path.string() +
                                         "\" must contain a mapping");
                            } else {
                                // 容错: 外部文件若带顶层 Resonances 键则取其子节点
                                YAML::Node table = external;
                                if (external["Resonances"]) table = external["Resonances"];
                                if (!table || table.IsNull()) {
                                    addError("Resonances: external file \"" +
                                             res_path.string() +
                                             "\" has an empty Resonances section");
                                } else if (!table.IsMap()) {
                                    addError("Resonances: external file \"" +
                                             res_path.string() +
                                             "\" Resonances node must be a mapping");
                                } else if (table.size() == 0) {
                                    addError("Resonances: external file \"" +
                                             res_path.string() +
                                             "\" defines no resonances");
                                } else {
                                    runSection("Resonances", [&]() {
                                        parseResonances(table);
                                    });
                                }
                            }
                        } catch (const YAML::Exception &e) {
                            addError("Resonances: failed to load external file \"" +
                                     res_path.string() + "\": " + e.what());
                        } catch (const std::exception &e) {
                            addError("Resonances: failed to load external file \"" +
                                     res_path.string() + "\": " + e.what());
                        }
                    }
                }
            } else if (!res_node.IsMap()) {
                addError("Resonances must be a mapping or an external file path");
            } else {
                runSection("Resonances", [&]() { parseResonances(res_node); });
            }
        }

        // ---- 7) DecayChains（可选；PhaseSpaceGenerator 的最小配置可没有）----
        const YAML::Node chains_node = config["DecayChains"];
        if (chains_node) {
            if (chains_node.IsNull()) addError("DecayChains section is empty");
            else runSection("DecayChains", [&]() { parseDecayChains(chains_node); });
        }

        // ---- 8) Constraints（identical 已在上面提前解析）----
        if (constraints_is_map) {
            runSection("Constraints", [&]() { parseConstraints(constraints_node); });
        }

        // ---- 9) Plot（可选；显式非法项 fail-fast，legacy mass/cosbeta/dalitz 仍接受）----
        const YAML::Node plot_node = config["Plot"];
        if (plot_node) {
            if (plot_node.IsNull()) addError("Plot section is empty");
            else runSection("Plot", [&]() { parsePlotConfig(plot_node); });
        }

        // 势垒因子三级作用域决议（per-step > ResonanceConfig > Constraints 全局 > 默认）
        runSection("bf resolution", [&]() { resolveStepBF(); });

        // 用户请求的精度（auto=不检查，显式 float/double 时与 .so 比对）
        const YAML::Node prec_node = config["precision"];
        if (prec_node) {
            std::string prec;
            if (!yamlScalarToString(prec_node, prec) || trimStr(prec).empty()) {
                addError("precision must be one of auto | hybrid | float | double");
            } else {
                prec = trimStr(prec);
                if (prec != "auto" && prec != "hybrid" && prec != "float" && prec != "double")
                    addError("invalid precision \"" + prec +
                             "\" (supported: auto | hybrid | float | double)");
                else
                    precision_ = prec;
            }
        }

        // ================================================================
        // 链过滤器（确保 legends/Info/Analysis 一致）：
        //  ① Constraints.chains        —— 子串匹配（原语义）
        //       匹配链名 → 整链保留; 匹配"组合级完整路径串"(下划线平铺, h_ 波名无前缀)
        //       → 该 intermediate 内只留匹配共振态, 其余 intermediate 一律保留。
        //  ② Constraints.chains_exact  —— TFPWA chains.inp 兼容（精确整链串）
        //       每条 "[a->b+c, b->d+e, ...]"（中间态名用共振态名替换）精确匹配:
        //       命中 → 该组合作为一个独立链实例保留（同一级联多命中 → 复制成
        //       多个单组合实例, 输出 == 输入行）; 无命中 → 剔除。
        // ================================================================
        if ((!chain_filter_.empty() || !chain_exact_filter_.empty())
            && !decay_chains_.empty()) {
            // 修剪: 把匹配 intermediate 的共振态过滤到 keep_pairs, 剔除空 spin_chain
            auto pruneResonances = [](DecayChainConfig& dc,
                const std::map<std::string, std::set<std::string>>& keep_pairs) {
                for (auto& rc : dc.resonance_chains) {
                    auto it = keep_pairs.find(rc.intermediate);
                    if (it == keep_pairs.end()) continue;
                    const auto& keep = it->second;
                    for (auto sit = rc.spin_chains.begin();
                         sit != rc.spin_chains.end();) {
                        std::vector<std::string> kept_r;
                        for (const auto& r : sit->resonances)
                            if (keep.count(r)) kept_r.push_back(r);
                        sit->resonances = kept_r;
                        if (sit->resonances.empty())
                            sit = rc.spin_chains.erase(sit);
                        else
                            ++sit;
                    }
                }
                // 匹配涉及的 intermediate 全被过滤掉 → 链不可构建
                for (const auto& rc : dc.resonance_chains)
                    if (keep_pairs.count(rc.intermediate) && rc.spin_chains.empty())
                        return false;
                return true;
            };

            // ---- ① Constraints.chains 子串过滤（原语义）----
            if (!chain_filter_.empty()) {
                std::vector<DecayChainConfig> kept;
                for (auto& dc : decay_chains_) {
                    bool keep_whole = false;
                    std::map<std::string, std::set<std::string>> keep_pairs;
                    const auto combos = buildCombos(dc);
                    for (const auto& pat : chain_filter_) {
                        if (dc.name.find(pat) != std::string::npos) {
                            keep_whole = true;
                            break;
                        }
                        for (const auto& combo : combos) {
                            if (flattenPath(dc, combo).find(pat) != std::string::npos) {
                                for (const auto& [iname, r] : combo)
                                    keep_pairs[iname].insert(r);
                            }
                        }
                    }
                    if (!keep_whole && keep_pairs.empty()) continue; // 无匹配 → 剔除
                    if (keep_whole) { kept.push_back(dc); continue; }
                    if (pruneResonances(dc, keep_pairs)) kept.push_back(dc);
                }
                std::cout << "Chain filter: " << kept.size() << "/"
                          << decay_chains_.size() << " chains selected" << std::endl;
                decay_chains_ = std::move(kept);
            }

            // ---- ② Constraints.chains_exact 精确整链过滤（TFPWA 兼容）----
            // 语义: 每条命中的完整链串 = 一个独立链实例（输出 == 输入行）。
            // 同一级联拓扑命中多条时, 若仍按槽取并集, 各槽多共振态会笛卡尔
            // 叉乘出 chains.inp 里没有的组合（如 f2_1950 混入仅 f2_2340 指定的
            // 二级共振态）; 因此改为复制级联并各自修剪到命中的单组合, 并用
            // 共振态签名后缀保证实例名唯一。
            if (!chain_exact_filter_.empty()) {
                std::set<std::string> exact_set;
                for (const auto& s : chain_exact_filter_)
                    exact_set.insert(s);
                std::vector<DecayChainConfig> kept;
                for (auto& dc : decay_chains_) {
                    // 本级联内命中的完整组合（按链串去重: 重复输入行只保留一次）
                    std::vector<std::map<std::string, std::string>> hits;
                    std::set<std::string> hit_seen;
                    for (const auto& combo : buildCombos(dc)) {
                        std::string s = tfpwaString(dc, combo);
                        if (exact_set.count(s) && hit_seen.insert(s).second)
                            hits.push_back(combo);
                    }
                    if (hits.empty()) continue; // 无精确命中 → 剔除
                    if (hits.size() == 1) {
                        // 单命中: 原位修剪（名称与顺序不变, 行为同旧版）
                        std::map<std::string, std::set<std::string>> kp;
                        for (const auto& [iname, r] : hits[0])
                            kp[iname].insert(r);
                        if (pruneResonances(dc, kp))
                            kept.push_back(std::move(dc));
                        continue;
                    }
                    // 多命中: 每个命中组合复制一个独立链实例
                    for (const auto& combo : hits) {
                        DecayChainConfig inst = dc;
                        // 保留原始链名用于耦合/步分组（Constraints.trans 等按它
                        // 配对）；name 只负责实例唯一标识。
                        inst.base_name = dc.name;
                        std::map<std::string, std::set<std::string>> kp;
                        for (const auto& [iname, r] : combo)
                            kp[iname].insert(r);
                        if (!pruneResonances(inst, kp)) continue;
                        // 实例名唯一化: 追加共振态签名（按级联中间态顺序）
                        std::string sig;
                        for (const auto& rc : inst.resonance_chains) {
                            auto it = combo.find(rc.intermediate);
                            if (it == combo.end()) continue;
                            if (!sig.empty()) sig += "_";
                            sig += it->second;
                        }
                        if (!sig.empty()) inst.name += "_" + sig;
                        kept.push_back(std::move(inst));
                    }
                }
                std::cout << "Chain exact filter: " << kept.size() << "/"
                          << decay_chains_.size() << " chains selected" << std::endl;
                decay_chains_ = std::move(kept);
            }
        }
    } catch (const YAML::Exception &e) {
        addError("failed to parse config file \"" + config_file + "\": " + e.what());
    } catch (const std::exception &e) {
        addError("failed to parse config file \"" + config_file + "\": " + e.what());
    } catch (...) {
        addError("failed to parse config file \"" + config_file + "\": unknown error");
    }

    // 解析阶段结束：只有整个解析/显式外部文件/基本结构都没有错误才算 parsed_ok。
    // 模型级校验（DecayChains 非空等）不在这里做，留给 validateModel()。
    parsed_ok = errors_.empty();
}

void ConfigParser::addError(const std::string &msg)
{
    errors_.push_back(msg);
}

bool ConfigParser::isValid() const
{
    return parsed_ok && errors_.empty() && !particles_.empty();
}

// 模型级校验：不重新解析，只检查解析结果是否构成完整可构建的物理模型。
// 解析阶段失败时直接返回 false（解析错误在 errors() 中）；否则把模型级错误
// append 到 *out（若给出），返回值 = 无模型级错误。
bool ConfigParser::validateModel(std::vector<std::string> *out) const
{
    if (!isValid()) return false;

    std::vector<std::string> errs;
    std::set<std::string> seen;
    auto addModelError = [&](const std::string &msg) {
        if (seen.insert(msg).second) errs.push_back(msg);
    };

    if (decay_chains_.empty()) {
        std::string skipped_names;
        for (const auto &sk : empty_jp_skipped_chains_)
            skipped_names += (skipped_names.empty() ? "" : ", ") + sk.name;
        const bool has_filter =
            !chain_filter_.empty() || !chain_exact_filter_.empty();
        if (!skipped_names.empty()) {
            // 全部 chain 都被空 JP 块/空中间态跳过：给出明确模型级错误
            // （analysis 仍会因模型无效抛 RuntimeError），避免静默无模型。
            if (has_filter)
                addModelError("Constraints chain filter selected no decay chains");
            if (has_filter)
                addModelError("decay chains skipped because of empty JP blocks/"
                              "intermediates: " + skipped_names);
            else
                addModelError("all decay chains were skipped because they only "
                              "contain empty JP blocks/intermediates: " +
                              skipped_names);
        } else if (has_filter) {
            addModelError("Constraints chain filter selected no decay chains");
        } else {
            addModelError("DecayChains is empty or missing (model has no decay chains)");
        }
    }

    std::set<std::string> particle_names;
    for (const auto &p : particles_) particle_names.insert(p.name);

    // 逐链模型校验。skip_empty_jp=true 用于已因空 JP 被跳过的链：空 JP 本身是
    // warning 语义，不再报 "no spin/JP definitions"/"JP block has no resonances"；
    // 但该链里与空 JP 无关的硬错误（未知共振态、J/P 不一致、粒子连续性等）仍
    // 照常报告，避免"跳过整条 chain"吞掉非法配置。
    auto validateChain = [&](const DecayChainConfig &chain, bool skip_empty_jp) {
        const std::string ctx = "DecayChains." + (chain.name.empty() ? "<unnamed>" : chain.name);
        if (chain.decay_steps.empty())
            addModelError(ctx + ": chain has no decay steps");

        // 该链声明的中间态（展开格式的顶层 R_* 键 / 紧凑格式 intermediates）
        // 注意：保留链的显式空 JP 块/空中间态已在 parseDecayChains() 末尾剪掉，
        // 因此下面 "no spin/JP definitions" / "JP block has no resonances" 对保留链
        // 只会作为内部不变量触发。
        std::set<std::string> intermediate_names;
        for (const auto &rc : chain.resonance_chains) {
            intermediate_names.insert(rc.intermediate);
            if (rc.spin_chains.empty()) {
                if (!skip_empty_jp)
                    addModelError(ctx + ": intermediate '" + rc.intermediate +
                                  "' has no spin/JP definitions");
                continue;
            }
            for (const auto &sc : rc.spin_chains) {
                if (sc.spin_parity.size() != 2) {
                    addModelError(ctx + ": intermediate '" + rc.intermediate +
                                  "' has an invalid JP block (missing J or P)");
                    continue;
                }
                if (sc.resonances.empty()) {
                    if (!skip_empty_jp)
                        addModelError(ctx + ": intermediate '" + rc.intermediate +
                                      "' JP block has no resonances");
                    continue;
                }
                for (const auto &rname : sc.resonances) {
                    auto rit = resonances_.find(rname);
                    if (rit == resonances_.end()) {
                        addModelError(ctx + ": intermediate '" + rc.intermediate +
                                      "' references unknown resonance '" + rname +
                                      "' (not defined in Resonances)");
                        continue;
                    }
                    // Resonances 里显式写了 J/P 时，必须与 intermediates 的块一致；
                    // 未写 J/P 的条目（哨兵 J=-1/P=0，如 CP 共轭对共享条目）不检查。
                    const ResonanceConfig &rcfg = rit->second;
                    if (rcfg.J >= 0 && rcfg.J != sc.spin_parity[0])
                        addModelError(ctx + ": resonance '" + rname +
                                      "' J does not match intermediate '" +
                                      rc.intermediate + "' JP block");
                    if (rcfg.P != 0 && rcfg.P != sc.spin_parity[1])
                        addModelError(ctx + ": resonance '" + rname +
                                      "' P does not match intermediate '" +
                                      rc.intermediate + "' JP block");
                }
            }
        }

        // 步的粒子连续性：每个 mother/daughter 必须是已声明粒子或该链声明的中间态。
        for (const auto &step : chain.decay_steps) {
            std::string step_desc = step.mother;
            for (size_t di = 0; di < step.daughters.size(); ++di)
                step_desc += (di == 0 ? "->" : "+") + step.daughters[di];
            auto checkName = [&](const std::string &nm) {
                if (particle_names.count(nm) || intermediate_names.count(nm)) return;
                addModelError(ctx + ": decay step " + step_desc +
                              " references unknown particle/intermediate '" + nm + "'");
            };
            checkName(step.mother);
            for (const auto &d : step.daughters) checkName(d);
        }
    };

    for (const auto &chain : decay_chains_) validateChain(chain, false);
    for (const auto &chain : empty_jp_skipped_chains_) validateChain(chain, true);

    if (out) out->insert(out->end(), errs.begin(), errs.end());
    return errs.empty();
}

// 完整链串生成（与 chains_exact 过滤器共用同一实现; containing 非空时只返回包含它的串）
std::vector<std::string> ConfigParser::getExactChainStrings(
    const DecayChainConfig &dc, const std::string &containing) const
{
    std::vector<std::string> out;
    for (const auto &combo : buildCombos(dc)) {
        std::string s = tfpwaString(dc, combo);
        if (containing.empty() || s.find(containing) != std::string::npos)
            out.push_back(std::move(s));
    }
    return out;
}

std::vector<std::string> ConfigParser::getExactChainStrings(
    int chain_idx, const std::string &containing) const
{
    if (chain_idx < 0 || (size_t)chain_idx >= decay_chains_.size()) return {};
    return getExactChainStrings(decay_chains_[chain_idx], containing);
}

std::map<std::string, std::vector<std::string>> ConfigParser::getIdenticalGroups() const
{
    std::map<std::string, std::vector<std::string>> groups;
    for (const auto& p : particles_) {
        if (!p.identical_group.empty()) {
            groups[p.identical_group].push_back(p.name);
        }
    }
    return groups;
}

std::vector<std::string> ConfigParser::getLegends() const
{
    std::vector<std::string> legends;

    for (const auto &chain : decay_chains_) {
        if (!chain.legend_template.empty()) {
            struct PlaceholderInfo {
                std::string full_name;
                std::string base_name;
                int index;
            };

            std::vector<PlaceholderInfo> placeholder_infos;
            std::vector<std::string> template_items;

            // 首先，收集所有唯一的占位符基础名
            std::map<std::string, std::vector<std::string>>
                placeholder_resonances;
            std::map<std::string, PlaceholderInfo>
                placeholder_info_map; // full_name -> PlaceholderInfo

            for (const auto &item : chain.legend_template) {
                template_items.push_back(item);

                // 检查是否是中间态占位符（包含"R_"）
                if (item.find("R_") != std::string::npos) {
                    PlaceholderInfo info;
                    info.full_name = item;

                    // 解析索引语法：R_Kpeta[0]
                    size_t bracket_pos = item.find('[');
                    if (bracket_pos != std::string::npos &&
                        item.back() == ']') {
                        // 带有索引
                        info.base_name = item.substr(0, bracket_pos);
                        std::string index_str = item.substr(
                            bracket_pos + 1, item.length() - bracket_pos - 2);
                        try {
                            info.index = std::stoi(index_str);
                        } catch (...) {
                            info.index = -1; // 索引解析失败
                        }
                    } else {
                        // 无索引
                        info.base_name = item;
                        info.index = -1;
                    }

                    placeholder_infos.push_back(info);
                    placeholder_info_map[info.full_name] = info;

                    // 如果这个基础占位符还没有处理过，收集对应的共振态
                    if (placeholder_resonances.find(info.base_name) ==
                        placeholder_resonances.end()) {
                        std::vector<std::string> resonances;
                        for (const auto &res_chain : chain.resonance_chains) {
                            if (res_chain.intermediate == info.base_name) {
                                for (const auto &spin_chain :
                                     res_chain.spin_chains) {
                                    resonances.insert(
                                        resonances.end(),
                                        spin_chain.resonances.begin(),
                                        spin_chain.resonances.end());
                                }
                                break;
                            }
                        }
                        placeholder_resonances[info.base_name] = resonances;
                    }
                }
            }

            // 如果没有占位符，直接生成legend
            if (placeholder_infos.empty()) {
                std::string legend;
                for (const auto &item : chain.legend_template) {
                    // 检查是否是粒子
                    auto particle_it = std::find_if(
                        particles_.begin(), particles_.end(),
                        [&](const Particle &p) { return p.name == item; });
                    if (particle_it != particles_.end()) {
                        // 粒子，使用其tex（如果是数组，使用所有部分）
                        for (const auto &tex_part : particle_it->tex) {
                            legend += tex_part;
                        }
                    } else {
                        // 检查是否是共振态
                        auto res_it = resonances_.find(item);
                        if (res_it != resonances_.end()) {
                            // 共振态，使用所有tex部分
                            for (const auto &tex_part : res_it->second.tex) {
                                legend += tex_part;
                            }
                        } else {
                            // 字符串字面量，直接添加
                            legend += item;
                        }
                    }
                }
                legends.push_back(legend);
                continue;
            }

            // 按基础名分组：相同基础名的占位符使用同一个共振态
            // 收集唯一的基础名
            std::vector<std::string> unique_base_names;
            for (const auto &info : placeholder_infos) {
                if (std::find(unique_base_names.begin(),
                              unique_base_names.end(),
                              info.base_name) == unique_base_names.end()) {
                    unique_base_names.push_back(info.base_name);
                }
            }

            // 为每个基础名生成共振态选择（所有共振态）
            std::map<std::string, std::vector<std::string>> base_name_choices;
            for (const auto &base_name : unique_base_names) {
                base_name_choices[base_name] =
                    placeholder_resonances[base_name];
            }

            // 生成组合：每个基础名选择一个共振态
            std::vector<std::vector<std::string>> combinations = {{}};
            for (const auto &base_name : unique_base_names) {
                const auto &choices = base_name_choices[base_name];
                std::vector<std::vector<std::string>> temp;
                for (const auto &current_combo : combinations) {
                    for (const auto &choice : choices) {
                        std::vector<std::string> new_combo = current_combo;
                        new_combo.push_back(
                            choice); // 这个choice是该基础名选择的共振态
                        temp.push_back(new_combo);
                    }
                }
                combinations = std::move(temp);
            }

            // 为每个组合生成legend
            for (const auto &combo : combinations) {
                // 创建基础名到共振态的映射
                std::map<std::string, std::string> base_name_to_resonance;
                for (size_t i = 0; i < unique_base_names.size(); ++i) {
                    base_name_to_resonance[unique_base_names[i]] = combo[i];
                }

                // 创建占位符到共振态的映射（通过基础名）
                std::map<std::string, std::string> placeholder_to_resonance;
                for (const auto &info : placeholder_infos) {
                    auto it = base_name_to_resonance.find(info.base_name);
                    if (it != base_name_to_resonance.end()) {
                        placeholder_to_resonance[info.full_name] = it->second;
                    }
                }

                // 直接构建legend字符串
                std::string legend;
                for (const auto &item : template_items) {
                    if (item.find("R_") != std::string::npos) {
                        // 是占位符
                        auto it_placeholder = placeholder_info_map.find(item);
                        auto it_resonance = placeholder_to_resonance.find(item);

                        if (it_placeholder != placeholder_info_map.end() &&
                            it_resonance != placeholder_to_resonance.end()) {
                            const PlaceholderInfo &info =
                                it_placeholder->second;
                            const std::string &resonance_name =
                                it_resonance->second;

                            // 查找共振态的tex数组
                            auto res_it = resonances_.find(resonance_name);
                            if (res_it != resonances_.end()) {
                                const auto &tex_parts = res_it->second.tex;
                                if (info.index >= 0 &&
                                    info.index < (int)tex_parts.size()) {
                                    // 有索引，选择对应的tex部分
                                    legend += tex_parts[info.index];
                                } else if (info.index == -1) {
                                    // 无索引，使用所有tex部分
                                    for (const auto &tex_part : tex_parts) {
                                        legend += tex_part;
                                    }
                                }
                            } else {
                                // 共振态未找到，使用名称
                                legend += resonance_name;
                            }
                        } else {
                            legend += item;
                        }
                    } else {
                        // 普通字符串或粒子名
                        // 检查是否是粒子
                        auto particle_it = std::find_if(
                            particles_.begin(), particles_.end(),
                            [&](const Particle &p) { return p.name == item; });
                        if (particle_it != particles_.end()) {
                            // 粒子，使用其tex（如果是数组，使用所有部分）
                            for (const auto &tex_part : particle_it->tex) {
                                legend += tex_part;
                            }
                        } else {
                            // 字符串字面量，直接添加
                            legend += item;
                        }
                    }
                }

                legends.push_back(legend);
            }
        }
    }

    return legends;
}

void ConfigParser::parseParticles(const YAML::Node &node)
{
    if (!node.IsMap()) {
        addError("Particles must be a mapping of particle_name -> properties");
        return;
    }
    if (node.size() == 0) {
        addError("Particles section contains no particles");
        return;
    }
    std::set<std::string> seen_names;
    for (const auto &particle_node : node) {
        std::string name;
        if (!yamlScalarToString(particle_node.first, name) || trimStr(name).empty()) {
            addError("Particles: particle name must be a non-empty scalar");
            continue;
        }
        name = trimStr(name);
        if (!seen_names.insert(name).second) {
            addError("Particles." + name + ": duplicate particle name");
            continue;
        }
        const std::string ctx = "Particles." + name;
        try {
            const YAML::Node &props = particle_node.second;
            if (!props || !props.IsMap()) {
                addError(ctx + ": properties must be a mapping");
                continue;
            }

            Particle particle;
            particle.name = name;
            bool ok = true;

            // J（物理自旋；存储为 2J+1；允许整数/半整数或 "1/2" 文本）
            double j_val = 0.0;
            std::string err;
            if (!props["J"]) {
                addError(ctx + ": missing J");
                ok = false;
            } else if (!yamlHalfInteger(props["J"], j_val, false, err)) {
                addError(ctx + ": invalid J: " + err);
                ok = false;
            } else {
                particle.spin = static_cast<int>(std::lround(2.0 * j_val + 1.0));
            }

            // P（宇称 ±1）
            int parity = 0;
            if (!props["P"]) {
                addError(ctx + ": missing P");
                ok = false;
            } else if (!yamlStrictInt(props["P"], parity, err) ||
                       (parity != 1 && parity != -1)) {
                addError(ctx + ": P must be +1 or -1");
                ok = false;
            } else {
                particle.parity = parity;
            }

            // mass（允许 0，如 gamma；拒绝负数/非有限）
            double mass = 0.0;
            if (!props["mass"]) {
                addError(ctx + ": missing mass");
                ok = false;
            } else if (!yamlStrictDouble(props["mass"], mass, err)) {
                addError(ctx + ": invalid mass: " + err);
                ok = false;
            } else if (mass < 0.0) {
                addError(ctx + ": mass must be >= 0 (got " + std::to_string(mass) + ")");
                ok = false;
            } else {
                particle.mass = mass;
            }

            // 处理tex字段，可能是字符串或字符串数组；缺失时默认用粒子名字
            // （与 Resonance 的 tex 处理一致；不写 tex 也应能通过解析）
            if (props["tex"]) {
                if (props["tex"].IsSequence()) {
                    for (const auto &tex_part : props["tex"]) {
                        std::string t;
                        if (!yamlScalarToString(tex_part, t)) {
                            addError(ctx + ": tex entries must be strings");
                            ok = false;
                            continue;
                        }
                        particle.tex.push_back(t);
                    }
                } else {
                    std::string t;
                    if (!yamlScalarToString(props["tex"], t)) {
                        addError(ctx + ": tex must be a string or a list of strings");
                        ok = false;
                    } else {
                        particle.tex.push_back(t);
                    }
                }
            } else {
                particle.tex.push_back(name);
            }

            // 处理极化设置: polarization: [1, -1] 表示仅 m=±1
            if (props["polarization"]) {
                if (!props["polarization"].IsSequence()) {
                    addError(ctx + ": polarization must be a sequence (e.g. [1, -1])");
                    ok = false;
                } else {
                    for (const auto &m_node : props["polarization"]) {
                        double m_val = 0.0;
                        if (!yamlHalfInteger(m_node, m_val, true, err)) {
                            addError(ctx + ": invalid polarization entry: " + err);
                            ok = false;
                            continue;
                        }
                        int two_m = static_cast<int>(std::lround(2.0 * m_val));
                        particle.polarization_2m.push_back(two_m);
                    }
                }
            }

            if (ok) particles_.push_back(particle);
        } catch (const std::exception &e) {
            addError(ctx + ": " + e.what());
        }
    }
    if (particles_.empty())
        addError("Particles section contains no valid particles");
}

// Constraints.identical: 全同粒子分组。需在 DecayChains 之前调用（对称化检测可见）。
void ConfigParser::parseIdenticalGroups(const YAML::Node &node)
{
    if (!node || node.IsNull() || !node.IsSequence() || node.size() == 0) {
        addError("Constraints.identical must be a non-empty sequence of particle-name groups");
        return;
    }
    std::set<std::string> known;
    for (const auto &p : particles_) known.insert(p.name);

    int group_idx = 1;
    for (size_t gi = 0; gi < node.size(); ++gi) {
        const std::string gctx = "Constraints.identical[" + std::to_string(gi) + "]";
        const int this_group = group_idx++;
        const YAML::Node &group = node[gi];
        if (!group.IsSequence() || group.size() == 0) {
            addError(gctx + " must be a non-empty sequence of particle names");
            continue;
        }
        std::vector<std::string> names;
        bool ok = true;
        for (size_t ni = 0; ni < group.size(); ++ni) {
            std::string nm;
            if (!yamlScalarToString(group[ni], nm) || trimStr(nm).empty()) {
                addError(gctx + "[" + std::to_string(ni) +
                         "] must be a non-empty particle name");
                ok = false;
                continue;
            }
            nm = trimStr(nm);
            if (!known.count(nm)) {
                addError(gctx + " references unknown particle '" + nm + "'");
                ok = false;
                continue;
            }
            names.push_back(nm);
        }
        if (!ok) continue;
        const std::string group_name = "identical" + std::to_string(this_group);
        for (auto &p : particles_) {
            for (const auto &nm : names) {
                if (p.name == nm) p.identical_group = group_name;
            }
        }
    }

    // 保留旧行为：同一分组内粒子自旋不一致时给出 warning（非致命）。
    auto groups = getIdenticalGroups();
    for (const auto &[gname, pnames] : groups) {
        if (pnames.empty()) continue;
        int ref_spin = -1;
        for (const auto &p : particles_) {
            if (p.name == pnames[0]) { ref_spin = p.spin; break; }
        }
        for (const auto &nm : pnames) {
            for (const auto &p : particles_) {
                if (p.name == nm && p.spin != ref_spin) {
                    std::cerr << "Warning: identical group \"" << gname
                              << "\" contains particles with different spins" << std::endl;
                }
            }
        }
    }
}

void ConfigParser::parseData(const YAML::Node &node)
{
    if (!node.IsMap()) {
        addError("Data must be a mapping");
        return;
    }

    auto parseStringList = [&](const char *key, bool is_order) {
        YAML::Node v = node[key];
        if (!v) return;
        if (v.IsNull()) {
            addError(std::string("Data.") + key + " is empty");
            return;
        }
        if (!v.IsSequence()) {
            addError(std::string("Data.") + key + " must be a sequence");
            return;
        }
        std::vector<std::string> list;
        for (size_t i = 0; i < v.size(); ++i) {
            std::string s;
            if (!yamlScalarToString(v[i], s) || trimStr(s).empty()) {
                addError(std::string("Data.") + key + "[" + std::to_string(i) +
                         "] must be a non-empty string");
                return;
            }
            list.push_back(s);
        }
        if (is_order) data_order_ = std::move(list);
        else data_files_[key] = std::move(list);
    };

    parseStringList("order", true);
    parseStringList("data", false);
    parseStringList("phsp", false);
    parseStringList("phsp_truth", false);
    parseStringList("phsp_truth_weights", false);
    parseStringList("bkg", false);
    parseStringList("bkg_weights", false);
    parseStringList("data_weights", false);
    parseStringList("phsp_weights", false);

    // 粒子连续性：Data.order 中声明的末态必须都在 Particles 表中。
    // 注意：这里只校验声明连续性，不检查 Data.file 指向的文件是否存在
    // （文件存在性由运行期 DataReader 检查）。
    if (!data_order_.empty()) {
        std::set<std::string> known;
        for (const auto &p : particles_) known.insert(p.name);
        for (const auto &nm : data_order_) {
            if (!known.count(nm))
                addError("Data.order references unknown particle '" + nm +
                         "' (not defined in Particles)");
        }
    }
}

// 空 JP 块收尾（逐 chain）：
//   1) 丢弃 resonances.empty() 的 spin_chain（防御性；解析器不再创建空共振列表）；
//   2) 由 decay_steps 的 mother/daughters（排除已声明粒子名）确定 chain 实际使用
//      的中间态；若某个被使用中间态被"显式声明"过（有 resonance_chains 条目）但
//      剪掉空 JP 后已无任何 spin_chain → 返回 false（整条 chain 跳过）；
//   3) 未被该 chain 使用、或已多余的空中间态声明只从该链剪掉，不误杀 chain；
//   4) 从未声明过（原本就没有 resonance_chains 条目）的中间态不在这里处理，
//      保留给 validateModel() 的 "unknown particle/intermediate" 硬错误。
static bool pruneEmptyJpForChain(DecayChainConfig &dc,
                                 const std::set<std::string> &particle_names,
                                 std::vector<std::string> &empty_used_out)
{
    for (auto &rc : dc.resonance_chains) {
        rc.spin_chains.erase(
            std::remove_if(rc.spin_chains.begin(), rc.spin_chains.end(),
                           [](const SpinChainConfig &sc) {
                               return sc.resonances.empty();
                           }),
            rc.spin_chains.end());
    }

    std::set<std::string> used;
    auto noteUsed = [&](const std::string &nm) {
        if (!particle_names.count(nm)) used.insert(nm);
    };
    for (const auto &step : dc.decay_steps) {
        noteUsed(step.mother);
        for (const auto &d : step.daughters) noteUsed(d);
    }

    std::set<std::string> declared, usable;
    for (const auto &rc : dc.resonance_chains) {
        declared.insert(rc.intermediate);
        if (!rc.spin_chains.empty()) usable.insert(rc.intermediate);
    }
    empty_used_out.clear();
    for (const auto &nm : used)
        if (declared.count(nm) && !usable.count(nm))
            empty_used_out.push_back(nm);
    if (!empty_used_out.empty()) return false;

    dc.resonance_chains.erase(
        std::remove_if(dc.resonance_chains.begin(), dc.resonance_chains.end(),
                       [](const ResonanceChainConfig &rc) {
                           return rc.spin_chains.empty();
                       }),
        dc.resonance_chains.end());
    return true;
}

void ConfigParser::parseDecayChains(const YAML::Node &node)
{
    // Build set of known particle names for compact format detection
    std::set<std::string> particle_names;
    for (const auto& p : particles_) particle_names.insert(p.name);

    if (!node.IsMap()) {
        addError("DecayChains must be a mapping of chain_name -> chain definition");
        return;
    }

    for (const auto &chain_node : node) {
        const size_t chain_start = decay_chains_.size();
        std::string chain_name;
        if (!yamlScalarToString(chain_node.first, chain_name) ||
            trimStr(chain_name).empty()) {
            addError("DecayChains: chain name must be a non-empty scalar");
            continue;
        }
        chain_name = trimStr(chain_name);
        const std::string process_ctx = "DecayChains." + chain_name;
        try {
            const YAML::Node &chain_data = chain_node.second;
            if (!chain_data || !chain_data.IsMap()) {
                addError(process_ctx + ": chain definition must be a mapping");
                continue;
            }

            // ---------------------------------------------------------------
            // Detect compact format:
            //   No "decay" key, has a particle-name key whose value is a
            //   sequence of [bachelor, intermediate] pairs.
            // ---------------------------------------------------------------
            std::string mother;
            bool is_compact = false;
            bool compact_malformed = false;

            if (!chain_data["decay"]) {
                for (const auto& kv : chain_data) {
                    std::string key;
                    if (!yamlScalarToString(kv.first, key)) continue;
                    key = trimStr(key);
                    if (key == "intermediates" || key == "legend" ||
                        key == "legends" || key == "symmetrize")
                        continue;
                    if (particle_names.count(key) && kv.second.IsSequence()) {
                        // Must be a sequence of [bachelor, intermediate, {opts}] pairs
                        if (kv.second.size() > 0 &&
                            kv.second[0].IsSequence() &&
                            kv.second[0].size() >= 2) {
                            mother = key;
                            is_compact = true;
                            break;
                        }
                        compact_malformed = true;
                    }
                }
            }
            if (!is_compact && !chain_data["decay"] &&
                (compact_malformed || chain_data["intermediates"] ||
                 chain_data["legends"])) {
                addError(process_ctx + ": malformed compact chain definition "
                         "(expected mother: [[bachelor, intermediate, opts?], ...] "
                         "plus intermediates/legends)");
                continue;
            }

        if (is_compact) {
            // ============================================================
            // Compact format — expand one block into N DecayChainConfigs
            // ============================================================
            const auto& channels = chain_data[mother];
            // 本块展开链的起点（链名统一加完整中间态路径时只处理本块）
            size_t start_ci = decay_chains_.size();

            // --- Parse intermediate decays ---
            // Single mode:  R_KK: [Kp, Km]  or  [Kp, Km, {opts}]
            // Multi mode:   R1: [[R2, R3], [R4, R5, {p_break: true}]]
            struct IntDecay {
                std::string d1, d2;
                bool has_bf = true;
                bool has_bf_explicit = false; // YAML 是否显式给出 has_bf
                double bf_d = NAN;
                bool p_break = false;
                std::vector<std::vector<int>> sl_filter; // 允许的 [S, L] 分波; 空 = 全允许
            };
            std::map<std::string, std::vector<IntDecay>> int_decay_modes;

            auto parseBFDOption = [&](const YAML::Node &v, double &out,
                                      const std::string &where) -> bool {
                std::string err;
                if (!yamlStrictDouble(v, out, err)) {
                    addError(where + ": bf_d: " + err);
                    return false;
                }
                if (out < 0.0) {
                    addError(where + ": bf_d must be >= 0");
                    return false;
                }
                return true;
            };

            auto parseOneMode = [&](const YAML::Node &mode_node,
                                    const std::string &key, size_t mode_idx,
                                    IntDecay &id) -> bool {
                const std::string where = "intermediate '" + key + "' decay mode " +
                                          std::to_string(mode_idx);
                if (!mode_node || !mode_node.IsSequence()) {
                    addError(process_ctx + ": " + where +
                             " must be a sequence [d1, d2, opts?]");
                    return false;
                }
                if (mode_node.size() < 2 || mode_node.size() > 3) {
                    addError(process_ctx + ": " + where +
                             " must have exactly 2 daughters and optional options mapping");
                    return false;
                }
                std::string d1, d2;
                if (!yamlScalarToString(mode_node[0], d1) || trimStr(d1).empty() ||
                    !yamlScalarToString(mode_node[1], d2) || trimStr(d2).empty()) {
                    addError(process_ctx + ": " + where +
                             ": daughters must be non-empty particle names");
                    return false;
                }
                id.d1 = trimStr(d1);
                id.d2 = trimStr(d2);
                if (mode_node.size() == 3) {
                    const YAML::Node &dopts = mode_node[2];
                    if (!dopts || !dopts.IsMap()) {
                        addError(process_ctx + ": " + where +
                                 ": optional third element must be a mapping");
                        return false;
                    }
                    std::string err;
                    bool ok = true;
                    if (dopts["has_bf"]) {
                        bool hb = true;
                        if (!yamlStrictBool(dopts["has_bf"], hb, err)) {
                            addError(process_ctx + ": " + where + ": has_bf: " + err);
                            ok = false;
                        } else {
                            id.has_bf = hb;
                            id.has_bf_explicit = true;
                        }
                    }
                    if (dopts["bf_d"]) {
                        if (!parseBFDOption(dopts["bf_d"], id.bf_d,
                                            process_ctx + ": " + where))
                            ok = false;
                    }
                    if (dopts["p_break"]) {
                        bool pb = false;
                        if (!yamlStrictBool(dopts["p_break"], pb, err)) {
                            addError(process_ctx + ": " + where + ": p_break: " + err);
                            ok = false;
                        } else {
                            id.p_break = pb;
                        }
                    }
                    // 分波白名单: sl=[S,L] 或 ls=[L,S]（S 为物理自旋）→ 内部 {2S+1, L}
                    if (dopts["ls"]) {
                        std::vector<std::vector<int>> sl;
                        if (!parseSLFilterChecked(dopts["ls"], true, sl, err)) {
                            addError(process_ctx + ": " + where + ": ls: " + err);
                            ok = false;
                        } else {
                            id.sl_filter = std::move(sl);
                        }
                    } else if (dopts["sl"]) {
                        std::vector<std::vector<int>> sl;
                        if (!parseSLFilterChecked(dopts["sl"], false, sl, err)) {
                            addError(process_ctx + ": " + where + ": sl: " + err);
                            ok = false;
                        } else {
                            id.sl_filter = std::move(sl);
                        }
                    }
                    if (!ok) return false;
                }
                return true;
            };

            for (const auto &kv : chain_data) {
                std::string key;
                if (!yamlScalarToString(kv.first, key)) {
                    addError(process_ctx + ": intermediate key must be a scalar name");
                    continue;
                }
                key = trimStr(key);
                if (key == mother || key == "intermediates" || key == "legend" ||
                    key == "legends" || key == "symmetrize")
                    continue;
                const YAML::Node &modes_node = kv.second;
                if (!modes_node || modes_node.IsNull()) {
                    addError(process_ctx + ": intermediate '" + key +
                             "' has an empty decay definition");
                    continue;
                }
                if (!modes_node.IsSequence()) {
                    addError(process_ctx + ": intermediate '" + key +
                             "' must be a sequence of decay modes");
                    continue;
                }
                if (modes_node.size() == 0) {
                    addError(process_ctx + ": intermediate '" + key +
                             "' has no decay modes");
                    continue;
                }
                if (modes_node[0].IsSequence()) {
                    // Multi-mode: [[R2,R3], [R4,R5], ...]
                    std::vector<IntDecay> parsed;
                    for (size_t mi = 0; mi < modes_node.size(); ++mi) {
                        IntDecay id;
                        if (parseOneMode(modes_node[mi], key, mi, id))
                            parsed.push_back(id);
                    }
                    if (!parsed.empty()) int_decay_modes[key] = std::move(parsed);
                } else if (modes_node[0].IsScalar()) {
                    // Single mode: [Kp, Km]
                    IntDecay id;
                    if (parseOneMode(modes_node, key, 0, id))
                        int_decay_modes[key].push_back(id);
                } else {
                    addError(process_ctx + ": intermediate '" + key +
                             "' has a malformed decay mode");
                }
            }

            // Helper: get default mode for an intermediate (for BFS)
            auto getDecayMode = [&](const std::string& name, size_t idx = 0) -> const IntDecay* {
                auto it = int_decay_modes.find(name);
                if (it == int_decay_modes.end() || idx >= it->second.size()) return nullptr;
                return &it->second[idx];
            };

            // --- Parse intermediates resonance sub-block ---
            // Two formats:
            //   Explicit JP:  R_KK: [{J: 1, P: -1}: [phi1680]]
            //   Auto-detect:  R_KK: [phi1680]   or   [phi1680, phi2170]
            std::map<std::string, ResonanceChainConfig> res_chain_map;
            const YAML::Node inter_node = chain_data["intermediates"];
            if (inter_node) {
                if (inter_node.IsNull()) {
                    addError(process_ctx + ": intermediates section is empty");
                } else if (!inter_node.IsMap()) {
                    addError(process_ctx + ": intermediates must be a mapping");
                } else {
                    for (const auto &res_node : inter_node) {
                        std::string int_name;
                        if (!yamlScalarToString(res_node.first, int_name) ||
                            trimStr(int_name).empty()) {
                            addError(process_ctx +
                                     ": intermediate name must be a non-empty scalar");
                            continue;
                        }
                        int_name = trimStr(int_name);
                        const std::string ictx =
                            process_ctx + ": intermediate '" + int_name + "'";
                        ResonanceChainConfig res_chain;
                        res_chain.intermediate = int_name;

                        const YAML::Node &entries = res_node.second;
                        if (!entries || entries.IsNull() ||
                            (entries.IsSequence() && entries.size() == 0)) {
                            // 空中间态声明（R_xxx: [] / R_xxx: null）：只记录为
                            // "显式声明但为空"，由末尾 pruneEmptyJpForChain 决定
                            // 是否跳过整条 chain；这里不报错。
                            std::cerr << "Warning: ignoring empty JP block list for "
                                         "intermediate '"
                                      << int_name << "' in " << process_ctx
                                      << std::endl;
                            res_chain_map[int_name] = res_chain;
                            continue;
                        }
                        if (!entries.IsSequence()) {
                            addError(ictx + ": must be a sequence of spin/JP entries");
                            res_chain_map[int_name] = res_chain;
                            continue;
                        }

                        for (const auto &spin_node : entries) {
                            if (spin_node.IsMap()) {
                                // Explicit JP: {[J:1,P:-1]: [phi1680]}
                                // 空 mapping（- {}）没有 J/P 键：不是"空 JP 块"（空块指
                                // 值为 []/null），按缺失 J/P 的非法结构硬报错。
                                if (spin_node.size() == 0) {
                                    addError(ictx + ": JP block is empty (missing J and P; "
                                             "expected mapping like [J: 1, P: -1]: [res])");
                                    continue;
                                }
                                for (const auto &spin_pair : spin_node) {
                                    int spin_2j1 = 0, parity = 0;
                                    std::string jerr;
                                    if (!parseJpSequence(spin_pair.first, spin_2j1,
                                                         parity, jerr)) {
                                        addError(ictx + ": " + jerr);
                                        continue;
                                    }
                                    if (!spin_pair.second ||
                                        spin_pair.second.IsNull() ||
                                        (spin_pair.second.IsSequence() &&
                                         spin_pair.second.size() == 0)) {
                                        // 空 JP 块（[J: .., P: ..]: [] 或 null）：
                                        // 仅忽略本块，同链其它非空 JP 块继续生效。
                                        std::cerr << "Warning: ignoring empty JP block "
                                                     "for intermediate '"
                                                  << int_name << "' in " << process_ctx
                                                  << " ("
                                                  << jpBlockLabel(spin_2j1, parity)
                                                  << ")" << std::endl;
                                        continue;
                                    }
                                    if (!spin_pair.second.IsSequence()) {
                                        addError(ictx + ": JP block value must be a "
                                                 "sequence of resonance names");
                                        continue;
                                    }
                                    std::vector<std::string> rnames;
                                    bool ok = true;
                                    for (size_t ri = 0; ri < spin_pair.second.size(); ++ri) {
                                        std::string rn;
                                        if (!yamlScalarToString(spin_pair.second[ri], rn) ||
                                            trimStr(rn).empty()) {
                                            addError(ictx + ": resonance name at index " +
                                                     std::to_string(ri) +
                                                     " must be a non-empty string");
                                            ok = false;
                                            continue;
                                        }
                                        rnames.push_back(trimStr(rn));
                                    }
                                    if (!ok) continue;
                                    SpinChainConfig spin_chain;
                                    spin_chain.spin_parity = {spin_2j1, parity};
                                    spin_chain.resonances = std::move(rnames);
                                    res_chain.spin_chains.push_back(std::move(spin_chain));
                                }
                            } else if (spin_node.IsSequence()) {
                                // Auto-detect: [[phi1680]] / [[phi1680, phi2170]]
                                // Group resonances by (J, P) from the Resonances section
                                if (spin_node.size() == 0) {
                                    // 空 auto-detect 块（R_xxx: [[]] 或空列表项）按空 JP 块忽略。
                                    std::cerr << "Warning: ignoring empty JP block for "
                                                 "intermediate '"
                                              << int_name << "' in " << process_ctx
                                              << " (auto-detect resonance list is empty)"
                                              << std::endl;
                                    continue;
                                }
                                std::map<std::pair<int, int>,
                                         std::vector<std::string>> jp_groups;
                                for (const auto &rname_node : spin_node) {
                                    std::string rname;
                                    if (!yamlScalarToString(rname_node, rname) ||
                                        trimStr(rname).empty()) {
                                        addError(ictx + ": auto-detect resonance names "
                                                 "must be non-empty strings");
                                        continue;
                                    }
                                    rname = trimStr(rname);
                                    auto rit = resonances_.find(rname);
                                    if (rit == resonances_.end()) {
                                        addError(ictx + ": auto-detect references unknown "
                                                 "resonance '" + rname +
                                                 "' (not defined in Resonances)");
                                        continue;
                                    }
                                    if (rit->second.J < 0 ||
                                        (rit->second.P != 1 && rit->second.P != -1)) {
                                        // Resonances 段未写 J/P：auto-detect 无法推断量子数，
                                        // 必须用显式 [J: .., P: ..] 写法
                                        addError(ictx + ": auto-detect requires resonance '" +
                                                 rname + "' to define J and P in "
                                                 "Resonances; use explicit "
                                                 "[J: .., P: ..]: [" + rname + "] instead");
                                        continue;
                                    }
                                    jp_groups[{rit->second.J, rit->second.P}].push_back(rname);
                                }
                                for (const auto &[jp, names] : jp_groups) {
                                    SpinChainConfig spin_chain;
                                    spin_chain.spin_parity = {jp.first, jp.second};
                                    spin_chain.resonances = names;
                                    res_chain.spin_chains.push_back(std::move(spin_chain));
                                }
                            } else {
                                addError(ictx + ": entry must be a mapping "
                                         "[J: .., P: ..]: [res...] or a sequence [res...]");
                            }
                        }
                        res_chain_map[int_name] = res_chain;
                    }
                }
            }

            // --- legends: one per channel ---
            std::vector<std::vector<std::string>> all_legends;
            if (chain_data["legends"]) {
                const YAML::Node &leg_node = chain_data["legends"];
                if (!leg_node.IsSequence()) {
                    addError(process_ctx + ": legends must be a sequence of rules");
                } else {
                    for (size_t li = 0; li < leg_node.size(); ++li) {
                        const YAML::Node &leg = leg_node[li];
                        if (!leg.IsSequence()) {
                            addError(process_ctx + ": legends[" + std::to_string(li) +
                                     "] must be a sequence of strings");
                            continue;
                        }
                        std::vector<std::string> rule;
                        bool ok = true;
                        for (const auto &part : leg) {
                            std::string s;
                            if (!yamlScalarToString(part, s)) {
                                addError(process_ctx + ": legends[" +
                                         std::to_string(li) +
                                         "] entries must be strings");
                                ok = false;
                                break;
                            }
                            rule.push_back(s);
                        }
                        if (ok) all_legends.push_back(std::move(rule));
                    }
                }
            }

            // 规则选择：优先按占位符（R_*）与链上中间态做内容匹配，而不是只按
            // "展开链序号"。否则 config 的 legends 列表顺序与 Jpsi 下的 channel
            // 顺序不一致时（例如 legends 写成 R_KpKm, R_Kpgamma, R_Kmgamma，
            // channel 却是 R_KpKm, R_Kmgamma, R_Kpgamma），后面的链会拿到
            // 指向别的中间态的规则 → getLegends 静默生成 0 条图例，看起来像
            // "只有第一个 decay chain 有图例/图"。
            // 同一中间态的多模式规则（如两条 R_Keta）占位符相同，仍按原顺序取用。
            std::vector<bool> legend_rule_used(all_legends.size(), false);
            auto rule_placeholder_bases =
                [](const std::vector<std::string>& rule) {
                    std::vector<std::string> bases;
                    for (const auto& item : rule) {
                        if (item.find("R_") == std::string::npos) continue;
                        const size_t b = item.find('[');
                        const std::string base =
                            (b != std::string::npos && !item.empty() &&
                             item.back() == ']')
                                ? item.substr(0, b) : item;
                        if (std::find(bases.begin(), bases.end(), base) ==
                            bases.end())
                            bases.push_back(base);
                    }
                    return bases;
                };
            auto pick_legend_rule = [&](const DecayChainConfig& ch) -> int {
                // 1) 占位符全部命中本链中间态的规则（内容匹配）
                for (size_t i = 0; i < all_legends.size(); ++i) {
                    if (legend_rule_used[i]) continue;
                    const auto bases = rule_placeholder_bases(all_legends[i]);
                    if (bases.empty()) continue;
                    bool ok = true;
                    for (const auto& base : bases) {
                        bool found = false;
                        for (const auto& rc : ch.resonance_chains)
                            if (rc.intermediate == base) { found = true; break; }
                        if (!found) { ok = false; break; }
                    }
                    if (ok) return (int)i;
                }
                // 2) 无占位符的纯文本规则（generic）
                for (size_t i = 0; i < all_legends.size(); ++i) {
                    if (legend_rule_used[i]) continue;
                    if (rule_placeholder_bases(all_legends[i]).empty())
                        return (int)i;
                }
                // 3) 都不匹配：按原顺序取第一条未用规则（兼容不写 R_ 的写法）
                for (size_t i = 0; i < all_legends.size(); ++i)
                    if (!legend_rule_used[i]) return (int)i;
                return -1;
            };
            auto assign_legend = [&](DecayChainConfig& ch,
                                     const std::vector<std::string>& ch_legend,
                                     bool from_opts,
                                     const std::string& intermediate,
                                     const std::string& bachelor) {
                if (from_opts) {
                    ch.legend_template = ch_legend;
                    return;
                }
                const int idx = pick_legend_rule(ch);
                if (idx >= 0) {
                    legend_rule_used[(size_t)idx] = true;
                    ch.legend_template = all_legends[(size_t)idx];
                } else {
                    ch.legend_template =
                        std::vector<std::string>{intermediate, " ", bachelor};
                }
            };

            // --- Expand each channel: for multi-mode intermediates, generate one chain per mode ---
            for (const auto& ch : channels) {
                if (!ch.IsSequence() || ch.size() < 2 || ch.size() > 3) {
                    addError(process_ctx + ": channel entry must be "
                             "[bachelor, intermediate, opts?] with exactly 2 daughters");
                    continue;
                }
                std::string bachelor, intermediate;
                if (!yamlScalarToString(ch[0], bachelor) || trimStr(bachelor).empty() ||
                    !yamlScalarToString(ch[1], intermediate) ||
                    trimStr(intermediate).empty()) {
                    addError(process_ctx + ": channel daughters must be non-empty "
                             "particle/intermediate names");
                    continue;
                }
                bachelor = trimStr(bachelor);
                intermediate = trimStr(intermediate);

                // Parse per-channel constraints (3rd element) — overrides all defaults
                bool ch_has_bf1 = true, ch_has_bf2 = true;
                bool ch_has_bf1_explicit = false, ch_has_bf2_explicit = false;
                double ch_bf_d1 = NAN, ch_bf_d2 = NAN;
                bool ch_p_break1 = false, ch_p_break2 = false;
                bool has_ch_p_break = false;
                std::vector<std::vector<int>> ch_sl_filter; // 第一步 (mother) 的分波白名单
                std::vector<std::string> ch_legend;   // 本行显式 legend 覆盖 (opts["legend"])
                bool ch_legend_from_opts = false;      // opts 显式给出时整行共用、不消耗规则
                bool ch_opts_ok = true;
                const std::string cctx = process_ctx + ": channel '" + bachelor + "+" +
                                         intermediate + "'";

                if (ch.size() == 3) {
                    if (!ch[2].IsMap()) {
                        addError(cctx + ": optional third element must be a mapping");
                        continue;
                    }
                    const auto& opts = ch[2];
                    if (opts["legend"]) {
                        const YAML::Node &ln = opts["legend"];
                        if (!ln.IsSequence()) {
                            addError(cctx + ": legend must be a sequence of strings");
                            ch_opts_ok = false;
                        } else {
                            for (const auto &part : ln) {
                                std::string s;
                                if (!yamlScalarToString(part, s)) {
                                    addError(cctx + ": legend entries must be strings");
                                    ch_opts_ok = false;
                                    break;
                                }
                                ch_legend.push_back(s);
                            }
                            ch_legend_from_opts = ch_opts_ok;
                        }
                    }
                    if (opts["has_bf"]) {
                        std::string err;
                        bool hb1 = true, hb2 = true;
                        if (opts["has_bf"].IsSequence()) {
                            if (opts["has_bf"].size() != 2 ||
                                !yamlStrictBool(opts["has_bf"][0], hb1, err) ||
                                !yamlStrictBool(opts["has_bf"][1], hb2, err)) {
                                addError(cctx + ": has_bf must be true/false or "
                                         "[has_bf1, has_bf2]");
                                ch_opts_ok = false;
                            }
                        } else {
                            if (!yamlStrictBool(opts["has_bf"], hb1, err)) {
                                addError(cctx + ": has_bf: " + err);
                                ch_opts_ok = false;
                            }
                            hb2 = hb1;
                        }
                        if (ch_opts_ok) {
                            ch_has_bf1 = hb1;
                            ch_has_bf2 = hb2;
                            ch_has_bf1_explicit = true;
                            ch_has_bf2_explicit = true;
                        }
                    }
                    if (opts["bf_d"]) {
                        if (opts["bf_d"].IsSequence()) {
                            double d1 = 0.0, d2 = 0.0;
                            if (opts["bf_d"].size() != 2 ||
                                !parseBFDOption(opts["bf_d"][0], d1, cctx) ||
                                !parseBFDOption(opts["bf_d"][1], d2, cctx)) {
                                addError(cctx + ": bf_d sequence must contain exactly "
                                         "two non-negative numbers");
                                ch_opts_ok = false;
                            } else {
                                ch_bf_d1 = d1;
                                ch_bf_d2 = d2;
                            }
                        } else {
                            double d = 0.0;
                            if (!parseBFDOption(opts["bf_d"], d, cctx)) {
                                ch_opts_ok = false;
                            } else {
                                ch_bf_d1 = ch_bf_d2 = d;
                            }
                        }
                    }
                    if (opts["p_break"]) {
                        std::string err;
                        bool pb1 = false, pb2 = false;
                        if (opts["p_break"].IsSequence()) {
                            if (opts["p_break"].size() != 2 ||
                                !yamlStrictBool(opts["p_break"][0], pb1, err) ||
                                !yamlStrictBool(opts["p_break"][1], pb2, err)) {
                                addError(cctx + ": p_break must be true/false or "
                                         "[p_break1, p_break2]");
                                ch_opts_ok = false;
                            }
                        } else {
                            if (!yamlStrictBool(opts["p_break"], pb1, err)) {
                                addError(cctx + ": p_break: " + err);
                                ch_opts_ok = false;
                            }
                            pb2 = pb1;
                        }
                        if (ch_opts_ok) {
                            has_ch_p_break = true;
                            ch_p_break1 = pb1;
                            ch_p_break2 = pb2;
                        }
                    }
                    // 分波白名单(作用于第一步): sl=[S,L] 或 ls=[L,S]（S 物理自旋）→ 内部 {2S+1, L}
                    if (opts["ls"]) {
                        std::string err;
                        std::vector<std::vector<int>> sl;
                        if (!parseSLFilterChecked(opts["ls"], true, sl, err)) {
                            addError(cctx + ": ls: " + err);
                            ch_opts_ok = false;
                        } else {
                            ch_sl_filter = std::move(sl);
                        }
                    } else if (opts["sl"]) {
                        std::string err;
                        std::vector<std::vector<int>> sl;
                        if (!parseSLFilterChecked(opts["sl"], false, sl, err)) {
                            addError(cctx + ": sl: " + err);
                            ch_opts_ok = false;
                        } else {
                            ch_sl_filter = std::move(sl);
                        }
                    }
                }
                if (!ch_opts_ok) continue;

                // --- Determine multi-mode iteration driver ---
                // Priority: intermediate modes > bachelor modes
                size_t n_modes = 1;
                bool bachelor_drives_modes = false;
                {
                    auto modes_it = int_decay_modes.find(intermediate);
                    if (modes_it != int_decay_modes.end()) {
                        n_modes = modes_it->second.size();
                    } else {
                        auto bmodes_it = int_decay_modes.find(bachelor);
                        if (bmodes_it != int_decay_modes.end()) {
                            n_modes = bmodes_it->second.size();
                            bachelor_drives_modes = true;
                        }
                    }
                }

                for (size_t mi = 0; mi < n_modes; ++mi) {
                    // Multi-mode filter: skip modes that duplicate the other daughter
                    if (n_modes > 1) {
                        if (bachelor_drives_modes) {
                            const IntDecay* mode = getDecayMode(bachelor, mi);
                            if (mode && (mode->d1 == intermediate || mode->d2 == intermediate))
                                continue;
                        } else {
                            const IntDecay* mode = getDecayMode(intermediate, mi);
                            if (mode && (mode->d1 == bachelor || mode->d2 == bachelor))
                                continue;
                        }
                    }

                    DecayChainConfig chain;
                    chain.name = chain_name;  // 占位; 完整中间态路径名在块末统一生成

                    // --- Step 1: mother → bachelor + intermediate ---
                    DecayStep step1;
                    step1.mother = mother;
                    step1.daughters = {bachelor, intermediate};
                    step1.has_bf = ch_has_bf1;
                    step1.has_bf_explicit = ch_has_bf1_explicit;
                    step1.bf_d = ch_bf_d1;
                    step1.p_break = ch_p_break1;
                    step1.sl_filter = ch_sl_filter;
                    chain.decay_steps.push_back(step1);

                    // --- Determine which daughters are intermediates (not known particles) ---
                    bool intermediate_decays = (int_decay_modes.count(intermediate) > 0);
                    bool bachelor_decays = (int_decay_modes.count(bachelor) > 0);

                    // Push resonance chains for daughters that have JP but no decay mode
                    if (!intermediate_decays && res_chain_map.count(intermediate))
                        chain.resonance_chains.push_back(res_chain_map[intermediate]);
                    if (!bachelor_decays && res_chain_map.count(bachelor))
                        chain.resonance_chains.push_back(res_chain_map[bachelor]);

                    // If neither daughter decays further, emit and finish
                    if (!intermediate_decays && !bachelor_decays) {
                        assign_legend(chain, ch_legend, ch_legend_from_opts,
                                      intermediate, bachelor);
                        decay_chains_.push_back(chain);
                        continue;
                    }

                    // --- DFS 多分支展开中间态 ---
                    // 深层中间态对"每个无冲突模式"各展开一条链分支(物理上不同的
                    // 粒子分配, 如 π⁺π⁻π⁺π⁻ 的两种配对); 同名兄弟
                    // (R_4pi0→R_2pi0+R_2pi0) 模式序号递增约束(last_mode) →
                    // {a,b} 与 {b,a} 只生成一次。
                    // used = 链中已出现的粒子(行级 bachelor/intermediate + 已展开
                    // 模式的子粒子), 与行级 multi-mode filter 同一约束的递归推广。
                    struct BFSItem {
                        std::string name;
                        bool is_first;
                        bool has_bf, has_bf_explicit, pb;
                        double bf_d;
                        std::vector<std::vector<int>> sl; // 该步的分波白名单
                    };
                    struct ChainState {
                        std::vector<std::string> used;        // 链中已出现的粒子
                        std::map<std::string, int> last_mode; // 同名兄弟最近选中的模式
                    };
                    std::vector<BFSItem> items;
                    if (intermediate_decays) {
                        const IntDecay* ifm = getDecayMode(intermediate,
                            bachelor_drives_modes ? 0 : mi);
                        items.push_back({intermediate, !bachelor_drives_modes,
                            ch_has_bf2_explicit ? ch_has_bf2
                                : (ifm && ifm->has_bf_explicit ? ifm->has_bf : true),
                            ch_has_bf2_explicit || (ifm && ifm->has_bf_explicit),
                            has_ch_p_break ? ch_p_break2 : (ifm ? ifm->p_break : false),
                            !std::isnan(ch_bf_d2) ? ch_bf_d2
                                : (ifm && !std::isnan(ifm->bf_d) ? ifm->bf_d : NAN),
                            ifm ? ifm->sl_filter : std::vector<std::vector<int>>{}});
                    }
                    if (bachelor_decays) {
                        const IntDecay* bm = getDecayMode(bachelor,
                            bachelor_drives_modes ? mi : 0);
                        items.push_back({bachelor, bachelor_drives_modes,
                            bm && bm->has_bf_explicit ? bm->has_bf : true,
                            bm && bm->has_bf_explicit,
                            bm ? bm->p_break : false,
                            (bm && !std::isnan(bm->bf_d)) ? bm->bf_d : NAN,
                            bm ? bm->sl_filter : std::vector<std::vector<int>>{}});
                    }

                    std::function<void(std::vector<BFSItem>, size_t, ChainState,
                                       DecayChainConfig)> dfs;
                    dfs = [&](std::vector<BFSItem> its, size_t idx,
                              ChainState st, DecayChainConfig ch) {
                        if (idx >= its.size()) {
                            // 链完成: 按本链实际中间态匹配 legend 规则
                            assign_legend(ch, ch_legend, ch_legend_from_opts,
                                          intermediate, bachelor);
                            decay_chains_.push_back(ch);
                            return;
                        }
                        const BFSItem& item = its[idx];

                        // 候选模式: 首层固定 mi; 深层 = 无冲突模式(避开 st.used;
                        // 同名兄弟从 last_mode+1 起 → 组合去重); 带 last_mode 时
                        // 无候选则该分支丢弃(物理上不可能, 如两个 R_2pi0 争用同一 π)。
                        std::vector<std::pair<int, const IntDecay*>> cand;
                        if (item.is_first) {
                            if (const IntDecay* mode = getDecayMode(item.name, mi))
                                cand.push_back({(int)mi, mode});
                        } else {
                            const auto& modes = int_decay_modes[item.name];
                            int start = 0;
                            auto lm = st.last_mode.find(item.name);
                            if (lm != st.last_mode.end()) start = lm->second + 1;
                            for (size_t m = (size_t)start; m < modes.size(); ++m) {
                                bool conflict = false;
                                for (const auto& u : st.used)
                                    if (modes[m].d1 == u || modes[m].d2 == u) {
                                        conflict = true; break;
                                    }
                                if (!conflict) {
                                    cand.push_back({(int)m, &modes[m]});
                                    // 信息性 note（默认关闭; CTPWA_VERBOSE_CHAINS=1 打开）
                                    if (m > (size_t)start && getenv("CTPWA_VERBOSE_CHAINS"))
                                        std::cerr << "Note: intermediate '"
                                                  << item.name << "' uses decay mode "
                                                  << m << " (avoids particles already in chain)"
                                                  << std::endl;
                                }
                            }
                            if (cand.empty() && start == 0) {
                                std::cerr << "Warning: intermediate '" << item.name
                                          << "': all decay modes contain a particle "
                                          << "already in the chain; using mode 0 (duplicate "
                                          << "particle may appear)" << std::endl;
                                cand.push_back({0, &modes[0]});
                            }
                        }
                        for (const auto& [m, mode] : cand) {
                            if (!mode) continue;
                            ChainState st2 = st;
                            st2.used.push_back(mode->d1);
                            st2.used.push_back(mode->d2);
                            st2.last_mode[item.name] = m;

                            DecayChainConfig ch2 = ch;
                            DecayStep substep;
                            substep.mother = item.name;
                            substep.daughters = {mode->d1, mode->d2};
                            substep.has_bf = item.has_bf;
                            substep.has_bf_explicit = item.has_bf_explicit;
                            substep.bf_d = item.bf_d;
                            substep.p_break = item.pb;
                            substep.sl_filter = item.sl;
                            ch2.decay_steps.push_back(substep);
                            if (res_chain_map.count(item.name))
                                ch2.resonance_chains.push_back(res_chain_map[item.name]);

                            std::vector<BFSItem> its2 = its;
                            auto enqueue = [&](const std::string& d) {
                                if (int_decay_modes.count(d)) {
                                    const auto* dm = getDecayMode(d, 0);
                                    its2.push_back({d, false,
                                        dm && dm->has_bf_explicit ? dm->has_bf : true,
                                        dm && dm->has_bf_explicit,
                                        dm ? dm->p_break : false,
                                        (dm && !std::isnan(dm->bf_d)) ? dm->bf_d : NAN,
                                        dm ? dm->sl_filter : std::vector<std::vector<int>>{}});
                                }
                            };
                            enqueue(mode->d1);
                            enqueue(mode->d2);
                            dfs(its2, idx + 1, st2, ch2);
                        }
                    };
                    dfs(items, 0, ChainState{{bachelor, intermediate}, {}}, chain);
                } // for each mode

            // ============================================================
            // 链名: 完整中间态路径（去重保序）+ 同名 0-based 序号
            // 旧实现只含第一级中间态 + 行模式序号 (decay1_R_chic1_0/1/2),
            // 二级中间态不同 (R_KK vs R_Keta) 时名字无法区分。新名字:
            //   decay1_R_chic1_R_KK / decay1_R_chic1_R_Keta_0 /
            //   decay1_R_chic1_R_Keta_1
            // （Constraints.trans/chains 按"中间态名_序号"匹配, 不受影响;
            //   链过滤器按完整路径串或新链名子串匹配）
            // ============================================================
            auto chainBaseName = [&](const DecayChainConfig& ch) -> std::string {
                std::string base = chain_name;
                std::set<std::string> seen_m;
                // step1 的中间态子（非已知粒子 daughter, 如 R_chic1）
                for (const auto& d : ch.decay_steps[0].daughters)
                    if (!particle_names.count(d) && seen_m.insert(d).second)
                        base += "_" + d;
                // 后续衰变步的中间态（R_KK/R_Keta 等, 与 step1 去重）
                for (size_t si = 1; si < ch.decay_steps.size(); ++si)
                    if (seen_m.insert(ch.decay_steps[si].mother).second)
                        base += "_" + ch.decay_steps[si].mother;
                return base;
            };
            std::map<std::string, int> name_count;
            for (size_t ci = start_ci; ci < decay_chains_.size(); ++ci)
                name_count[chainBaseName(decay_chains_[ci])]++;
            std::map<std::string, int> name_seen;
            for (size_t ci = start_ci; ci < decay_chains_.size(); ++ci) {
                auto& ch = decay_chains_[ci];
                std::string base = chainBaseName(ch);
                int k = name_seen[base]++;
                ch.name = (name_count[base] > 1)
                    ? base + "_" + std::to_string(k) : base;
            }
            } // if (is_compact)
        } else {
            // ============================================================
            // Original format (unchanged)
            // ============================================================
            DecayChainConfig chain;
            chain.name = chain_name;

            // 解析衰变步骤
            const YAML::Node decay_node = chain_data["decay"];
            if (decay_node) {
                if (!decay_node.IsSequence()) {
                    addError(process_ctx + ": decay must be a sequence of step mappings");
                } else {
                    for (size_t si = 0; si < decay_node.size(); ++si) {
                        const YAML::Node &step_node = decay_node[si];
                        if (!step_node.IsMap()) {
                            addError(process_ctx + ": decay[" + std::to_string(si) +
                                     "] must be a mapping of mother -> daughters");
                            continue;
                        }
                        for (const auto &decay_pair : step_node) {
                            std::string mother;
                            if (!yamlScalarToString(decay_pair.first, mother) ||
                                trimStr(mother).empty()) {
                                addError(process_ctx + ": decay step mother must be a "
                                         "non-empty name");
                                continue;
                            }
                            mother = trimStr(mother);
                            const std::string sctx =
                                process_ctx + ": decay step '" + mother + "'";
                            DecayStep step;
                            step.mother = mother;
                            bool step_ok = true;
                            std::vector<std::string> daughters;
                            const YAML::Node &dnode = decay_pair.second;

                            auto parseDaughters = [&](const YAML::Node &list) {
                                if (!list || !list.IsSequence()) {
                                    addError(sctx + ": daughters must be a sequence "
                                             "of exactly 2 particle names");
                                    step_ok = false;
                                    return;
                                }
                                for (size_t di = 0; di < list.size(); ++di) {
                                    std::string dn;
                                    if (!yamlScalarToString(list[di], dn) ||
                                        trimStr(dn).empty()) {
                                        addError(sctx + ": daughter at index " +
                                                 std::to_string(di) +
                                                 " must be a non-empty name");
                                        step_ok = false;
                                        continue;
                                    }
                                    daughters.push_back(trimStr(dn));
                                }
                            };

                            if (dnode.IsSequence()) {
                                parseDaughters(dnode);
                            } else if (dnode.IsMap()) {
                                YAML::Node dn = dnode["daughters"];
                                if (!dn) {
                                    addError(sctx + ": step mapping requires a "
                                             "'daughters' key");
                                    step_ok = false;
                                } else {
                                    parseDaughters(dn);
                                }
                                if (step_ok) {
                                    std::string err;
                                    if (dnode["has_bf"]) {
                                        bool hb = true;
                                        if (!yamlStrictBool(dnode["has_bf"], hb, err)) {
                                            addError(sctx + ": has_bf: " + err);
                                            step_ok = false;
                                        } else {
                                            step.has_bf = hb;
                                            step.has_bf_explicit = true;
                                        }
                                    }
                                    if (dnode["bf_d"]) {
                                        double bd = 0.0;
                                        if (!yamlStrictDouble(dnode["bf_d"], bd, err) ||
                                            bd < 0.0) {
                                            addError(sctx + ": bf_d must be a "
                                                     "non-negative number");
                                            step_ok = false;
                                        } else {
                                            step.bf_d = bd;
                                        }
                                    }
                                    if (dnode["p_break"]) {
                                        bool pb = false;
                                        if (!yamlStrictBool(dnode["p_break"], pb, err)) {
                                            addError(sctx + ": p_break: " + err);
                                            step_ok = false;
                                        } else {
                                            step.p_break = pb;
                                        }
                                    }
                                    // 分波白名单: sl=[S,L] 或 ls=[L,S]（S 物理自旋）→ 内部 {2S+1, L}
                                    if (dnode["ls"]) {
                                        std::vector<std::vector<int>> sl;
                                        if (!parseSLFilterChecked(dnode["ls"], true, sl, err)) {
                                            addError(sctx + ": ls: " + err);
                                            step_ok = false;
                                        } else {
                                            step.sl_filter = std::move(sl);
                                        }
                                    } else if (dnode["sl"]) {
                                        std::vector<std::vector<int>> sl;
                                        if (!parseSLFilterChecked(dnode["sl"], false, sl, err)) {
                                            addError(sctx + ": sl: " + err);
                                            step_ok = false;
                                        } else {
                                            step.sl_filter = std::move(sl);
                                        }
                                    }
                                }
                            } else {
                                addError(sctx + ": daughters must be a sequence or a "
                                         "mapping {daughters: [...], ...}");
                                step_ok = false;
                            }

                            if (!step_ok) continue;
                            if (daughters.size() != 2) {
                                addError(sctx + ": must have exactly 2 daughters (got " +
                                         std::to_string(daughters.size()) + ")");
                                continue;
                            }
                            step.daughters = std::move(daughters);
                            chain.decay_steps.push_back(std::move(step));
                        }
                    }
                }
            }

            // 解析共振态链
            for (const auto &res_node : chain_data) {
                std::string key;
                if (!yamlScalarToString(res_node.first, key) || trimStr(key).empty()) {
                    addError(process_ctx + ": intermediate key must be a non-empty scalar");
                    continue;
                }
                key = trimStr(key);
                if (key == "decay" || key == "legend" || key == "symmetrize") continue;
                if (key == "legends") {
                    addError(process_ctx + ": 'legends' (plural) is only supported in "
                             "compact format; use 'legend'");
                    continue;
                }
                const std::string ictx =
                    process_ctx + ": intermediate '" + key + "'";
                ResonanceChainConfig res_chain;
                res_chain.intermediate = key;
                const YAML::Node &entries = res_node.second;
                if (!entries || entries.IsNull() ||
                    (entries.IsSequence() && entries.size() == 0)) {
                    // 空中间态声明（R_xxx: [] / R_xxx: null）不报错：保留一个空的
                    // resonance_chains 标记"显式声明但为空"，末尾统一剪枝/跳过 chain。
                    std::cerr << "Warning: ignoring empty JP block list for intermediate '"
                              << key << "' in " << process_ctx << std::endl;
                    chain.resonance_chains.push_back(res_chain);
                    continue;
                }
                if (!entries.IsSequence()) {
                    addError(ictx + ": must be a sequence of "
                             "[J: .., P: ..]: [res...] entries");
                    chain.resonance_chains.push_back(res_chain);
                    continue;
                }
                for (const auto &spin_node : entries) {
                    if (!spin_node.IsMap()) {
                        addError(ictx + ": JP entry must be a mapping like "
                                 "[J: 1, P: -1]: [res]");
                        continue;
                    }
                    // 空 mapping（- {}）没有 J/P 键：不是"空 JP 块"（空块指值为
                    // []/null），按缺失 J/P 的非法结构硬报错。
                    if (spin_node.size() == 0) {
                        addError(ictx + ": JP block is empty (missing J and P; "
                                 "expected mapping like [J: 1, P: -1]: [res])");
                        continue;
                    }
                    for (const auto &spin_pair : spin_node) {
                        int spin_2j1 = 0, parity = 0;
                        std::string jerr;
                        if (!parseJpSequence(spin_pair.first, spin_2j1, parity, jerr)) {
                            addError(ictx + ": " + jerr);
                            continue;
                        }
                        if (!spin_pair.second || spin_pair.second.IsNull() ||
                            (spin_pair.second.IsSequence() &&
                             spin_pair.second.size() == 0)) {
                            // 空 JP 块（[J: .., P: ..]: [] 或 null）：仅忽略本块，
                            // 同链其它非空 JP 块仍生效。
                            std::cerr << "Warning: ignoring empty JP block for "
                                         "intermediate '"
                                      << key << "' in " << process_ctx << " ("
                                      << jpBlockLabel(spin_2j1, parity) << ")"
                                      << std::endl;
                            continue;
                        }
                        if (!spin_pair.second.IsSequence()) {
                            addError(ictx + ": JP block value must be a "
                                     "sequence of resonance names");
                            continue;
                        }
                        std::vector<std::string> rnames;
                        bool ok = true;
                        for (size_t ri = 0; ri < spin_pair.second.size(); ++ri) {
                            std::string rn;
                            if (!yamlScalarToString(spin_pair.second[ri], rn) ||
                                trimStr(rn).empty()) {
                                addError(ictx + ": resonance name at index " +
                                         std::to_string(ri) +
                                         " must be a non-empty string");
                                ok = false;
                                continue;
                            }
                            rnames.push_back(trimStr(rn));
                        }
                        if (!ok) continue;
                        SpinChainConfig spin_chain;
                        spin_chain.spin_parity = {spin_2j1, parity};
                        spin_chain.resonances = std::move(rnames);
                        res_chain.spin_chains.push_back(std::move(spin_chain));
                    }
                }
                chain.resonance_chains.push_back(std::move(res_chain));
            }

            if (chain_data["legend"]) {
                const YAML::Node &ln = chain_data["legend"];
                if (!ln.IsSequence()) {
                    addError(process_ctx + ": legend must be a sequence of strings");
                } else {
                    for (const auto &part : ln) {
                        std::string s;
                        if (!yamlScalarToString(part, s)) {
                            addError(process_ctx + ": legend entries must be strings");
                            break;
                        }
                        chain.legend_template.push_back(s);
                    }
                }
            }

            decay_chains_.push_back(chain);
        }
        } catch (const std::exception &e) {
            decay_chains_.resize(chain_start);
            addError(process_ctx + ": " + e.what());
        } catch (...) {
            decay_chains_.resize(chain_start);
            addError(process_ctx + ": unknown exception");
        }
    }

    // ---- 空 JP 块收尾 ----
    // 在 compact 链名统一生成之后、Constraints 链过滤器之前执行：过滤器的计数/
    // 匹配与 DecayInfo/analysis 看到的链列表一致（不会出现"过滤器保留了 3 条，
    // 但后面有链因空 JP 无法展开"的错位）。被跳过的 chain 只打印 stderr warning，
    // 不写 errors_；只有全部 chain 都被跳过时，validateModel() 才用
    // empty_jp_skipped_chains_ 给出模型级错误。
    empty_jp_skipped_chains_.clear();
    {
        std::vector<DecayChainConfig> kept;
        kept.reserve(decay_chains_.size());
        for (auto &dc : decay_chains_) {
            std::vector<std::string> empty_used;
            if (pruneEmptyJpForChain(dc, particle_names, empty_used)) {
                kept.push_back(std::move(dc));
                continue;
            }
            for (const auto &nm : empty_used) {
                std::cerr << "Warning: skipping decay chain '" << dc.name
                          << "': empty JP block for intermediate '" << nm << "'"
                          << std::endl;
            }
            // 保留原样（含空中间态条目）供 validateModel 检查该链里与空 JP 无关的
            // 硬错误；该链不会进入 DecayInfo/analysis 的物理模型展开。
            empty_jp_skipped_chains_.push_back(std::move(dc));
        }
        decay_chains_ = std::move(kept);
    }
}

void ConfigParser::parseResonances(const YAML::Node &node)
{
    if (!node || !node.IsMap()) {
        addError("Resonances must be a mapping of resonance_name -> definition");
        return;
    }
    if (node.size() == 0) {
        addError("Resonances section contains no resonances");
        return;
    }
    for (const auto &res_node : node) {
        std::string name;
        if (!yamlScalarToString(res_node.first, name) || trimStr(name).empty()) {
            addError("Resonances: resonance name must be a non-empty scalar");
            continue;
        }
        name = trimStr(name);
        const std::string ctx = "Resonances." + name;
        if (resonances_.count(name)) {
            addError(ctx + ": duplicate resonance definition");
            continue;
        }
        try {
            const YAML::Node &props = res_node.second;
            if (!props || !props.IsMap()) {
                addError(ctx + ": definition must be a mapping");
                continue;
            }

            ResonanceConfig res;
            res.name = name;
            bool ok = true;
            std::string err;

            // J/P 可选：不写时 J=-1（哨兵）、P=0（哨兵）——由 intermediates 的
            // [J, P] 决定量子数（CP 共轭对等场景：同一共振 N 在两条链中宇称相反）。
            if (props["J"]) {
                double j_val = 0.0;
                if (!yamlHalfInteger(props["J"], j_val, false, err)) {
                    addError(ctx + ": invalid J: " + err);
                    ok = false;
                } else {
                    res.J = static_cast<int>(std::lround(2.0 * j_val + 1.0));
                }
            } else {
                res.J = -1;
            }
            if (props["P"]) {
                int p_val = 0;
                if (!yamlStrictInt(props["P"], p_val, err) ||
                    (p_val != 1 && p_val != -1)) {
                    addError(ctx + ": P must be +1 or -1");
                    ok = false;
                } else {
                    res.P = p_val;
                }
            } else {
                res.P = 0;
            }

            // model（必需；具体模型名由模型层校验）
            if (!props["model"]) {
                addError(ctx + ": missing model");
                ok = false;
            } else {
                std::string model;
                if (!yamlScalarToString(props["model"], model) || trimStr(model).empty()) {
                    addError(ctx + ": model must be a non-empty string");
                    ok = false;
                } else {
                    res.type = trimStr(model);
                }
            }

            // 参数值: paramValues（新规范名）或 parameters（旧名，兼容）
            auto parseParamList = [&](const YAML::Node &pn) -> bool {
                if (!pn.IsSequence()) {
                    addError(ctx + ": parameters must be a sequence of numbers");
                    return false;
                }
                std::vector<double> vals;
                for (size_t i = 0; i < pn.size(); ++i) {
                    double v = 0.0;
                    if (!yamlStrictDouble(pn[i], v, err)) {
                        addError(ctx + ": parameters[" + std::to_string(i) + "]: " + err);
                        return false;
                    }
                    vals.push_back(v);
                }
                res.parameters = std::move(vals);
                return true;
            };
            if (props["paramValues"]) {
                if (!parseParamList(props["paramValues"])) ok = false;
            } else if (props["parameters"]) {
                if (!parseParamList(props["parameters"])) ok = false;
            }

            // 模型选项（Hist: file/bins/range/extrapolate；Interp: file/method）
            // 支持两种写法（直接键优先于嵌套映射）：
            //   1) 直接键:   file: xxx  method: linear
            //   2) 嵌套映射: options: {file: xxx, method: linear}
            auto yamlScalarStr = [&](const YAML::Node &v, std::string &out) -> bool {
                if (v.IsSequence()) {
                    std::string s;
                    for (size_t i = 0; i < v.size(); ++i) {
                        std::string part;
                        if (!yamlScalarToString(v[i], part)) return false;
                        if (i) s += ",";
                        s += part;
                    }
                    out = s;
                    return true;
                }
                return yamlScalarToString(v, out);
            };
            if (props["options"]) {
                if (!props["options"].IsMap()) {
                    addError(ctx + ": options must be a mapping");
                    ok = false;
                } else {
                    for (const auto &kv : props["options"]) {
                        std::string key, val;
                        if (!yamlScalarToString(kv.first, key) || key.empty()) {
                            addError(ctx + ": options keys must be non-empty strings");
                            ok = false;
                            continue;
                        }
                        if (!yamlScalarStr(kv.second, val)) {
                            addError(ctx + ": options." + key +
                                     " must be a scalar or a sequence of scalars");
                            ok = false;
                            continue;
                        }
                        res.options[key] = val;
                    }
                }
            }
            auto copyScalarOption = [&](const char *field, const char *opt) {
                if (!props[field]) return;
                std::string s;
                if (!yamlScalarToString(props[field], s)) {
                    addError(ctx + ": " + field + " must be a scalar");
                    ok = false;
                    return;
                }
                res.options[opt] = s;
            };
            copyScalarOption("file", "file");
            copyScalarOption("method", "method");
            copyScalarOption("bins", "bins");
            copyScalarOption("extrapolate", "extrapolate");
            if (props["range"]) {
                if (!props["range"].IsSequence()) {
                    addError(ctx + ": range must be a sequence of numbers");
                    ok = false;
                } else {
                    std::string s;
                    for (size_t i = 0; i < props["range"].size(); ++i) {
                        double v = 0.0;
                        if (!yamlStrictDouble(props["range"][i], v, err)) {
                            addError(ctx + ": range[" + std::to_string(i) + "]: " + err);
                            ok = false;
                            break;
                        }
                        if (i) s += ",";
                        s += std::to_string(v);
                    }
                    if (ok) res.options["range"] = s;
                }
            }
            // Custom 模型: paramNames(参数名列表) 和 expr(表达式)（旧名 params 兼容）
            YAML::Node pnames = props["paramNames"] ? props["paramNames"]
                                                    : props["params"];
            if (pnames) {
                if (!pnames.IsSequence()) {
                    addError(ctx + ": paramNames/params must be a sequence of strings");
                    ok = false;
                } else {
                    std::string s;
                    bool pok = true;
                    for (size_t i = 0; i < pnames.size(); ++i) {
                        std::string pn;
                        if (!yamlScalarToString(pnames[i], pn)) {
                            addError(ctx + ": paramNames[" + std::to_string(i) +
                                     "] must be a string");
                            pok = false;
                            break;
                        }
                        if (i) s += ",";
                        s += pn;
                    }
                    if (pok) res.options["params"] = s;
                    else ok = false;
                }
            }
            copyScalarOption("expr", "expr");

            // 解析 channels 字段（仅 Flatte / GS 使用）
            if (props["channels"]) {
                if (!props["channels"].IsSequence()) {
                    addError(ctx + ": channels must be a sequence of [m_a, m_b] lists");
                    ok = false;
                } else {
                    for (size_t ci = 0; ci < props["channels"].size(); ++ci) {
                        const YAML::Node &ch = props["channels"][ci];
                        if (!ch.IsSequence()) {
                            addError(ctx + ": channels[" + std::to_string(ci) +
                                     "] must be a sequence of numbers");
                            ok = false;
                            continue;
                        }
                        std::vector<double> row;
                        bool rok = true;
                        for (size_t k = 0; k < ch.size(); ++k) {
                            double v = 0.0;
                            if (!yamlStrictDouble(ch[k], v, err)) {
                                addError(ctx + ": channels[" + std::to_string(ci) +
                                         "][" + std::to_string(k) + "]: " + err);
                                rok = false;
                                break;
                            }
                            row.push_back(v);
                        }
                        if (rok) res.channels.push_back(std::move(row));
                        else ok = false;
                    }
                }
            }

            // 处理tex字段，可能是字符串或字符串数组；缺失时默认用共振态名字
            if (props["tex"]) {
                if (props["tex"].IsSequence()) {
                    for (const auto &tex_part : props["tex"]) {
                        std::string t;
                        if (!yamlScalarToString(tex_part, t)) {
                            addError(ctx + ": tex entries must be strings");
                            ok = false;
                            continue;
                        }
                        res.tex.push_back(t);
                    }
                } else {
                    std::string t;
                    if (!yamlScalarToString(props["tex"], t)) {
                        addError(ctx + ": tex must be a string or a list of strings");
                        ok = false;
                    } else {
                        res.tex.push_back(t);
                    }
                }
            } else {
                res.tex.push_back(name);   // 默认: 用共振态名字显示
            }

            // 解析free字段: [0,1] 扫params[0]和params[1]; [-1] 全扫
            if (props["free"]) {
                if (!props["free"].IsSequence()) {
                    addError(ctx + ": free must be a sequence of parameter indices");
                    ok = false;
                } else {
                    for (size_t fi = 0; fi < props["free"].size(); ++fi) {
                        int idx = 0;
                        if (!yamlStrictInt(props["free"][fi], idx, err)) {
                            addError(ctx + ": free[" + std::to_string(fi) + "]: " + err);
                            ok = false;
                            continue;
                        }
                        if (idx < -1) {
                            addError(ctx + ": free[" + std::to_string(fi) +
                                     "] must be -1 or a non-negative parameter index");
                            ok = false;
                            continue;
                        }
                        if (idx >= 0 &&
                            static_cast<size_t>(idx) >= res.parameters.size()) {
                            addError(ctx + ": free index " + std::to_string(idx) +
                                     " out of range for " +
                                     std::to_string(res.parameters.size()) +
                                     " parameters");
                            ok = false;
                            continue;
                        }
                        res.free.push_back(idx);
                    }
                }
            }

            // 势垒因子（此共振态作为中间态时）: has_bf / bf_d
            if (props["has_bf"]) {
                bool hb = true;
                if (!yamlStrictBool(props["has_bf"], hb, err)) {
                    addError(ctx + ": has_bf: " + err);
                    ok = false;
                } else {
                    res.has_bf = hb;
                    res.has_bf_explicit = true;
                }
            }
            if (props["bf_d"]) {
                double bd = 0.0;
                if (!yamlStrictDouble(props["bf_d"], bd, err) || bd < 0.0) {
                    addError(ctx + ": bf_d must be a non-negative number");
                    ok = false;
                } else {
                    res.bf_d = bd;
                }
            }

            // 解析free_range: 每个free参数对应的 [lower, upper]
            if (props["free_range"]) {
                if (!props["free_range"].IsSequence()) {
                    addError(ctx + ": free_range must be a sequence of [lower, upper] lists");
                    ok = false;
                } else {
                    for (size_t ri = 0; ri < props["free_range"].size(); ++ri) {
                        const YAML::Node &range_node = props["free_range"][ri];
                        if (!range_node.IsSequence() || range_node.size() < 2) {
                            addError(ctx + ": free_range[" + std::to_string(ri) +
                                     "] must be [lower, upper]");
                            ok = false;
                            continue;
                        }
                        std::vector<double> row;
                        bool rok = true;
                        for (size_t k = 0; k < range_node.size(); ++k) {
                            double v = 0.0;
                            if (!yamlStrictDouble(range_node[k], v, err)) {
                                addError(ctx + ": free_range[" + std::to_string(ri) +
                                         "]: " + err);
                                rok = false;
                                break;
                            }
                            row.push_back(v);
                        }
                        if (rok) res.free_range.push_back(std::move(row));
                        else ok = false;
                    }
                }
            }

            if (ok) resonances_[name] = res;
        } catch (const std::exception &e) {
            addError(ctx + ": " + e.what());
        }
    }
}

void ConfigParser::resolveStepBF()
{
    // 三级作用域: per-step(已在解析时写入) > ResonanceConfig(母粒子) > Constraints 全局 > 默认
    // 母粒子名 M 查找 ResonanceConfig 的规则:
    //   1. 直接按名字找（Resonances 段以中间态名作键，如 "R_KK"）
    //   2. 否则在该链的 resonance_chains 中找 intermediate == M 的条目，
    //      取其第一个共振态名的配置（多共振态共享同一中间态时取第一个；
    //      目标节点自身的 Bf 由各共振态自己的 DSL 决定，不受此限制）
    for (auto& chain : decay_chains_) {
        for (auto& step : chain.decay_steps) {
            const ResonanceConfig* cfg = nullptr;
            auto it = resonances_.find(step.mother);
            if (it != resonances_.end()) {
                cfg = &it->second;
            } else {
                for (const auto& rc : chain.resonance_chains) {
                    if (rc.intermediate != step.mother || rc.spin_chains.empty())
                        continue;
                    const auto& rnames = rc.spin_chains[0].resonances;
                    if (!rnames.empty()) {
                        auto rit = resonances_.find(rnames[0]);
                        if (rit != resonances_.end()) cfg = &rit->second;
                    }
                    break;
                }
            }
            if (!step.has_bf_explicit) {
                if (cfg && cfg->has_bf_explicit) step.has_bf = cfg->has_bf;
                else step.has_bf = global_has_bf_;
            }
            if (std::isnan(step.bf_d)) {
                if (cfg && !std::isnan(cfg->bf_d)) step.bf_d = cfg->bf_d;
                else step.bf_d = global_bf_d_;
            }
        }
    }
}

void ConfigParser::parseConstraints(const YAML::Node &node)
{
    constraints_.clear();

    // 解析全局 maxL
    if (node["maxL"]) {
        int v = 0;
        std::string err;
        if (!yamlStrictInt(node["maxL"], v, err) || v < -1) {
            addError("Constraints.maxL must be an integer >= -1 (-1 = no limit)");
        } else {
            global_maxL_ = v;
        }
    }

    // 解析全局 barrier factor d
    if (node["bf_d"]) {
        double v = 0.0;
        std::string err;
        if (!yamlStrictDouble(node["bf_d"], v, err) || v < 0.0) {
            addError("Constraints.bf_d must be a non-negative number");
        } else {
            global_bf_d_ = v;
        }
    }

    // 解析全局势垒开关 has_bf（默认开启）
    if (node["has_bf"]) {
        bool v = true;
        std::string err;
        if (!yamlStrictBool(node["has_bf"], v, err)) {
            addError("Constraints.has_bf: " + err);
        } else {
            global_has_bf_ = v;
        }
    }

    // ---- 命名变量约束（theta 参数，按 "resName_paramName" 匹配）----
    // fix_var: {rho_770_mass: 0.775, ...} — 固定参数值
    if (node["fix_var"]) {
        if (!node["fix_var"].IsMap()) {
            addError("Constraints.fix_var must be a mapping of name -> fixed value");
        } else {
            for (const auto& kv : node["fix_var"]) {
                std::string name;
                double val = 0.0;
                std::string err;
                if (!yamlScalarToString(kv.first, name) || trimStr(name).empty()) {
                    addError("Constraints.fix_var: parameter name must be a non-empty string");
                    continue;
                }
                if (!yamlStrictDouble(kv.second, val, err)) {
                    addError("Constraints.fix_var." + name + ": " + err);
                    continue;
                }
                fix_var_[trimStr(name)] = val;
            }
        }
    }
    // free_var: [name, ...] — 取消 fix_var 的固定
    if (node["free_var"]) {
        if (!node["free_var"].IsSequence()) {
            addError("Constraints.free_var must be a sequence of parameter names");
        } else {
            for (size_t i = 0; i < node["free_var"].size(); ++i) {
                std::string nm;
                if (!yamlScalarToString(node["free_var"][i], nm) || trimStr(nm).empty()) {
                    addError("Constraints.free_var[" + std::to_string(i) +
                             "] must be a non-empty string");
                    continue;
                }
                free_var_.insert(trimStr(nm));
            }
        }
    }
    // var_range: {name: [lower, upper], ...} — 覆盖拟合范围
    if (node["var_range"]) {
        if (!node["var_range"].IsMap()) {
            addError("Constraints.var_range must be a mapping of name -> [lower, upper]");
        } else {
            for (const auto& kv : node["var_range"]) {
                std::string name;
                std::string err;
                if (!yamlScalarToString(kv.first, name) || trimStr(name).empty()) {
                    addError("Constraints.var_range: parameter name must be a non-empty string");
                    continue;
                }
                name = trimStr(name);
                const YAML::Node &range = kv.second;
                double lo = 0.0, hi = 0.0;
                if (!range.IsSequence() || range.size() < 2 ||
                    !yamlStrictDouble(range[0], lo, err) ||
                    !yamlStrictDouble(range[1], hi, err)) {
                    addError("Constraints.var_range." + name +
                             " must be [lower, upper] with numeric bounds");
                    continue;
                }
                if (lo > hi) {
                    addError("Constraints.var_range." + name +
                             ": lower bound must be <= upper bound");
                    continue;
                }
                var_range_[name] = {lo, hi};
            }
        }
    }
    // var_equal: [[n1, n2, ...], ...] — 一组参数共享（owner = 组内第一个有槽的名字）
    if (node["var_equal"]) {
        if (!node["var_equal"].IsSequence()) {
            addError("Constraints.var_equal must be a sequence of parameter-name groups");
        } else {
            for (size_t gi = 0; gi < node["var_equal"].size(); ++gi) {
                const YAML::Node &group = node["var_equal"][gi];
                if (!group.IsSequence() || group.size() < 2) {
                    addError("Constraints.var_equal[" + std::to_string(gi) +
                             "] must be a sequence of at least 2 parameter names");
                    continue;
                }
                std::vector<std::string> names;
                bool ok = true;
                for (const auto& nm : group) {
                    std::string s;
                    if (!yamlScalarToString(nm, s) || trimStr(s).empty()) {
                        addError("Constraints.var_equal[" + std::to_string(gi) +
                                 "] entries must be non-empty strings");
                        ok = false;
                        break;
                    }
                    names.push_back(trimStr(s));
                }
                if (ok) var_equal_.push_back(std::move(names));
            }
        }
    }
    // gauss_constr: {name: sigma, ...} — 高斯罚项 Σ(x-μ)²/(2σ²)，μ = 初始值
    if (node["gauss_constr"]) {
        if (!node["gauss_constr"].IsMap()) {
            addError("Constraints.gauss_constr must be a mapping of name -> sigma");
        } else {
            for (const auto& kv : node["gauss_constr"]) {
                std::string name;
                double sigma = 0.0;
                std::string err;
                if (!yamlScalarToString(kv.first, name) || trimStr(name).empty()) {
                    addError("Constraints.gauss_constr: parameter name must be a non-empty string");
                    continue;
                }
                name = trimStr(name);
                if (!yamlStrictDouble(kv.second, sigma, err)) {
                    addError("Constraints.gauss_constr." + name + ": " + err);
                    continue;
                }
                if (sigma <= 0.0) {
                    addError("Constraints.gauss_constr." + name +
                             ": sigma must be > 0");
                    continue;
                }
                gauss_constr_[name] = sigma;
            }
        }
    }

    // free_phsp_amplitudes: true/false — phsp 振幅不驻留（流式），仅固定质量/宽度时生效
    if (node["free_phsp_amplitudes"]) {
        bool v = false;
        std::string err;
        if (!yamlStrictBool(node["free_phsp_amplitudes"], v, err)) {
            addError("Constraints.free_phsp_amplitudes: " + err);
        } else {
            free_phsp_amplitudes_ = v;
            std::cout << "Constraints.free_phsp_amplitudes = "
                      << (free_phsp_amplitudes_ ? "true" : "false") << std::endl;
        }
    }
    // identical 已在构造阶段（DecayChains 之前）由 parseIdenticalGroups 解析；
    // 这里不重复解析，避免重复报错/重复赋值。

    // 解析 trans 约束 — 三种格式:
    //   矩阵:  - [A, B]: [[-1, -1]]           → 复数矩阵
    //   列表:  - [A, B]: [1]  或  [-1]       → 实数标量列表
    //   标量:  - [A, B]: 1    或  -1          → 单个实数
    if (node["trans"]) {
        if (!node["trans"].IsSequence()) {
            addError("Constraints.trans must be a sequence of constraint mappings");
        } else {
            for (size_t ti = 0; ti < node["trans"].size(); ++ti) {
                const YAML::Node &constraint_list = node["trans"][ti];
                const std::string tctx = "Constraints.trans[" + std::to_string(ti) + "]";
                if (!constraint_list.IsMap()) {
                    addError(tctx + " must be a mapping of [names] -> values");
                    continue;
                }
                for (const auto &pair : constraint_list) {
                    const YAML::Node &names_node = pair.first;
                    const YAML::Node &values = pair.second;
                    if (!names_node.IsSequence() || names_node.size() == 0) {
                        addError(tctx + ": constraint key must be a non-empty "
                                 "sequence of names");
                        continue;
                    }
                    ConstraintConfig constraint;
                    constraint.type = "trans";
                    bool ok = true;
                    for (size_t ni = 0; ni < names_node.size(); ++ni) {
                        std::string nm;
                        if (!yamlScalarToString(names_node[ni], nm) ||
                            trimStr(nm).empty()) {
                            addError(tctx + ": name at index " + std::to_string(ni) +
                                     " must be a non-empty string");
                            ok = false;
                            break;
                        }
                        constraint.names.push_back(trimStr(nm));
                    }
                    if (!ok) continue;

                    std::string err;
                    if (values.IsSequence()) {
                        if (values.size() == 0) {
                            addError(tctx + ": trans value sequence is empty");
                            continue;
                        }
                        if (values[0].IsSequence()) {
                            // Matrix format: [[-1, -1], [0, 1], ...]
                            for (size_t ri = 0; ri < values.size(); ++ri) {
                                const YAML::Node &row = values[ri];
                                if (!row.IsSequence() || row.size() < 2) {
                                    addError(tctx + ": matrix row " +
                                             std::to_string(ri) + " must be [re, im]");
                                    ok = false;
                                    continue;
                                }
                                double re = 0.0, im = 0.0;
                                if (!yamlStrictDouble(row[0], re, err) ||
                                    !yamlStrictDouble(row[1], im, err)) {
                                    addError(tctx + ": matrix row " +
                                             std::to_string(ri) +
                                             " must contain numbers");
                                    ok = false;
                                    continue;
                                }
                                constraint.values.push_back(
                                    std::complex<double>(re, im));
                            }
                        } else {
                            // Simple list format: [1] or [-1, 1, ...]
                            for (size_t vi = 0; vi < values.size(); ++vi) {
                                double v = 0.0;
                                if (!yamlStrictDouble(values[vi], v, err)) {
                                    addError(tctx + ": value[" +
                                             std::to_string(vi) + "]: " + err);
                                    ok = false;
                                    continue;
                                }
                                constraint.values.push_back(
                                    std::complex<double>(v, 0.0));
                            }
                        }
                    } else if (values.IsScalar()) {
                        // Scalar format: 1 or -1
                        double v = 0.0;
                        if (!yamlStrictDouble(values, v, err)) {
                            addError(tctx + ": trans value: " + err);
                            ok = false;
                        } else {
                            constraint.values.push_back(
                                std::complex<double>(v, 0.0));
                        }
                    } else {
                        addError(tctx + ": trans value must be a scalar, list, or matrix");
                        ok = false;
                    }
                    if (ok) constraints_.push_back(std::move(constraint));
                }
            }
        }
    }
}

void ConfigParser::parsePlotConfig(const YAML::Node &node)
{
    plot_configs_.clear();

    std::set<std::string> particle_names;
    for (const auto &p : particles_) particle_names.insert(p.name);

    auto checkObsParticles = [&](const ObsSpec &spec, const std::string &ctx) -> bool {
        bool ok = true;
        auto checkList = [&](const std::vector<std::string> &names, const char *role) {
            for (const auto &nm : names) {
                if (!particle_names.count(nm)) {
                    addError(ctx + ": " + role + " references unknown particle '" +
                             nm + "' (not defined in Particles)");
                    ok = false;
                }
            }
        };
        checkList(spec.args, "argument");
        checkList(spec.boost, "boost frame");
        checkList(spec.axis, "axis");
        return ok;
    };

    auto parseDisplayField = [&](const YAML::Node &dn, const std::string &ctx,
                                 std::vector<std::string> &out) -> bool {
        out.clear();
        if (!dn) return true;
        if (!dn.IsSequence()) {
            addError(ctx + ": display must be a sequence of strings");
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < dn.size(); ++i) {
            std::string s;
            if (!yamlScalarToString(dn[i], s)) {
                addError(ctx + ": display[" + std::to_string(i) + "] must be a string");
                ok = false;
                continue;
            }
            out.push_back(s);
        }
        return ok;
    };

    auto parseObsRange = [&](const YAML::Node &r, std::vector<double> &dst,
                             const std::string &ctx) -> bool {
        if (!r.IsSequence() || r.size() != 2) {
            addError(ctx + ": range must be [lower, upper] (exactly 2 numbers)");
            return false;
        }
        double lo = 0.0, hi = 0.0;
        std::string err;
        if (!yamlStrictDouble(r[0], lo, err) || !yamlStrictDouble(r[1], hi, err)) {
            addError(ctx + ": range bounds must be numbers");
            return false;
        }
        if (lo >= hi) {
            addError(ctx + ": range lower bound must be < upper bound");
            return false;
        }
        dst = {lo, hi};
        return true;
    };

    // ---- 统一形式: Plot 直接是观测列表（1d=一个 expr 字符串, 2d=两个字符串）----
    // 例:
    //   Plot:
    //     - expr: "M(p,pbar)"
    //       bins: [60]; ranges: [[1.8, 3.0]]
    //     - expr: ["M(p,pbar)", "CosAngle(p; [p,pbar])"]
    //       bins: [60, 50]; ranges: [[1.8, 3.0], [-1, 1]]
    if (node.IsSequence()) {
        int obs_idx = 0;
        for (size_t item_no = 0; item_no < node.size(); ++item_no) {
            const std::string ctx = "Plot[" + std::to_string(item_no) + "]";
            const YAML::Node &plot_item = node[item_no];
            if (!plot_item || !plot_item.IsMap()) {
                addError(ctx + " must be a mapping");
                continue;
            }
            PlotConfig config;
            config.type = "obs";
            bool ok = true;
            if (plot_item["name"]) {
                if (!yamlScalarToString(plot_item["name"], config.name)) {
                    addError(ctx + ": name must be a string");
                    ok = false;
                }
            }

            const YAML::Node expr_node = plot_item["expr"]
                ? plot_item["expr"] : plot_item["expression"];  // expression 为别名(与 Custom 一致)
            if (!expr_node) {
                addError(ctx + ": missing expr/expression");
                ok = false;
            } else {
                std::vector<std::string> exprs;
                if (expr_node.IsScalar()) {
                    std::string e;
                    if (!yamlScalarToString(expr_node, e)) {
                        addError(ctx + ": expr must be a string");
                        ok = false;
                    } else {
                        exprs.push_back(e);
                    }
                } else if (expr_node.IsSequence()) {
                    for (size_t ei = 0; ei < expr_node.size(); ++ei) {
                        std::string e;
                        if (!yamlScalarToString(expr_node[ei], e)) {
                            addError(ctx + ": expr[" + std::to_string(ei) +
                                     "] must be a string");
                            ok = false;
                            continue;
                        }
                        exprs.push_back(e);
                    }
                } else {
                    addError(ctx + ": expr must be a string or a sequence of 1-2 strings");
                    ok = false;
                }
                if (ok) {
                    if (exprs.empty() || exprs.size() > 2) {
                        addError(ctx + ": expr needs 1 (1d) or 2 (2d) expressions, got " +
                                 std::to_string(exprs.size()));
                        ok = false;
                    } else {
                        for (size_t ei = 0; ei < exprs.size(); ++ei) {
                            ObsSpec spec;
                            std::string perr;
                            if (!parseObsExpr(exprs[ei], spec, perr)) {
                                addError(ctx + ": expr[" + std::to_string(ei) + "]: " + perr);
                                ok = false;
                                continue;
                            }
                            if (!checkObsParticles(spec, ctx)) ok = false;
                            config.obs.push_back(std::move(spec));
                        }
                    }
                }
            }

            // bins：必须与观测维度一致
            if (ok) {
                const YAML::Node bn = plot_item["bins"];
                const size_t dim = config.obs.size();
                if (!bn) {
                    addError(ctx + ": missing bins");
                    ok = false;
                } else if (bn.IsScalar()) {
                    int b = 0;
                    std::string err;
                    if (!yamlStrictInt(bn, b, err) || b <= 0) {
                        addError(ctx + ": bins must be a positive integer");
                        ok = false;
                    } else if (dim != 1) {
                        addError(ctx + ": bins must be a sequence matching the " +
                                 std::to_string(dim) + "D observation");
                        ok = false;
                    } else {
                        config.bins = {b};
                    }
                } else if (bn.IsSequence()) {
                    for (size_t bi = 0; bi < bn.size(); ++bi) {
                        int b = 0;
                        std::string err;
                        if (!yamlStrictInt(bn[bi], b, err) || b <= 0) {
                            addError(ctx + ": bins[" + std::to_string(bi) +
                                     "] must be a positive integer");
                            ok = false;
                            break;
                        }
                        config.bins.push_back(b);
                    }
                    if (ok && config.bins.size() != dim) {
                        addError(ctx + ": bins count(" +
                                 std::to_string(config.bins.size()) +
                                 ") != observation dimension(" + std::to_string(dim) + ")");
                        ok = false;
                    }
                } else {
                    addError(ctx + ": bins must be a positive integer or sequence");
                    ok = false;
                }
            }

            // ranges（或单数 range 别名）
            if (ok) {
                const YAML::Node rn = plot_item["ranges"] ? plot_item["ranges"]
                                                          : plot_item["range"];
                const size_t dim = config.obs.size();
                if (!rn) {
                    addError(ctx + ": missing range/ranges");
                    ok = false;
                } else if (!rn.IsSequence() || rn.size() == 0) {
                    addError(ctx + ": ranges must be a non-empty sequence of [lo, hi]");
                    ok = false;
                } else if (rn[0].IsSequence()) {
                    for (size_t ri = 0; ri < rn.size(); ++ri) {
                        std::vector<double> row;
                        if (!parseObsRange(rn[ri], row,
                                           ctx + ".ranges[" + std::to_string(ri) + "]")) {
                            ok = false;
                            break;
                        }
                        config.ranges.push_back(std::move(row));
                    }
                    if (ok && config.ranges.size() != dim) {
                        addError(ctx + ": ranges count(" +
                                 std::to_string(config.ranges.size()) +
                                 ") != observation dimension(" + std::to_string(dim) + ")");
                        ok = false;
                    }
                } else {
                    std::vector<double> row;
                    if (!parseObsRange(rn, row, ctx + ".range")) {
                        ok = false;
                    } else if (dim != 1) {
                        addError(ctx + ": range must be a sequence of " +
                                 std::to_string(dim) + " ranges for a " +
                                 std::to_string(dim) + "D observation");
                        ok = false;
                    } else {
                        config.ranges.push_back(std::move(row));
                    }
                }
            }

            if (ok && !parseDisplayField(plot_item["display"], ctx, config.display))
                ok = false;
            if (!ok) continue;
            if (config.name.empty())
                config.name = "obs" + std::to_string(obs_idx);
            ++obs_idx;
            plot_configs_.push_back(std::move(config));
        }
        return;
    }

    // ---- legacy 格式: mass / cosbeta / dalitz（继续接受；只校验显式项合法性）----
    if (!node.IsMap()) {
        addError("Plot must be a list of observation items or a legacy mapping "
                 "(mass/cosbeta/dalitz)");
        return;
    }

    auto parseLegacyGroups = [&](const YAML::Node &in, bool require_groups,
                                 const std::string &ctx,
                                 std::vector<std::vector<std::string>> &out) -> bool {
        out.clear();
        if (!in) return true;
        if (!in.IsSequence()) {
            addError(ctx + ": input must be a sequence of particle names/groups");
            return false;
        }
        if (require_groups) {
            for (size_t gi = 0; gi < in.size(); ++gi) {
                if (!in[gi].IsSequence()) {
                    addError(ctx + ": input[" + std::to_string(gi) +
                             "] must be a sequence of particle names");
                    return false;
                }
                std::vector<std::string> group;
                for (const auto &nm_node : in[gi]) {
                    std::string nm;
                    if (!yamlScalarToString(nm_node, nm) || trimStr(nm).empty()) {
                        addError(ctx + ": input particle names must be non-empty strings");
                        return false;
                    }
                    group.push_back(trimStr(nm));
                }
                out.push_back(std::move(group));
            }
            return true;
        }
        // mass: 一维则包成单组；二维按多组
        bool is_2d = false;
        for (const auto &elem : in) {
            if (elem.IsSequence()) { is_2d = true; break; }
        }
        if (is_2d) {
            for (size_t gi = 0; gi < in.size(); ++gi) {
                if (!in[gi].IsSequence()) {
                    addError(ctx + ": input groups must be sequences of particle names");
                    return false;
                }
                std::vector<std::string> group;
                for (const auto &nm_node : in[gi]) {
                    std::string nm;
                    if (!yamlScalarToString(nm_node, nm) || trimStr(nm).empty()) {
                        addError(ctx + ": input particle names must be non-empty strings");
                        return false;
                    }
                    group.push_back(trimStr(nm));
                }
                out.push_back(std::move(group));
            }
        } else {
            std::vector<std::string> group;
            for (const auto &nm_node : in) {
                std::string nm;
                if (!yamlScalarToString(nm_node, nm) || trimStr(nm).empty()) {
                    addError(ctx + ": input particle names must be non-empty strings");
                    return false;
                }
                group.push_back(trimStr(nm));
            }
            out.push_back(std::move(group));
        }
        return true;
    };

    auto parseLegacyRangeList = [&](const YAML::Node &rn, const std::string &ctx,
                                    std::vector<std::vector<double>> &out) -> bool {
        if (!rn) {
            addError(ctx + ": missing range");
            return false;
        }
        if (!rn.IsSequence()) {
            addError(ctx + ": range must be a sequence");
            return false;
        }
        if (rn.size() > 0 && rn[0].IsSequence()) {
            for (size_t ri = 0; ri < rn.size(); ++ri) {
                std::vector<double> row;
                if (!parseObsRange(rn[ri], row,
                                   ctx + ".range[" + std::to_string(ri) + "]"))
                    return false;
                out.push_back(std::move(row));
            }
            return true;
        }
        std::vector<double> row;
        if (!parseObsRange(rn, row, ctx + ".range")) return false;
        out.push_back(std::move(row));
        return true;
    };

    auto parseLegacyDisplay = [&](const YAML::Node &dn, const std::string &ctx,
                                  std::vector<std::string> &out) -> bool {
        if (!dn) {
            addError(ctx + ": missing display");
            return false;
        }
        return parseDisplayField(dn, ctx, out);
    };

    std::set<std::string> legacy_keys = {"mass", "cosbeta", "dalitz"};
    bool saw_any = false;
    for (const auto &kv : node) {
        std::string key;
        if (!yamlScalarToString(kv.first, key)) {
            addError("Plot: mapping key must be a string");
            continue;
        }
        key = trimStr(key);
        if (!legacy_keys.count(key)) {
            addError("Plot: unknown key '" + key +
                     "' (use the list form or legacy mass/cosbeta/dalitz)");
            continue;
        }
        saw_any = true;
        const YAML::Node &section = kv.second;
        if (!section.IsSequence()) {
            addError("Plot." + key + " must be a sequence of plot items");
            continue;
        }
        for (size_t i = 0; i < section.size(); ++i) {
            const std::string ctx = "Plot." + key + "[" + std::to_string(i) + "]";
            const YAML::Node &plot_item = section[i];
            if (!plot_item.IsMap()) {
                addError(ctx + " must be a mapping");
                continue;
            }
            PlotConfig config;
            config.type = key;
            bool ok = true;

            if (plot_item["input"]) {
                if (!parseLegacyGroups(plot_item["input"], key != "mass", ctx,
                                       config.particles))
                    ok = false;
            }
            if (key == "mass" || key == "cosbeta") {
                int b = 0;
                std::string err;
                if (!plot_item["bins"] || !yamlStrictInt(plot_item["bins"], b, err) ||
                    b <= 0) {
                    addError(ctx + ": bins must be a positive integer");
                    ok = false;
                } else {
                    config.bins = {b};
                }
                if (ok) {
                    std::vector<std::vector<double>> ranges;
                    if (!parseLegacyRangeList(plot_item["range"], ctx, ranges) ||
                        ranges.size() != 1) {
                        if (ranges.size() != 1)
                            addError(ctx + ": range must be a single [lo, hi]");
                        ok = false;
                    } else {
                        config.ranges = std::move(ranges);
                    }
                }
            } else { // dalitz
                const YAML::Node bn = plot_item["bins"];
                if (!bn || !bn.IsSequence() || bn.size() == 0) {
                    addError(ctx + ": bins must be a non-empty sequence of positive integers");
                    ok = false;
                } else {
                    for (size_t bi = 0; bi < bn.size(); ++bi) {
                        int b = 0;
                        std::string err;
                        if (!yamlStrictInt(bn[bi], b, err) || b <= 0) {
                            addError(ctx + ": bins[" + std::to_string(bi) +
                                     "] must be a positive integer");
                            ok = false;
                            break;
                        }
                        config.bins.push_back(b);
                    }
                }
                if (ok) {
                    const YAML::Node rn = plot_item["range"];
                    if (!rn || !rn.IsSequence() || rn.size() == 0 ||
                        !rn[0].IsSequence()) {
                        addError(ctx + ": range must be a sequence of [lo, hi] ranges");
                        ok = false;
                    } else {
                        for (size_t ri = 0; ri < rn.size(); ++ri) {
                            std::vector<double> row;
                            if (!parseObsRange(rn[ri], row,
                                               ctx + ".range[" + std::to_string(ri) + "]")) {
                                ok = false;
                                break;
                            }
                            config.ranges.push_back(std::move(row));
                        }
                    }
                }
            }
            if (ok && !parseLegacyDisplay(plot_item["display"], ctx, config.display))
                ok = false;
            if (!ok) continue;
            plot_configs_.push_back(std::move(config));
        }
    }
    if (!saw_any) {
        addError("Plot mapping has no recognized legacy keys (mass/cosbeta/dalitz)");
    }
}
