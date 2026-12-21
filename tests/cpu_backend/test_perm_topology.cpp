#include <PermTopology.h>

#include <cassert>
#include <map>
#include <string>
#include <utility>
#include <vector>

int main() {
    // ident2 的最小复刻：pi01/pi02 跨子衰变全同 → 恒等 + 1 个置换 = nSigma 2。
    std::vector<ctpwa::PermChainNode> nodes = {
        {"Jpsi", "pi01", "R"},
        {"R", "pi02", "eta"},
    };
    std::map<std::string, int> idx = {
        {"Jpsi", 0}, {"pi01", 1}, {"pi02", 2}, {"eta", 3}, {"R", 4},
    };
    std::vector<std::string> members = {"pi01", "pi02"};
    std::vector<std::pair<std::vector<std::string>, bool>> groups = {
        {members, true},
    };

    ctpwa::PermTopologyNameInputs with_ident{
        nodes, idx, groups, "ident2", true};
    assert(ctpwa::buildPermTopology(with_ident).nSigma() == 2);

    std::vector<std::pair<std::vector<std::string>, bool>> none;
    ctpwa::PermTopologyNameInputs no_ident{
        nodes, idx, none, "ident2", true};
    assert(ctpwa::buildPermTopology(no_ident).nSigma() == 1);

    return 0;
}
