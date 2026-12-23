// src/DataReader.cu — 输入数据读取（纯 host；见 include/DataReader.h）
//
// `.dat` 路径保持原实现不变；ROOT 路径通过 ctpwa::rootio::Reader 读 TTree
// （四动量分支 + 权重分支），不再直接使用 TFile/TTree/TLorentzVector。
// 错误约定沿用旧实现：打印 `Error: ...` 并返回已读部分（不抛异常到调用方）。
#include <DataReader.h>

#include <rootio/RootIO.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// 单次 read_tlv_block 的事件块大小：限制临时缓冲与单次 rootio 调用/helper RPC
// 载荷（全量读取数百万事件时不至于一次分配/传输超大数组）；结果与逐事件读一致。
constexpr int64_t kRootReadChunkEvents = 100000;

// 从 rootio 错误文本区分“找不到 TTree”与“打不开文件”。实际 rootio 文案：
//   file 打不开: "rootio_reader_open: cannot open ROOT file '<path>'"
//   树不存在:   "rootio_reader_open: TTree '<tree>' not found in '<path>'"
//   对象非树:   "rootio_reader_open: object '<tree>' ... is not a TTree (...)"
//   树名为空:   "rootio_reader_open: tree name is null or empty (path='...')"
// 后端还会包一层 "rootio helper/inprocess reader_open: ... [ROOTIO_E...]"。
// 文件路径本身可能含 "tree"/"TTree" 字样，因此优先匹配明确文案，再退回泛化判断。
bool rootioErrorIsMissingTree(const std::string& msg)
{
    // 1) 明确缺树 / 树名非法
    if (msg.find("TTree '") != std::string::npos &&
        msg.find("not found") != std::string::npos)
        return true;
    if (msg.find("tree name is null or empty") != std::string::npos)
        return true;
    // 2) 对象存在但不是 TTree（类型错误）：按“打不开 ROOT 文件”报告
    if (msg.find("is not a TTree") != std::string::npos)
        return false;
    // 3) 明确文件打开失败（优先于路径中偶然出现的 tree 字样）
    if (msg.find("cannot open") != std::string::npos ||
        msg.find("Cannot open") != std::string::npos ||
        msg.find("failed to open") != std::string::npos ||
        msg.find("Failed to open") != std::string::npos)
        return false;
    // 4) 其它/测试替身文案兜底
    if (msg.find("TTree") != std::string::npos)
        return true;
    const bool mentions_tree = msg.find("tree") != std::string::npos;
    if (!mentions_tree)
        return false;
    return msg.find("not found") != std::string::npos ||
           msg.find("Not found") != std::string::npos ||
           msg.find("no such") != std::string::npos ||
           msg.find("No such") != std::string::npos ||
           msg.find("does not exist") != std::string::npos ||
           msg.find("missing") != std::string::npos ||
           msg.find("Missing") != std::string::npos;
}

}  // namespace

std::map<std::string, std::vector<LorentzVector>> readMomentaFromDat(
    const std::vector<std::string>& fileinfo,
    const std::vector<std::string>& particleNames,
    const std::vector<std::string>& particlelists,
    int nEvents,
    int offset,
    ctpwa::rootio::Reader* shared_reader)
{
    std::map<std::string, std::vector<LorentzVector>> fullMomenta;
    for (const auto& name : particlelists)
    {
        fullMomenta[name] = std::vector<LorentzVector>();
    }

    // 检查输入参数
    if (fileinfo.size() < 2)
    {
        std::cerr
            << "Error: fileinfo must contain at least file type and filename"
            << std::endl;
        return fullMomenta;
    }

    std::string fileType = fileinfo[0];
    std::string filename = fileinfo[1];

    std::unordered_set<std::string> particleNameSet(particleNames.begin(),
        particleNames.end());
    std::string initialName;
    bool foundParticle = false;

    for (const auto& name : particlelists)
    {
        if (particleNameSet.find(name) == particleNameSet.end())
        {
            if (!foundParticle)
            {
                initialName = name;
                foundParticle = true;
            }
            else
            {
                std::cerr
                    << "Error: Found multiple particles in particlelists not "
                    "present in particleNames"
                    << std::endl;
                return fullMomenta;
            }
        }
    }

    // 处理DAT文件
    if (fileType == "dat")
    {
        std::ifstream file(filename);
        if (!file.is_open())
        {
            std::cerr << "Error: Cannot open file " << filename << std::endl;
            return fullMomenta;
        }

        std::string line;
        int eventCount = 0;
        int lineCount = 0;
        int skippedEvents = 0;
        int particlesPerEvent = particleNames.size();
        int skipLines = offset * particlesPerEvent;

        while (std::getline(file, line))
        {
            if (line.empty())
                continue;

            std::istringstream iss(line);
            double E, px, py, pz;

            if (iss >> E >> px >> py >> pz)
            {
                // Skip lines for offset events
                if (lineCount < skipLines) {
                    lineCount++;
                    continue;
                }

                // 根据行号确定粒子类型
                int particleIndex = (lineCount - skipLines) % particlesPerEvent;
                const std::string& particleName = particleNames[particleIndex];

                fullMomenta[particleName].emplace_back(E, px, py, pz);
                lineCount++;

                // 每读完一组粒子表示完成一个事件
                if (particleIndex == particlesPerEvent - 1)
                {
                    LorentzVector initialMomentum(0, 0, 0, 0);
                    for (const auto& name : particleNames)
                    {
                        initialMomentum =
                            initialMomentum + fullMomenta[name].back();
                    }

                    fullMomenta[initialName].emplace_back(initialMomentum);

                    eventCount++;

                    // 如果指定了事件数并且已达到，则停止读取
                    if (nEvents > 0 && eventCount >= nEvents)
                    {
                        break;
                    }
                }
            }
            else
            {
                std::cerr << "Warning: Invalid line format: " << line
                    << std::endl;
            }
        }

        file.close();
    }
    // 处理ROOT文件
    else if (fileType == "ROOT" || fileType == "root")
    {
        if (fileinfo.size() < 3)
        {
            std::cerr
                << "Error: For ROOT files, fileinfo must contain at least file "
                "type, filename and TTree name"
                << std::endl;
            return fullMomenta;
        }

        std::string treeName = fileinfo[2];

        // 准备分支名列表。如果提供了分支名，使用提供的分支名。
        // 合法上界：fileinfo = {类型, 文件, TTree, 分支0..N-1} 至少 3+N 项；
        // 旧条件写成 2+N 会越界访问 fileinfo[3+i]（见 rootio 设计 §3 补充观察）。
        std::vector<std::string> branchNames;
        if (fileinfo.size() >= 3 + particleNames.size())
        {
            for (size_t i = 0; i < particleNames.size(); ++i)
            {
                branchNames.push_back(fileinfo[3 + i]);
            }
        }
        // 否则使用粒子名作为分支名
        else
        {
            branchNames = particleNames;
        }

        ctpwa::rootio::RootIOOperationScope rootio_scope;

        // 复用调用方（同一顶层操作内）已打开的 reader；否则本地打开并 RAII 关闭。
        ctpwa::rootio::Reader local_reader;
        ctpwa::rootio::Reader* reader =
            (shared_reader != nullptr && shared_reader->is_open())
                ? shared_reader
                : &local_reader;
        if (reader == &local_reader)
        {
            try
            {
                local_reader.open(filename, treeName);
            }
            catch (const std::exception& e)
            {
                if (rootioErrorIsMissingTree(e.what()))
                {
                    std::cerr << "Error: Cannot find TTree " << treeName
                        << " in file " << filename << std::endl;
                }
                else
                {
                    std::cerr << "Error: Cannot open ROOT file " << filename
                        << std::endl;
                }
                return fullMomenta;
            }
        }

        // 读取事件数并截断范围（支持 offset + nEvents 分块: truth/phsp 积分按批读取）
        int64_t nTotal = 0;
        try
        {
            nTotal = reader->entries();
        }
        catch (const std::exception& e)
        {
            std::cerr << "Error: Cannot get entries of TTree " << treeName
                << " in file " << filename << ": " << e.what() << std::endl;
            return fullMomenta;
        }

        const int64_t iBegin =
            std::min<int64_t>(std::max<int64_t>(offset, 0), nTotal);
        int64_t iEnd = nTotal;
        if (nEvents > 0)
            iEnd = std::min<int64_t>(
                iBegin + static_cast<int64_t>(nEvents), nTotal);

        const size_t nBranches = particleNames.size();
        if (nBranches == 0)
        {
            // 旧实现（无分支时）仍逐事件合成初态动量（全 0）；保持该语义。
            for (int64_t iEvent = iBegin; iEvent < iEnd; ++iEvent)
            {
                LorentzVector initialMomentum(0, 0, 0, 0);
                fullMomenta[initialName].emplace_back(initialMomentum);
            }
        }
        else
        {
            std::vector<double> buffer;
            for (int64_t iChunk = iBegin; iChunk < iEnd;
                 iChunk += kRootReadChunkEvents)
            {
                const int64_t nChunk =
                    std::min<int64_t>(kRootReadChunkEvents, iEnd - iChunk);
                buffer.resize(static_cast<size_t>(nChunk) * nBranches * 4);
                try
                {
                    reader->read_tlv_block(
                        branchNames, iChunk, nChunk, buffer.data());
                }
                catch (const std::exception& e)
                {
                    // 保留已读到的部分（前面的块），打印原因后非抛异常返回。
                    std::cerr << "Error: Cannot get momenta branches from TTree "
                        << treeName << " in file " << filename << ": "
                        << e.what() << std::endl;
                    return fullMomenta;
                }

                // buffer 布局 [event][branch][4] = (E, px, py, pz)
                for (int64_t iEvent = 0; iEvent < nChunk; ++iEvent)
                {
                    const double* eventData =
                        buffer.data() + static_cast<size_t>(iEvent) *
                            nBranches * 4;
                    for (size_t i = 0; i < nBranches; ++i)
                    {
                        const double* p = eventData + i * 4;
                        fullMomenta[particleNames[i]].emplace_back(
                            p[0], p[1], p[2], p[3]);
                    }

                    // 计算初始粒子的四动量
                    LorentzVector initialMomentum(0, 0, 0, 0);
                    for (const auto& name : particleNames)
                    {
                        initialMomentum =
                            initialMomentum + fullMomenta[name].back();
                    }
                    fullMomenta[initialName].emplace_back(initialMomentum);
                }
            }
        }
    }
    else
    {
        std::cerr << "Error: Unknown file type: " << fileType << std::endl;
        return fullMomenta;
    }

    return fullMomenta;
}
std::vector<double> readWeightValuesFromFile(
    const std::vector<std::string>& fileinfo, long expected,
    ctpwa::rootio::Reader* shared_reader)
{
    std::vector<double> weights;

    if (fileinfo.empty()) {
        std::cerr << "Error: fileinfo is empty" << std::endl;
        return weights;
    }

    const std::string fileType = fileinfo[0];
    const std::string filename = fileinfo.size() > 1 ? fileinfo[1] : "";

    // 常量权重: 只传一个值，所有事例乘以这个 weight
    if (fileinfo.size() == 1) {
        if (expected < 0) {
            std::cerr << "Error: constant weight needs the event count" << std::endl;
            return weights;
        }
        double const_weight = 0.0;
        try {
            const_weight = std::stod(fileType);
        } catch (const std::exception&) {
            std::cerr << "Error: cannot parse constant weight '" << fileType << "'" << std::endl;
            return weights;
        }
        weights.assign(static_cast<size_t>(expected), const_weight);
        return weights;
    }

    // DAT 文件: 每行一个权重
    if (fileType == "dat")
    {
        std::ifstream file(filename);
        if (!file.is_open())
        {
            std::cerr << "Error: Cannot open file " << filename << std::endl;
            return weights;
        }

        double weight = 0.0;
        while (file >> weight)
        {
            weights.push_back(weight);
        }

        file.close();
    }
    // ROOT 文件: 从 TTree 的指定分支逐事件读
    else if (fileType == "ROOT" || fileType == "root")
    {
        if (fileinfo.size() < 4)
        {
            std::cerr << "Error: For ROOT files, fileinfo must contain at least file "
                "type, filename, TTree name and weight branch name" << std::endl;
            return weights;
        }

        const std::string treeName = fileinfo[2];
        const std::string branchName = fileinfo[3];

        ctpwa::rootio::RootIOOperationScope rootio_scope;

        // 复用调用方在同一顶层操作内已打开的 reader（仅当调用方确认是同一文件/树）；
        // 否则本次调用内本地打开并 RAII 关闭。
        ctpwa::rootio::Reader local_reader;
        ctpwa::rootio::Reader* reader =
            (shared_reader != nullptr && shared_reader->is_open())
                ? shared_reader
                : &local_reader;
        if (reader == &local_reader)
        {
            try
            {
                local_reader.open(filename, treeName);
            }
            catch (const std::exception& e)
            {
                if (rootioErrorIsMissingTree(e.what()))
                {
                    std::cerr << "Error: Cannot find TTree " << treeName
                        << " in file " << filename << std::endl;
                }
                else
                {
                    std::cerr << "Error: Cannot open ROOT file " << filename
                        << std::endl;
                }
                return weights;
            }
        }

        int64_t nEntries = 0;
        try
        {
            nEntries = reader->entries();
        }
        catch (const std::exception& e)
        {
            std::cerr << "Error: Cannot get entries of TTree " << treeName
                << " in file " << filename << ": " << e.what() << std::endl;
            return weights;
        }
        if (nEntries < 0)
            nEntries = 0;

        weights.resize(static_cast<size_t>(nEntries));
        if (nEntries > 0)
        {
            try
            {
                reader->read_double(
                    branchName, 0, nEntries, weights.data());
            }
            catch (const std::exception& e)
            {
                // 缺分支/类型不符等：不返回半截/未初始化缓冲区。
                weights.clear();
                std::cerr << "Error: Cannot get weight branch " << branchName
                    << " from TTree " << treeName << " in file " << filename
                    << ": " << e.what() << std::endl;
                return weights;
            }
        }
    }
    else
    {
        std::cerr << "Error: Unknown file type: " << fileType << std::endl;
    }

    return weights;
}
