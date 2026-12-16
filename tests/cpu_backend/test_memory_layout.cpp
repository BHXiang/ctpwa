#include <MemoryLayout.h>

#include <cassert>
#include <cstddef>
#include <stdexcept>

int main() {
    ctpwa::MemoryLayout layout;
    layout.n_amplitudes = 137;
    layout.n_polar = 16;
    layout.n_particles = 5;
    layout.amplitude_element_bytes = 8;
    layout.resident_events = {10, 20};
    layout.slcombs_per_jp = {2, 6};
    layout.nsigma_per_jp = {1, 2};

    assert(layout.gpuCount() == 2);
    assert(layout.slFullCount() == 14);
    assert(layout.amplitudeBytes(0) == (std::size_t)10 * 137 * 16 * 8);
    assert(layout.slTableBytes(0) == (std::size_t)10 * 16 * 14 * 16);
    assert(layout.amplitudeBytes(1) == (std::size_t)20 * 137 * 16 * 8);
    assert(layout.residentBytes(0) == layout.amplitudeBytes(0) + layout.slTableBytes(0));
    assert(layout.momentaBytes(0) == (std::size_t)10 * 5 * 32);
    assert(layout.TBytes(0) == (std::size_t)10 * 16 * 16);
    assert(layout.weightBufferBytes(0, false) == (std::size_t)10 * 16 * 16);
    assert(layout.weightBufferBytes(0, true) == (std::size_t)2 * 10 * 16 * 16);
    assert(layout.weightsBytes(0) == (std::size_t)10 * 3 * 8);
    assert(layout.gradientBytes(3) == (std::size_t)137 * 16 + (std::size_t)3 * 8);
    assert(layout.phspMatrixBytes() == (std::size_t)137 * 137 * 16);
    layout.has_double_phsp_matrix = true;
    assert(layout.phspMatrixDoubleBytes() == (std::size_t)137 * 137 * 16);
    assert(layout.workspaceBytes(0, true, 3) ==
           layout.momentaBytes(0) + layout.TBytes(0)
           + layout.weightBufferBytes(0, true) + layout.weightsBytes(0)
           + layout.gradientBytes(3));

    // 提前释放只改变构造期峰值，不改 A 的字节数。
    layout.sl_peak_count = 7;
    assert(layout.slPeakCount() == 7);
    assert(layout.slTableBytes(0) == (std::size_t)10 * 16 * 7 * 16);
    assert(layout.amplitudeBytes(0) == (std::size_t)10 * 137 * 16 * 8);

    // nSigma 列表长度必须一致，避免静默漏算置换表。
    layout.nsigma_per_jp = {1};
    bool threw = false;
    try {
        (void)layout.slFullCount();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    return 0;
}
