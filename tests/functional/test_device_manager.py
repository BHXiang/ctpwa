"""L2 DeviceManager / 容量估算合同（host 侧设备与内存预检）。

覆盖：设备探测、设备属性字段、显存估算单调性/幅度字节口径、编译精度一致性、
容量预检的小数据通过 / 超大数据显式 FAIL。CPU 后端以伪设备运行同样成立。
"""


def test_detect_has_devices():
    """至少检测到 1 个可用设备（CPU 后端为伪设备）。"""
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    assert dm.numDevices() >= 1, "应有至少 1 个可用设备"
    assert dm.hasDevices()


def test_device_info_fields():
    """设备属性（名称/算力/显存）应有效。

    注意: 全量测试时 session 级 make_analysis 缓存会占用大量显存，
    空闲显存可能为 0（GPU 满）——这里只验证数值合法，不要求 free > 0。
    """
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    is_cpu = ctpwa.backend() == "cpu"
    for i in range(dm.numDevices()):
        assert len(dm.deviceName(i)) > 0, f"设备 {i} 名称为空"
        cc_major, cc_minor = dm.deviceComputeCapability(i)
        # CPU 后端的伪设备没有"算力"概念（cc = 0/0），跳过该项而不是判失败。
        if not is_cpu:
            assert cc_major >= 1, f"GPU {i} 算力异常"
        else:
            assert cc_major == 0 and cc_minor == 0, "CPU 伪设备算力应为 0/0"
        total = dm.deviceMemoryTotal(i)
        free = dm.deviceMemoryFree(i)
        assert total > 0, f"设备 {i} 总显存为 0"
        assert 0 <= free <= total, f"设备 {i} 空闲显存数值异常 ({free}/{total})"


def test_estimate_positive():
    """内存估算应为正数，且事件数越多需求越大。"""
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    gpu, other = dm.estimateMemory(1000, 4, 3, 1, 3, True)
    assert gpu > 0 and other > 0, "内存估算应为正"
    gpu2, _ = dm.estimateMemory(10000, 4, 3, 1, 3, True)
    assert gpu2 > gpu, "事件数越多内存需求越大"


def test_estimate_uses_runtime_amplitude_bytes():
    """auto/hybrid 的 A 是 float2(8B)，预检不能按 double 的 16B 高估。"""
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    dm.setAmplitudeBytes(16)
    gpu16, _ = dm.estimateMemory(1000, 4, 3, 1, 3, True)
    dm.setAmplitudeBytes(8)
    gpu8, _ = dm.estimateMemory(1000, 4, 3, 1, 3, True)
    assert dm.amplitudeBytes() == 8
    assert gpu16 - gpu8 == 1000 * 4 * 3 * 8


def test_complex_precision():
    """编译精度一致性：complexSize 与 compiledPrecision 匹配。

    精度编译时确定（ctComplex = cuComplex 8B / cuDoubleComplex 16B），
    运行时 setComplexPrecision 不改变实际内存布局。
    """
    import ctpwa

    dm = ctpwa.dev()
    precision = dm.compiledPrecision()
    assert precision in ("float", "double"), f"未知精度: {precision}"
    expected_size = 8 if precision == "float" else 16
    assert dm.complexSize() == expected_size, (
        f"compiledPrecision={precision} 但 complexSize={dm.complexSize()}"
    )


def test_capacity_small_fits():
    """小数据应通过容量预检。"""
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    # (overall, device, buffer, required, available)
    status, dev, buf, need, avail = dm.checkCapacity([1000], 4, 3, 1, 3, True)
    assert status == 0, f"小数据应 OK, got status={status} buf={buf}"


def test_capacity_large_fails():
    """超大数据应 FAIL（任一 GPU 无法承载）。"""
    import ctpwa

    dm = ctpwa.dev()
    dm.detect()
    # 10 亿事件 × 28 振幅，远超任何消费级显存
    status, dev, buf, need, avail = dm.checkCapacity([1000000000], 28, 3, 2, 3, True)
    assert status == 2, f"超大数据应 FAIL, got status={status}"
    assert buf, "FAIL 时应给出超限 buffer 名"
