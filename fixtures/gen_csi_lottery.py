# -*- coding: utf-8 -*-
"""生成 WiFi CSI 与彩票两个场景的固定脱敏样例（可重复生成，结果逐字节确定）。

用法：
    python fixtures/gen_csi_lottery.py

产物：
    fixtures/csi_v1.csv      长表：timestamp, packet_id, antenna, subcarrier, amplitude, phase, activity_label
    fixtures/lottery_v1.csv  长表：issue, draw_time, number, position, region

样例均为合成数据：
- CSI：10 Hz、60 s、2 天线 × 4 子载波；15–40 s 为 walk 段，其余为 sit；
  丢弃 9 个数据包（两段连续丢包）并在个别链路注入跳点，phase 存在 2π 卷绕。
- 彩票：500 期「6 红球（1–33）+ 1 蓝球（1–16）」独立均匀抽取，未注入偏置；
  偏置检验由测试用独立构造的数据完成。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260927

CSI_START = "2024-06-01 10:00:00"
CSI_RATE_HZ = 10.0
CSI_PACKETS = 600
CSI_ANTENNAS = ("A1", "A2")
CSI_SUBCARRIERS = ("SC1", "SC2", "SC3", "SC4")
CSI_DROPPED = tuple(range(150, 155)) + tuple(range(412, 416))   # 5 + 4 个丢包
CSI_WALK = (15.0, 40.0)                                         # 活动段（秒）

LOTTERY_DRAWS = 500
LOTTERY_RED_MAX = 33
LOTTERY_RED_COUNT = 6
LOTTERY_BLUE_MAX = 16
LOTTERY_START = "2020-01-02 20:30:00"


def gen_csi(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    step_ms = int(round(1000.0 / CSI_RATE_HZ))
    t_all = np.arange(CSI_PACKETS) / CSI_RATE_HZ
    ts_all = pd.date_range(CSI_START, periods=CSI_PACKETS, freq=f"{step_ms}ms")
    keep = ~np.isin(np.arange(CSI_PACKETS), np.array(CSI_DROPPED))
    t = t_all[keep]
    ts = ts_all[keep]
    pids = np.flatnonzero(keep)
    walk = (t >= CSI_WALK[0]) & (t < CSI_WALK[1])
    label = np.where(walk, "walk", "sit")
    rows = []
    for a_i, antenna in enumerate(CSI_ANTENNAS):
        for s_i, sc in enumerate(CSI_SUBCARRIERS):
            base = 1.0 + 0.18 * np.sin(0.9 * s_i + 0.5 * a_i)
            # 活动段：更强的幅度起伏与更高频的多普勒样振荡；静止段只留很弱的呼吸样波动
            drive = 0.05 * np.sin(2 * np.pi * 0.3 * t + 0.2 * s_i)
            drive = np.where(walk,
                             0.12 * np.sin(2 * np.pi * 2.2 * t + 0.35 * s_i + 0.2 * a_i)
                             + 0.05 * np.sin(2 * np.pi * 4.0 * t + 0.1 * a_i),
                             drive)
            noise = rng.normal(0.0, np.where(walk, 0.045, 0.018), len(t))
            amp = base + drive + noise
            # 在个别链路注入少量跳点（供异常检测覆盖）
            if antenna == "A1" and sc == "SC1":
                for pid, delta in ((100, 0.85), (300, -0.70), (520, 0.95)):
                    if pid in pids:
                        amp[np.flatnonzero(pids == pid)[0]] += delta
            # 相位：跨子载波线性斜率 + 天线偏置 + 活动引起的扰动，再折叠到 (-π, π]
            phase_true = (1.4 * s_i + 0.6 * a_i) + 0.25 * np.sin(2 * np.pi * 0.1 * t)
            phase_true = phase_true + np.where(
                walk, 0.60 * np.sin(2 * np.pi * 1.7 * t + 0.4 * s_i), 0.0)
            phase = phase_true + rng.normal(0.0, 0.04, len(t))
            wrapped = (phase + np.pi) % (2 * np.pi) - np.pi
            for k in range(len(t)):
                rows.append((ts[k], int(pids[k]), antenna, sc,
                             float(amp[k]), float(wrapped[k]), str(label[k])))
    df = pd.DataFrame(rows, columns=["timestamp", "packet_id", "antenna", "subcarrier",
                                     "amplitude", "phase", "activity_label"])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    return df.sort_values(["timestamp", "antenna", "subcarrier"], kind="mergesort").reset_index(drop=True)


def gen_lottery(seed: int = SEED + 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(LOTTERY_START, periods=LOTTERY_DRAWS, freq="3D")
    rows = []
    for i in range(LOTTERY_DRAWS):
        issue = 2020001 + i
        draw_time = times[i].strftime("%Y-%m-%d %H:%M:%S")
        red = rng.choice(np.arange(1, LOTTERY_RED_MAX + 1), size=LOTTERY_RED_COUNT, replace=False)
        for pos, num in enumerate(red, start=1):
            rows.append((issue, draw_time, int(num), pos, "red"))
        blue = int(rng.integers(1, LOTTERY_BLUE_MAX + 1))
        rows.append((issue, draw_time, blue, 1, "blue"))
    frame = pd.DataFrame(rows, columns=["issue", "draw_time", "number", "position", "region"])
    frame["number_max"] = frame["region"].map({"red": LOTTERY_RED_MAX, "blue": LOTTERY_BLUE_MAX})
    return frame


def main() -> None:
    csi = gen_csi()
    csi.to_csv(os.path.join(HERE, "csi_v1.csv"), index=False)
    lot = gen_lottery()
    lot.to_csv(os.path.join(HERE, "lottery_v1.csv"), index=False)
    print(f"csi_v1.csv: {len(csi)} 行 {csi['packet_id'].nunique()} 个包 / "
          f"{csi['antenna'].nunique()} 天线 × {csi['subcarrier'].nunique()} 子载波")
    print(f"lottery_v1.csv: {len(lot)} 行 {lot['issue'].nunique()} 期 / "
          f"{lot['region'].nunique()} 个区域")


if __name__ == "__main__":
    main()
