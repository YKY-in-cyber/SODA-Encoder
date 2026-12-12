#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全息图口径守门校验：给定 8bit 相位 PNG，判定它是 SLM 载入口径还是仿真口径。

签名依据（详见 docs/README_holo_convention.txt，2026-10-12 实测标定）：
  SLM 口径（网络原始输出）：灰度均值=127.5、窄区间无满量程回卷（跨度约 3.4-3.8 rad）、
      z 频谱 DC≈0.43 + 对角角≈0.40 + 竖边≈0.08（原生对角 2px 载波）。
  仿真口径（减隔行 π 光栅）：0-255 满量程回卷（跨度≈2π）、
      DC≈0.10 + 竖边≈0.43（隔行调制把低频搬到竖直 Nyquist）。
  两种口径相差一个"隔行 ±1"调制；仿真口径文件加载到 SLM 会重建模糊。

用法：python verify_holo.py a.png b.png ...
"""
import sys

import cv2
import numpy as np


def signature(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    g = g.astype(np.float64)
    H, W = g.shape
    span = (g.max() - g.min()) / 255.0 * 2 * np.pi
    z = np.exp(1j * g / 255.0 * 2 * np.pi)
    E = np.abs(np.fft.fftshift(np.fft.fft2(z))) ** 2
    tot = E.sum()

    def frac(r, c, k=3):
        return E[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1].sum() / tot

    return dict(mean=g.mean(), span_rad=span,
                dc=frac(H // 2, W // 2), corner=frac(0, 0),
                v_edge=frac(0, W // 2), u_edge=frac(H // 2, W - 1))


def classify(s):
    """返回 (判定, 依据)。判据来自 2026-10-12 的实测分布，留了安全余量。"""
    if s["dc"] > 0.30 and s["corner"] > 0.30 and s["v_edge"] < 0.15 and s["span_rad"] < 4.5:
        return "SLM-OK   (真实 SLM 载入口径，可直接加载)", \
            f"DC={s['dc']:.2f} corner={s['corner']:.2f} v={s['v_edge']:.2f} span={s['span_rad']:.2f}rad"
    if s["dc"] < 0.20 and s["v_edge"] > 0.30:
        return "SIM-ONLY (仿真口径/旧错误口径，勿上 SLM)", \
            f"DC={s['dc']:.2f} corner={s['corner']:.2f} v={s['v_edge']:.2f} span={s['span_rad']:.2f}rad"
    return "UNKNOWN  (签名不在两类之间，人工检查)", \
        f"DC={s['dc']:.2f} corner={s['corner']:.2f} v={s['v_edge']:.2f} span={s['span_rad']:.2f}rad"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    bad = 0
    print(f"{'file':52s} {'mean':>6s} {'span':>5s} {'DC':>5s} {'corn':>5s} {'v':>5s}  verdict")
    for p in sys.argv[1:]:
        s = signature(p)
        verdict, why = classify(s)
        print(f"{p:52s} {s['mean']:6.1f} {s['span_rad']:5.2f} {s['dc']:5.2f} "
              f"{s['corner']:5.2f} {s['v_edge']:5.2f}  {verdict}")
        if "SIM-ONLY" in verdict or "UNKNOWN" in verdict:
            bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
