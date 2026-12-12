全息图文件口径说明（2026-10-12）
================================
phase_b/g/r.png      真实 SLM 载入口径：TPN 网络原始输出（不减光栅），
                     ((phi-mean+pi) mod 2pi)/2pi*255，与参考实现的
                     Trainer.predict 存盘逐字一致；物理实验/演示用这组。
phase_sim_b/g/r.png  数值仿真口径：网络输出 − phase_grating（减光栅）后同式
                     存盘，仅用于数值评估（论文 PSNR/SSIM 以该相位计算），勿上 SLM。
holo_rgb16.png       三通道 16bit 主档，内容为 SLM 口径（mod 2pi 高精度版）。
两种口径相差一个"隔行 ±1"（隔行 π）调制：2026-10-12 之前导出的旧库
phase_*.png 实为仿真口径，SLM 载入重建模糊，需改用本目录的 phase_*.png。
