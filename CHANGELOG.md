# Changelog

## v0.1 — 2026-12-06

第一个公开版本：3DGS 片上排序与定点光栅化核心，RTL 与比特精确定点黄金模型完全对齐，并在 ZU5EV 上布局布线后满足 200 MHz 时序。

### 硬件（`rtl/`）
- **数据流**：256-bit 高斯流输入，依次经过 loader、片上 LSD 基数排序器、2 条光栅通道，输出 4×4 子块的 RGB888。
- **排序器**：24 位深度键，3 趟稳定排序，每拍处理 2 个元素；装载、排序、光栅化三块缓冲轮转并行；超长 Tile 由 Host 分段送入，按段在片上排序。
- **光栅通道**：每条通道 16 个 PE，求值流水 17 级，每拍处理一对（II = 1）。两条通道按棋盘格分担子块。
- **三级跳过**：子块包围盒剔除、像素早停（gsplat 的 T ≤ 1e-4 语义）、子块冻结与 Tile 丢弃；另有可选的放宽阈值 `TSKIP`。
- **背景色寄存器**：Q3.11 格式，合成场景用白背景。
- **性能计数器**：周期数、跳过率、PE 发射数、排序与光栅忙碌时间等。

### 软件（`python/o3dgs/`、`scripts/`）
- **gsplat 移植与基准**：gsplat 投影/SH 的 NumPy 移植，以及前向光栅核的 FP32 移植；后者与 gsplat CUDA 相差 1–3 LSB。
- **黄金模型**：比特精确的定点模型，配套位宽扫描和 exp 误差穷举分析。
- **一键流程**：
  - `make render_sim` / `make render_real`：Verilator 仿真；
  - `run_gsplat_baseline.sh` / `run_nerfsynthetic.sh`：在 GPU 上与真 gsplat CUDA 对比，后者还包括 Lego/Chair 的 gsplat 训练。
- **Vivado**：OOC 综合与布局布线脚本 `scripts/vivado/synth_ooc.tcl`；Windows 上可直接双击 `run_vivado_synth.bat`。

### 验证结果
- **RTL 正确性**：全部场景运行与 18 组随机回归中，RTL 与黄金模型逐像素逐比特一致。
- **画质**：对比真 gsplat CUDA 1.5.3，Synthetic-NeRF Lego/Chair（自训，测试集 PSNR 35.5 dB）与 Tanks&Temples train 共 9 个视角：定点 SSIM ≥ 0.9998，对真值 ΔPSNR −0.019 ~ +0.010 dB。
- **吞吐**：周期仿真按 200 MHz 折算，640×480、74 万个高斯为 42.0 FPS（双通道）。
- **FPGA 实现**：Vivado 2020.2、xczu5ev-sfvc784-1-e、OOC、200 MHz 下 WNS +0.038 ns；LUT 59%、FF 29%、DSP 64%、BRAM 55%。
- **一键演示**：全新克隆后 `make render_sim` 含编译约 31 s。

### 已知限制
- **未上板**：还没有 AXI-DMA、帧缓冲和 ARM 端预处理。
- **时序余量小**：200 MHz 下只有 38 ps；Kria K26 器件需要 Vivado 2021.1 或更新版本复核。
- **Host 预处理用 Python**：未针对实时运行做优化。
