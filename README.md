# open-3dgs-core

纯 SystemVerilog 实现的 3D Gaussian Splatting 后端：**片上 Tile 深度排序 + 定点光栅化 + 早停跳过**。不需要 GPU，也不需要 FPGA 板卡：在笔记本上用 Verilator 仿真即可渲染出图像，并与 gsplat 语义的 FP32 参考渲染逐像素对比。

![demo](docs/img/demo_mosaic.png)
*`make render_sim` 的输出：左为 FP32 参考，中为 RTL 仿真结果，右为误差热力图*

## 当前结果（周期精确仿真）

| 项目 | 结果 |
|---|---|
| RTL vs 定点黄金模型 | 8 组真实/合成场景运行 + 18 组随机回归：**逐像素逐比特一致**（最大误差 0 LSB），PE 混合次数一致 |
| 定点 vs FP32（真实场景 train，976×544） | PSNR 63.9–65.4 dB，SSIM ≥ 0.9998 |
| 对真值照片的 ΔPSNR（3 个训练视角） | ≤ 0.001 dB（精确模式） |
| 吞吐（640×480，741k 高斯，182 万个（高斯, Tile）对） | 双通道 **42.0 FPS @200 MHz**（单通道 23.1 FPS） |
| 吞吐（976×544，258 万对） | 24.9–31.8 FPS @200 MHz |
| Vivado 实现（xczu5ev-1，OOC，200 MHz 约束） | **WNS +0.038 ns，时序满足**；LUT 59%、FF 29%、DSP 800（64%）、BRAM 55% |
| 对真 gsplat CUDA（1.5.3） | 定点 SSIM ≥ 0.9998，对真值 ΔPSNR ≤ +0.0015 dB |
| `make render_sim`（全新克隆，含 Verilator 编译） | 40 s |

完整数据见 [docs/results.md](docs/results.md)，对照验收标准逐条核对见 [docs/acceptance_report.md](docs/acceptance_report.md)。FPS 由周期精确仿真按 200 MHz 折算；尚未上板。Windows 上可双击 `run_vivado_synth.bat` 复现 Vivado 实现（改其中的 Vivado 路径）。

## 快速开始

依赖：Python 3.9+（numpy、pillow），Verilator ≥ 5.0，g++，make。

```bash
pip install -r requirements.txt
make render_sim          # 生成合成场景 -> Host 预处理 -> Verilator RTL 仿真 -> 对比
# 结果：out/demo/mosaic.png（FP32 | RTL | 误差热力图）、out/demo/report.json（画质 + 周期统计）
```

真实场景（数据需自行下载，不随仓库发布）：

```bash
scripts/fetch_tandt_train.sh data       # 预训练 train 模型 + T&T 照片/COLMAP 相机，并生成视角
make render_real PLY=data/train_7000.ply \
                 CAM=data/views/cam_00001_976x544.json GT=data/views/gt_00001_976x544.png
```

可调参数（`make` 变量，同时作用于 RTL 参数和 Python 模型）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `KEY_BITS` | 24 | 深度排序键位数（8/16/24/32，排序趟数 = KEY_BITS/8） |
| `CAP` | 2048 | 片上段缓冲深度，超长 Tile 由 Host 按深度粗分段 |
| `LANES` | 2 | 光栅通道数（1 或 2，每通道 4×4 = 16 个 PE） |
| `TSKIP` | 0 | 放宽的子块冻结阈值（Q0.16，例如 256 = 2^-8）；0 = 与 gsplat 完全一致的精确语义 |

其他命令：`make test`（随机回归：多配置 × 随机场景 × 随机反压）、`make lint`、`python3 tests/test_projection_vs_gsplat.py`（需要 torch + gsplat，与 gsplat 自带参考代码对拍投影）。

## 架构一览

```mermaid
flowchart LR
  H["Host: 投影 / SH / Tile 划分 / 定点量化<br/>（每个 Tile 按 ID 顺序发送，不排序）"] -->|256-bit 流| L[loader + 直方图]
  L --> S["LSD 基数排序<br/>3 缓冲轮转, 2 元素/拍"]
  S --> R0["lane 0: 4×4 PE"]
  S --> R1["lane 1: 4×4 PE"]
  R0 --> O[4×4 子块 RGB888 输出]
  R1 --> O
```

- **排序在片上完成**：每个 Tile 的高斯按到达顺序写入缓冲，3 趟 8 位 LSD 基数排序（稳定，结果等于按 (深度, ID) 排序）；装载、排序、光栅化三缓冲轮转并行。
- **定点 PE 流水线**：块浮点 conic + Q15.8 均值求马氏距离，257 项查表 + 线性插值求 exp，II = 1；唯一的单拍反馈环是 17×17 的透射率更新。
- **三级跳过**：Host 生成的子块包围盒掩码（结果不变）→ 像素早停（与 gsplat 相同的 T ≤ 1e-4）→ 子块冻结 / Tile 丢弃。
- **双通道**：两条光栅通道按棋盘格各管 8 个 4×4 子块，共享同一个已排序缓冲的第二个读口。

详见 [docs/architecture.md](docs/architecture.md)（流格式、定点位宽表、流水线各级、资源粗估、已知限制）。

## 目录

```
rtl/        o3dgs_top, loader, sorter, raster(lane), pe, bank, pkg, exp2_lut.svh
sim/        Verilator C++ testbench（随机反压、性能计数器导出）
python/o3dgs/
  project.py   gsplat 投影 / SH 的 NumPy 移植          tiles.py   Tile 划分
  ref_fp32.py  gsplat 前向光栅核的 FP32 移植            fixed.py   比特精确定点黄金模型
  stream.py    Host -> FPGA 流打包                      metrics.py PSNR / SSIM
  synth.py     程序生成的 MIT 演示场景                  cli.py     synth / prep / compare
scripts/    位宽扫描、exp 误差分析、T&T 数据准备、结果汇总、Vivado 脚本
tests/      RTL 随机回归、投影对拍 gsplat
docs/       架构、结果、验收报告
```

## 许可

MIT（见 `LICENSE`）。真实场景数据（INRIA Tanks&Temples 照片、预训练模型）不在仓库内，使用前请查看其各自的许可条款。
