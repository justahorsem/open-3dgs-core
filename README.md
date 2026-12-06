# open-3dgs-core

当前版本：**v0.1**（见 [CHANGELOG.md](CHANGELOG.md)）

开源的 3D Gaussian Splatting（3DGS）硬件后端，用纯 SystemVerilog 写成：**片上 Tile 深度排序 + 定点光栅化 + 早停跳过**。

- 定点结果与 gsplat 的浮点渲染几乎无差别：对真值照片的 PSNR 相差不到 0.02 dB。
- RTL 与 Python 定点黄金模型**逐比特一致**。
- 在 Zynq UltraScale+（ZU5EV）上布局布线后满足 **200 MHz** 时序。
- 不需要 GPU 或 FPGA 板卡，在笔记本上用 Verilator 就能渲染出图像并完成逐像素对比。

![demo](docs/img/demo_mosaic.png)
*`make render_sim` 的输出：左为 FP32 参考，中为 RTL 仿真结果，右为误差热力图（满量程 16 LSB）*

## 结果

| 方面 | 结果 |
|---|---|
| **RTL 正确性** | 全部场景运行与 18 组随机回归（覆盖 1/2 通道、8–32 位排序键、超长 Tile 分段、黑/白背景、随机反压）中，RTL 输出与定点黄金模型逐像素逐比特一致 |
| **画质**（对比真 gsplat CUDA 1.5.3） | Synthetic-NeRF Lego/Chair（自训 30k 步，测试集 PSNR 35.5 dB）与 Tanks&Temples train，共 9 个视角：定点 SSIM ≥ 0.9998，对真值 ΔPSNR −0.019 ~ +0.010 dB |
| **吞吐**（周期精确仿真，按 200 MHz 折算） | 640×480、74 万个高斯：双通道 **42.0 FPS**（单通道 23.1 FPS）；976×544：24.9–31.8 FPS |
| **计算量节省** | 子块包围盒剔除 + 早停，合计省去 65%–89% 的（高斯, 子块）计算（Tanks&Temples 65%–72%，Lego/Chair 72%–89%） |
| **FPGA 实现**（Vivado 2020.2，xczu5ev-sfvc784-1-e，OOC） | 200 MHz 下 **WNS +0.038 ns**、WHS +0.023 ns；LUT 59%、FF 29%、DSP 800（64%）、BRAM 55% |
| **一键演示** | 全新克隆后 `make render_sim` 含 Verilator 编译约 31 s（2 核） |

详细数据见 [docs/results.md](docs/results.md)；对照验收标准逐条核对见 [docs/acceptance_report.md](docs/acceptance_report.md)。

## 快速开始

### 1. RTL 仿真演示（无需 GPU）

依赖：Python 3.9+（numpy、pillow）、Verilator ≥ 5.0、g++、make。

```bash
pip install -r requirements.txt
make render_sim
# out/demo/mosaic.png   FP32 | RTL | 误差热力图
# out/demo/report.json  画质指标 + 周期 / 跳过率 / 吞吐统计
```

流程：程序生成演示场景 → Host 预处理（投影、Tile 划分、定点量化、打包成流）→ Verilator 仿真 RTL → 与 FP32 参考、定点黄金模型对比。

### 2. 真实场景：Tanks&Temples train（无需 GPU）

```bash
scripts/fetch_tandt_train.sh data       # 下载预训练模型与 T&T 照片/COLMAP 相机，生成视角与真值
make render_real PLY=data/train_7000.ply \
                 CAM=data/views/cam_00001_976x544.json GT=data/views/gt_00001_976x544.png
```

### 3. 与真 gsplat CUDA 对比（需要 NVIDIA GPU）

```bash
pip install torch gsplat numpy pillow
bash scripts/run_nerfsynthetic.sh       # Lego/Chair：下载 → gsplat 训练 30k 步 → 3 个测试视角对比
bash scripts/run_gsplat_baseline.sh     # Tanks&Temples train：4 个视角对比
```

这两个脚本在 GPU 机器上只运行定点黄金模型，不需要 Verilator；黄金模型与 RTL 逐比特一致。

### 4. Vivado 综合与布局布线

```bash
vivado -mode batch -source scripts/vivado/synth_ooc.tcl -tclargs [part] [KEY_BITS] [CAP] [LANES] [TSKIP]
```

在 Windows 上也可以直接双击 `run_vivado_synth.bat`，使用前先把其中的 Vivado 路径改成你的安装位置。报告输出在 `build/vivado/`，包括资源、时序，以及按起点/终点汇总的违例路径 `timing_groups.txt`。Kria K26 器件需要 Vivado 2021.1 或更新版本。

### 可调参数

以下 `make` 变量同时作用于 RTL 参数和 Python 模型：

| 变量 | 默认 | 含义 |
|---|---|---|
| `KEY_BITS` | 24 | 深度排序键位数（8/16/24/32，排序趟数 = KEY_BITS/8） |
| `CAP` | 2048 | 片上段缓冲深度；超长 Tile 由 Host 按深度粗分段 |
| `LANES` | 2 | 光栅通道数（1 或 2，每通道 4×4 = 16 个 PE） |
| `TSKIP` | 0 | 放宽的子块冻结阈值（Q0.16，例如 256 = 2^-8）；0 表示与 gsplat 完全一致的精确语义 |
| `BG` | 黑 | 背景色，例如 `BG=1,1,1`（合成场景用白背景） |
| `OPT` | `-O1` | Verilator 模型的 C++ 优化级别；`-O1` 编译快（2 核约 26 s），长时间的大场景仿真可用 `OPT=-O2`（编译约 3 min，仿真快约 35%） |

其他命令：

| 命令 | 作用 |
|---|---|
| `make test` | 随机回归：多种配置 × 随机场景 × 随机反压 |
| `make lint` | Verilator lint |
| `python3 tests/test_projection_vs_gsplat.py` | 与 gsplat 自带参考代码对拍投影（需要 torch + gsplat） |

## 架构

```mermaid
flowchart LR
  H["Host: 投影 / SH / Tile 划分 / 定点量化<br/>（每个 Tile 按 ID 顺序发送，不排序）"] -->|256-bit 流| L[loader + 直方图]
  L --> S["LSD 基数排序<br/>3 缓冲轮转, 2 元素/拍"]
  S --> R0["lane 0: 4×4 PE"]
  S --> R1["lane 1: 4×4 PE"]
  R0 --> O[4×4 子块 RGB888 输出]
  R1 --> O
```

- **片上排序**：每个 Tile 的高斯按到达顺序写入缓冲，再做 3 趟 8 位 LSD 基数排序。排序是稳定的，结果等于按（深度, ID）排序。装载、排序、光栅化三块缓冲轮转并行。
- **定点 PE 流水线**：用块浮点 conic 和 Q15.8 均值求马氏距离，exp 用 257 项查表加线性插值，每拍处理一对（II = 1）。乘法全部打拍，唯一的单拍反馈环是 17×17 的透射率更新。
- **三级跳过**：
  1. Host 生成子块包围盒掩码，不改变结果；
  2. 像素早停，与 gsplat 相同，条件为 T ≤ 1e-4；
  3. 子块内像素全部停止后冻结该子块，Tile 内全部冻结后丢弃剩余高斯。
- **双通道**：两条光栅通道按棋盘格各管 8 个 4×4 子块，通过 BRAM 的第二个读口共享同一个已排序缓冲。
- **背景色寄存器**：像素输出时加上"剩余透射率 × 背景色"。

流格式、定点位宽表、流水线各级、握手时序和资源数据见 [docs/architecture.md](docs/architecture.md)。

## 如何验证

| 层次 | 对比对象 | 方法 |
|---|---|---|
| 投影 / SH | gsplat 自带的 PyTorch 参考实现 | `tests/test_projection_vs_gsplat.py`：可见性与半径完全一致，均值差 < 0.003 px |
| FP32 光栅 | gsplat CUDA 渲染 | 本仓库的 FP32 移植版与之相差 1–3 LSB（PSNR 85–94 dB） |
| 定点模型 | FP32 / gsplat CUDA / 真值照片 | 位宽扫描（24 组配置）、exp 误差穷举分析、9 个视角的 ΔPSNR |
| RTL | 定点黄金模型 | 逐像素比较必须为 0 LSB，同时 PE 混合次数必须相同 |

## 目录

```
rtl/          o3dgs_top / loader / sorter / raster（光栅通道）/ pe / bank / pkg、exp2_lut.svh
sim/          Verilator C++ testbench（随机反压、背景色、性能计数器导出）
python/o3dgs/
  project.py    gsplat 投影 / SH 的 NumPy 移植        tiles.py    Tile 划分
  ref_fp32.py   gsplat 前向光栅核的 FP32 移植          fixed.py    比特精确定点黄金模型
  stream.py     Host -> FPGA 流打包                    metrics.py  PSNR / SSIM
  synth.py      程序生成的演示场景                     cli.py      synth / prep / compare
  scene.py camera.py colmap.py                         PLY / 相机 / COLMAP 读取
scripts/
  run_nerfsynthetic.sh  train_blender_gsplat.py  make_blender_view.py  fetch_zip_members.py   Lego/Chair（GPU）
  run_gsplat_baseline.sh  gsplat_cuda_baseline.py                                             gsplat CUDA 对比（GPU）
  fetch_tandt_train.sh  make_tandt_view.py  make_novel_view.py                                Tanks&Temples 数据与视角
  sweep_bitwidths.py  exp_error.py  collect_results.py  gen_exp_lut.py                        分析与生成工具
  vivado/synth_ooc.tcl  vivado/o3dgs.xdc                                                      Vivado OOC 实现
tests/        RTL 随机回归、投影对拍 gsplat
docs/         architecture.md  results.md  acceptance_report.md  位宽扫描与 exp 误差表
```

## 局限

- **未上板**：还没有 AXI-DMA 外壳、帧缓冲和 ARM 端预处理，FPS 是周期仿真数按 200 MHz 折算的结果。
- **时序余量小**：只有 38 ps，关键路径在透射率环路；若需要更多余量，可以让同一子块不连续两拍发射。
- **Host 预处理用 Python**：投影、SH、Tile 划分未做实时优化；输入带宽约为每个（高斯, Tile）对 32 字节。

## 许可与数据

代码以 MIT 协议发布（见 `LICENSE`）。

测试数据不随仓库发布，使用前请查看各自的许可：
- Tanks&Temples 照片与 INRIA 3DGS 预训练模型；
- Synthetic-NeRF 场景的 Blender 模型来自 blendswap，其中 Lego 为 CC-BY-NC，Chair 为 CC-0。

仓库只附带一个程序生成的演示场景（`scenes/synthetic.ply`）。

本项目的参考实现与对比基准是 [gsplat](https://github.com/nerfstudio-project/gsplat) 和 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)。
