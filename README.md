<div align="center">

# Airtime

**从一段滑雪视频，重建滑雪者的 3D 骨架。**

单目视频 → 目标锁定 → 2D 关键点 → 3D 人体 → 融合骨架 → HDR/SDR 叠加渲染

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![CI](https://github.com/PanYuHaa/Airtime/actions/workflows/ci.yml/badge.svg)](https://github.com/PanYuHaa/Airtime/actions/workflows/ci.yml)

</div>

---

## 这是什么

给定一段自由式滑雪（空中技巧 / 坡面障碍）的单目视频，Airtime 输出**逐帧的 3D 人体骨架**与跟随原片色彩空间的叠加可视化视频，支持姿态分析、转体分解与动作评估。

```
输入视频 (mp4 / mov / HLG / PQ / VFR)
      │
      ▼
   M0 预处理 ──── 转码 1080p 30fps CFR / 旋转校正 / 镜头切分 / 精确时序契约
      │
      ▼
   M1 跟踪 ────── YOLOX 检测 + 运动特征目标锁定 + SAM 2.1 跨进程补帧
      │
      ▼
   M2 2D 关键点 ─ RTMPose-x (Halpe26) + 倒立旋转重识别 + 目标可疑自检
      │
      ▼
   M3 3D 重建 ─── GEM-X 跨进程按段推理（SOMA 77 关节）
      │
      ▼
   M3F 融合 ───── 2D/3D 相似变换对齐 + 双模型互证校正 + 骨长/质量门保护
      │
      ▼
   M7 起跳分析 ── 多段起跳检测 + 髋垂足雪面/道具走线 + 膝关节发力曲线
      │
      ▼
   M8 叠加渲染 ── 对齐 style.json 样式（骨架 + 雪面走线 + 画中画曲线），SDR/HDR 色彩管理
```

### 核心特性

- **锁定做动作的运动员**：以滑行速度、竖直加速度（腾空）与轨迹纵向跨度为主特征，并结合贴边/宽高比/跳变惩罚，避免误锁静态旁观者或拍摄者。
- **2D/3D 双模型互证**：将 RTMPose 2D 观测与 GEM-X 内部 ViTPose 观测互相印证，剔除分歧点与左右互换。
- **骨长保护与通用质量门**：融合后逐骨校验长度并回退超差端点；最终平滑后执行通用质量门，并同步降级碎段，保证 `skeleton.json`、`tracking.json`、`segments.json` 三份产物一致。
- **可复现与可追溯**：M1/M2 ONNX 推理开启确定性 cuDNN 算法选择（跨进程逐位一致）；M3 GEM-X 3D 段在 GPU 上存在约 `0.085%` 浮点尾差。所有中间缓存均绑定输入签名，失败与降级均如实写入产物并通过退出码传播。
- **HDR / SDR 色彩管理**：普通 SDR 原片输出带 `bt709` 标签的 8-bit H.264；10-bit HLG/PQ 原片输出 10-bit HEVC 主版本（`overlay.mp4`）以及 `hable (npl=203)` 色调映射的 SDR 分享版（`overlay_sdr.mp4`）。

---

## 安装

### 运行环境总览

Airtime 采用**双环境跨进程隔离**：轻量化主流程运行 2D 与后处理，重型 PyTorch + CUDA 子环境负责 GEM-X 与 SAM 2.1。

| 环境 | 用途 | 推荐版本 |
|---|---|---|
| 主流程环境 | M0 / M1 / M2 / M3 调度 / M3F / M8 / `airtime-eval` | Python `3.10+`（CI 覆盖 `3.10`–`3.12`）、`ffmpeg` 4.x+ |
| torch + CUDA 子环境 | M3 GEM-X 与 M1 SAM 2.1 子进程 | Python `3.12` + CUDA `12.8` + PyTorch `>= 2.10` |

> 如需开箱即用的容器化部署，见 [docs/DOCKER.md](docs/DOCKER.md)。

### 1. 系统依赖

**Ubuntu / WSL2**

```bash
sudo apt update
sudo apt install -y ffmpeg python3-pip python3-venv git
```

**macOS**

```bash
brew install ffmpeg
```

**Windows**：建议在 WSL2（Ubuntu 24.04）下运行。

### 2. 安装主流程环境

**CPU / macOS**

```bash
git clone https://github.com/PanYuHaa/Airtime.git
cd Airtime

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**NVIDIA GPU（Ubuntu / WSL2）**

`rtmlib` 会同时安装 CPU 版 `onnxruntime` 且与 `onnxruntime-gpu` 共用模块目录，请按以下三步完成 GPU 安装：

```bash
pip install -e ".[gpu]"
pip uninstall -y onnxruntime
pip install --force-reinstall --no-deps onnxruntime-gpu
```

### 3. 安装 GEM-X 与 SAM 2.1 子环境（torch + CUDA）

在独立 conda/venv 环境（推荐 Python `3.12` + CUDA `12.8` + PyTorch `>= 2.10`）中安装 [NVlabs/GEM-X](https://github.com/NVlabs/GEM-X) 与 [facebookresearch/sam2](https://github.com/facebookresearch/sam2)，然后配置环境变量指向该解释器与代码目录：

```bash
export AIRTIME_GEMX=/path/to/GEM-X
export AIRTIME_GEMX_PYTHON=/path/to/torch-env/bin/python
# 可选：未设置时默认复用 AIRTIME_GEMX_PYTHON
export AIRTIME_SAM2_PYTHON=/path/to/torch-env/bin/python
```

### 4. 准备模型权重

模型权重不随仓库分发，默认放置在 `models/` 下（也可通过 `AIRTIME_MODELS` 指定外部目录）：

```text
models/
├── yolox_x_8xb8-300e_humanart-a39d44ed.onnx
├── rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288.onnx
├── sam2.1_hiera_large.pt
├── sam2/                      # SAM 2.1 代码目录
└── GEM-X/                     # GEM-X 代码与权重目录
    ├── weights/               # body_s240000.ckpt, vitpose.pth 等
    └── assets/soma/           # SOMA 人体资产
```

### 5. 环境自检

```bash
airtime-check --strict
```

全部就绪会输出 `✓ 环境自检通过`；若有缺失项，会逐条列出缺失的文件或环境变量。

---

## 快速开始

```bash
# 全流程运行（默认输出到 runs/default）
airtime input.mp4

# 指定输出目录
airtime input.mp4 --out runs/my_ski

# 仅生成骨架数据，跳过叠加视频
airtime input.mp4 --out runs/my_ski --no-overlay

# 只运行到指定阶段（prep / track / pose2d / gemx / fuse / analyze / overlay）
airtime input.mp4 --out runs/my_ski --stage analyze

# 跳过 M7 起跳走线与曲线分析（仅纯骨架流程）
airtime input.mp4 --out runs/my_ski --no-analysis

# 指定推理设备（cuda / cpu）
airtime input.mp4 --out runs/my_ski --device cuda
```

也支持模块方式调用：

```bash
python -m airtime.run input.mp4 --out runs/my_ski
```

### 输出目录结构

```text
runs/my_ski/
├── clips/                预处理后的 1080p 30fps CFR 视频
├── meta/                 视频元信息、缓存签名与 target_suspect 自检结果
├── frames/               精确时序契约（源帧号 / PTS / VFR / 慢放物理时间）
├── tracking/             逐帧跟踪框、来源与状态
├── segments/             骨架段、推理窗口与 SAM2 运行状态
├── pose2d/               Halpe26 2D 关键点与置信度 (.npz)
├── work/                 M3 临时裁片、.pt 与块签名 sidecar (.json)
├── gem/                  M3 GEM-X 分块 3D 输出 (.npz)
├── skeleton/             ★ 最终融合骨架 (<vid>.json)
├── analysis/             ★ M7 起跳走线与膝关节发力曲线 (<vid>.json + PNG 双曲线)
├── render/<vid>/         叠加视频（overlay.mp4；HDR 源片额外生成 overlay_sdr.mp4）
└── *_stats.json          各阶段统计与失败记录（index.json 等）
```

主产物 `skeleton/<vid>.json` 结构示例（完整契约见 [docs/data-schema.md](docs/data-schema.md)）：

```json
{
  "video": "my_ski",
  "fps": 30,
  "joint_names": ["Hips", "Spine1", "..."],
  "target_suspect": {"flag": false, "mean_conf": 0.68, "detect_pct": 85.0, "reasons": []},
  "frames_data": [
    {
      "i": 0,
      "t": 0.0,
      "status": "skeleton",
      "quality": "ok",
      "joints": { "Hips": [812.3, 645.1], "Spine1": [815.0, 620.4] }
    },
    {
      "i": 1,
      "t": 0.033,
      "status": "track_only",
      "joints": null
    }
  ]
}
```

逐帧 `status` 枚举：

| 值 | 含义 |
|---|---|
| `skeleton` | 当前帧输出可靠融合骨架 |
| `track_only` | 跟到了目标，但框过小、SAM2 漂移或触发质量门/碎段降级，不输出骨架 |
| `none` | 当前帧未跟踪到目标 |

---

## 单独调用各阶段

各阶段脚本均支持独立运行，默认输出目录统一为 `runs/default`：

```bash
python -m airtime.pipeline.m0_prep --videos data/videos --out runs/demo
python -m airtime.pipeline.m1_track --pkg runs/demo --out runs/demo --device cuda
python -m airtime.pipeline.m2_pose2d --track runs/demo --out runs/demo --device cuda
python -m airtime.pipeline.m3_gemx --pkg runs/demo --out runs/demo --device cuda
python -m airtime.pipeline.m3f_fuse --out runs/demo
python -m airtime.pipeline.m7_takeoff --pkg runs/demo --out runs/demo
python -m airtime.pipeline.m8_overlay --pkg runs/demo --out runs/demo
```

---

## 配置与环境变量

所有算法门限集中在 **`configs/pipeline.json`**，视觉样式集中在 **`configs/style.json`**，代码通过 `cfg.require()` 严格读取，不硬编码阈值。

```jsonc
{
  "m1_track": {
    "min_person_height_px": 80,      // 检测框最小高度阈值
    "lock": {
      "weight_duration": 0.20,        // 目标打分中时长占比权重
      "sam2_drift_ratio": 3.0         // SAM2 漂移跟丢阈值
    }
  },
  "m3f_fusion": {
    "reliability": {
      "time_continuity_ratio": 0.08,  // 时间连续性门限
      "two_model_agree_ratio": 0.05   // 两独立模型互证门限
    }
  }
}
```

常用调优参数：

| 参数 | 默认值 | 调整场景 |
|---|---|---|
| `m1_track.min_person_height_px` | `80` | 远景小目标较多时适当调低 |
| `m1_track.lock.weight_duration` | `0.20` | 需要更偏重剧烈运动特征而非出现时长时调低 |
| `m3f_fusion.reliability.two_model_agree_ratio` | `0.05` | 两模型分歧偏大导致融合率偏低时适当放宽 |

### 环境变量

| 变量 | 作用 | 默认值 |
|---|---|---|
| `AIRTIME_MODELS` | 模型目录 | `./models` |
| `AIRTIME_CONFIGS` | 配置目录 | `./configs` |
| `AIRTIME_DATA` | 数据目录 | `./data` |
| `AIRTIME_OUTPUT` | 输出根目录 | `./runs` |
| `AIRTIME_GEMX` | GEM-X 代码与权重目录 | `./models/GEM-X` |
| `AIRTIME_GEMX_PYTHON` | GEM-X 独立 torch 解释器路径 | 无（需显式配置） |
| `AIRTIME_SAM2` | SAM 2.1 代码目录 | `./models/sam2` |
| `AIRTIME_SAM2_CKPT` | SAM 2.1 权重文件 | `models/<m1_track.sam2.checkpoint>` |
| `AIRTIME_SAM2_PYTHON` | SAM 2.1 独立 torch 解释器路径 | 复用 `AIRTIME_GEMX_PYTHON` |

---

## 项目结构

```text
Airtime/
├── .github/                  CI 工作流与 Issue/PR 模板
├── src/airtime/
│   ├── cfg.py                配置严格读取、路径解析与环境自检 (`airtime-check`)
│   ├── run.py                一键入口 (`airtime`)
│   ├── eval.py               基准评测、逐帧对比与目检拼图 (`airtime-eval`)
│   ├── segments.py           骨架段切分与推理窗口合并（M1/M3F 共用）
│   ├── stage.py              阶段结果汇总与退出码传播
│   ├── time_contract.py      精确时序契约（PTS / VFR / 慢放物理时间）
│   ├── takeoff_analysis.py   M7 多段起跳检测、走线稳定与膝关节发力核心算法
│   ├── takeoff_viz.py        M7/M8 高清双曲线 PNG 与视频走线/画中画渲染
│   ├── m1_lock.py            M1 运动特征目标锁定打分
│   ├── det_deterministic.py  ONNX Runtime CUDA 确定性推理补丁
│   └── pipeline/
│       ├── m0_prep.py        M0 预处理与输入签名缓存
│       ├── m1_track.py       M1 目标跟踪调度
│       ├── m1_run_sam2.py    M1 SAM 2.1 跨进程补帧子进程
│       ├── m2_pose2d.py      M2 RTMPose-x 2D 关键点与目标自检
│       ├── m3_gemx.py        M3 GEM-X 窗口切块、缓存签名与跨进程调度
│       ├── m3_run_gemx.py    M3 GEM-X 独立推理子进程
│       ├── m3_export.py      M3 GEM-X 预测结果导出 (.npz)
│       ├── m3f_fuse.py       M3F 2D/3D 融合与质量门保护
│       ├── m7_takeoff.py     M7 起跳走线与膝角发力分析阶段（纯 CPU）
│       └── m8_overlay.py     M8 配置驱动 HDR/SDR 叠加渲染（含走线与画中画）
├── configs/                  pipeline.json / style.json / joint_names.json
├── docs/                     架构设计、数据契约、Docker 与开发规范
├── scripts/                  配置 Schema 校验脚本
└── tests/                    自动化单元测试套件
```

### 工程校验与回归评测

```bash
# 本地运行配置 Schema 校验 + ruff 检查 + pytest 单元测试
make check

# 单次运行评测
airtime-eval runs/demo

# 改动前后指标与逐帧状态/坐标回归对比
airtime-eval --before runs/base --after runs/exp --frame-diff --md runs/compare.md
```

延伸文档：
- 系统架构：[docs/architecture.md](docs/architecture.md)
- 数据契约：[docs/data-schema.md](docs/data-schema.md)
- 容器部署：[docs/DOCKER.md](docs/DOCKER.md)
- 开发指南：[docs/development.md](docs/development.md)
- 变更日志：[CHANGELOG.md](CHANGELOG.md)

---

## 引用与许可证

本仓库代码基于 [Apache-2.0](LICENSE) 许可发布。底层模型与依赖（[NVlabs/GEM-X](https://github.com/NVlabs/GEM-X)、[open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)、[facebookresearch/sam2](https://github.com/facebookresearch/sam2)、[open-mmlab/rtmlib](https://github.com/open-mmlab/rtmlib)）分别受各自许可证约束，商用前请逐一确认。
