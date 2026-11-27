# 3DQA: 3DGS / 4DGS Dynamic Avatar Perceptual Quality Assessment

面向可驱动 3D Gaussian Splatting 头像（[`Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar)）的感知评测诊断、2026 年底最新 VLM-QA / 3DGS-QA 前沿文献调研、下一代 VLM 微调框架（`Q-3DGS → LiveQ-4DGS`）设计及可运行评测原型。

## 目录结构

```text
3DQA/
├── README.md
└── qa_exploration/
    ├── 3DGS_VLM_QA_Report.md            # 完整四阶段深度调研、诊断与方法设计报告
    ├── region_and_temporal_metrics.py   # 区域解耦（腐蚀前景/边缘环带/膨胀自由空间）+ 微偏移容忍 + 时序闪烁评测
    ├── vlm_qa_evaluator.py              # Qwen3-VL / Qwen2.5-VL 单次前向 1-9 期望打分 + Ref-Cue + 去偏 2AFC + BT 求解器
    ├── mock_metrics_results.json        # 合成受控自测输出（复现观感-PSNR 倒挂）
    ├── mock_vlm_results.json            # VLM 评估器离线闭环自测输出
    ├── real_eval_results.json           # 真实 6 组 Live3DGSAvatar 渲染模型（100 帧动态段 + 49 帧 sweep）实测输出
    └── real_vlm_mock_results.json       # VLM 评估器真实渲染目录接入自测输出
```

## 当前进度

- **Phase 1（已完成）**：完成 [`CherryRH/Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar)（commit `5a20bed`）源码审计与“观感-PSNR 错位”五重根因诊断（4px 边界掩膜主导与训练/评测阈值错位、锐度放大 2.5× 的微偏移惩罚、黑底 $I = C + Tb$ 自由空间薄雾致盲、SyncFix 高频先验的 MSE 悖论、正脸偏斜与零时序指标），并在 6 组真实渲染模型上定量验证。
- **Phase 2（已完成）**：完成 2026.08–2026.11 核心团队文献追踪与五维横向对比，覆盖翟广涛/徐异凌团队（`3DGSV-Assessor` `2611.04498`、`3DGSI-Assessor` `2608.03279`、`H4DQA/A3gent`）、林维斯团队（`Lost in Read-out` `2611.22564`、`MUGSQA`、`Compare2Score`、`AgenticIQA`）、马柯德团队（`A-FINE`、`VisualQuality-R1`、`MDS-VQA`、`PrISM-IQA`、`LAPS`）及 3DGS 原生前沿（`GaussFlaw` `2611.02767`、`SpatialQ` `2607.26595`、`GS-PQM` `2610.00195`）。
- **Phase 3（已完成）**：完成短期可直接用于论文实验的四维感知评测方案（Track A），以及在《Q-3DGS》基础上升级至动态 3DGS/Avatar 的 `LiveQ-4DGS` 微调框架完整数学定义（Track B）。
- **Phase 4（已完成原型与实测）**：完成两套模块化 Python 评测原型脚本并通过合成自测与真实 GPU 渲染验证。

详细内容请直接阅读完整报告：[**`qa_exploration/3DGS_VLM_QA_Report.md`**](qa_exploration/3DGS_VLM_QA_Report.md)。

## 快速开始

### 1. 区域解耦 + 微偏移容忍 + 时序闪烁评测

```bash
# 离线合成自测（复现 PSNR 倒挂）
python qa_exploration/region_and_temporal_metrics.py --mock

# 对接 Live3DGSAvatar 渲染目录与 RGBA GT
python qa_exploration/region_and_temporal_metrics.py \
  --gt-dir /path/to/datasets/test/images \
  --pred-dirs base=/path/to/renders/repo_base syncfix=/path/to/renders/syncfix \
  --sweep-subdir sweep \
  --out qa_exploration/eval_summary.json
```

### 2. VLM（Qwen3-VL / Qwen2.5-VL）感知打分与去偏 2AFC 锦标赛

```bash
# 离线自测（验证 1-9 概率期望、Ref-Cue 有界门控、位置交换去偏、Bradley-Terry 与闭式读出校准）
python qa_exploration/vlm_qa_evaluator.py --mock

# 真实模型多维打分（支持零样本或 LoRA 权重 + 可选稀疏 Ref-Cue 参考图）
python qa_exploration/vlm_qa_evaluator.py \
  --mode score \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --lora-path /path/to/q3dgs_lora \
  --images /path/to/render_000.png /path/to/render_050.png \
  --ref-image /path/to/gt_000.png \
  --dimensions overall geometry hf_detail edge_cleanliness

# 真实模型位置去偏 2AFC 成对锦标赛 + Bradley-Terry 排序
python qa_exploration/vlm_qa_evaluator.py \
  --mode pairwise \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --methods base=/path/to/renders/repo_base syncfix=/path/to/renders/syncfix \
  --ref-dir /path/to/datasets/test/images \
  --num-frames 12
```

## 待办事项（Next Steps）

- [ ] 合入《Q-3DGS》投稿手稿 PDF 后对齐精确公式编号与基准对照表
- [ ] 在 `bala`/`biden` 全量留出集（导出渲染 alpha）上运行四维评测与 `Qwen3-VL-8B-Instruct` 真实权重去偏 2AFC 锦标赛
- [ ] 实现 `.ply` 4D 参数级可控退化生成器与 `LiveQ-4DGS` 双侧 LoRA 微调脚本
