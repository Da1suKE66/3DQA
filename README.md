# 3DQA: 3DGS / 4DGS Dynamic Avatar Perceptual Quality Assessment

面向可驱动 3D Gaussian Splatting 头像（[`Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar)）的感知评测诊断、2026 年底最新 VLM-QA / 3DGS-QA 前沿文献调研、下一代 VLM 微调框架（`Q-3DGS → LiveQ-4DGS`）设计及可运行评测原型。

## 目录结构

```text
3DQA/
├── README.md
└── qa_exploration/
    ├── 3DGS_VLM_QA_Report.md            # 完整四阶段深度调研、诊断与方法设计报告
    ├── 3DGS_VLM_QA_Brief.pdf / .md      # 图文汇报简报（8 页 PDF + 无 LaTeX Markdown，含 6 张实拍诊断图）
    ├── Root_Cause_Visual_Diagnosis.md   # 五大根因实拍可视化诊断说明
    ├── figures/                         # fig0–fig5 真实渲染对比图（PSNR 倒挂、微偏移、高频悖论、黑底致盲、侧脸与闪烁）
    ├── generate_root_cause_figures.py   # 6 张诊断对比图生成脚本
    ├── region_and_temporal_metrics.py   # 区域解耦（腐蚀前景/边缘环带/膨胀自由空间）+ 微偏移容忍 + 时序闪烁评测
    ├── run_afine_and_iqa_baselines.py   # 官方 PyIQA A-FINE (All/F/N) + DISTS + TOPIQ-Face 真机评测脚本
    ├── vlm_qa_evaluator.py              # Qwen3-VL / Qwen2.5-VL 单次前向 1-9 期望打分 + Ref-Cue + logit 对称去偏 2AFC + BT 求解器
    ├── run_qwen3vl_benchmark.py         # 真机 Qwen3-VL-8B-Instruct 一键全套基准（NR/RR + Sweep + 2AFC 锦标赛）
    ├── real_eval_results.json           # 真实 6 组 Live3DGSAvatar 渲染模型（100 帧动态段 + 49 帧 sweep）区域与时序评测输出
    ├── real_afine_iqa_results.json      # 真实 6 组渲染模型 A-FINE / DISTS / TOPIQ-Face 真机实测输出（50 帧）
    ├── real_qwen3vl_eval_results.json   # 真实 6 组渲染模型 Qwen3-VL-8B-Instruct 真机实测输出（NR/RR/Sweep/2AFC）
    ├── mock_metrics_results.json        # 合成受控自测输出（复现观感-PSNR 倒挂）
    ├── mock_vlm_results.json            # VLM 评估器离线闭环自测输出
    └── real_vlm_mock_results.json       # VLM 评估器真实渲染目录接入自测输出
```

## 当前进度

- **Phase 1（已完成）**：完成 [`CherryRH/Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar)（commit `5a20bed`）源码审计与“观感-PSNR 错位”五重根因诊断，并基于本地真实 6 组渲染模型产出 6 张实拍对比诊断图与 8 页图文汇报 PDF（[`3DGS_VLM_QA_Brief.pdf`](qa_exploration/3DGS_VLM_QA_Brief.pdf)）。
- **Phase 2（已完成）**：完成 2026.08–2026.11 核心团队文献追踪与五维横向对比，覆盖翟广涛/徐异凌团队（`3DGSV-Assessor` `2611.04498`、`3DGSI-Assessor` `2608.03279`、`H4DQA/A3gent`）、林维斯团队（`Lost in Read-out` `2611.22564`、`MUGSQA`、`Compare2Score`、`AgenticIQA`）、马柯德团队（`A-FINE`、`VisualQuality-R1`、`MDS-VQA`、`PrISM-IQA`、`LAPS`）及 3DGS 原生前沿（`GaussFlaw` `2611.02767`、`SpatialQ` `2607.26595`、`GS-PQM` `2610.00195`）。
- **Phase 3（已完成）**：完成短期可直接用于论文实验的四维感知评测方案（Track A），以及在《Q-3DGS》基础上升级至动态 3DGS/Avatar 的 `LiveQ-4DGS` 微调框架完整数学定义（Track B）。
- **Phase 4（已完成真机实测）**：在 RTX 4090 上完成 **A-FINE / DISTS / TOPIQ-Face** 与 **真机零样本 `Qwen3-VL-8B-Instruct`**（单次前向 1–9 期望打分 + Ref-Cue + 大角度 `sweep` + 交错标签 logit 空间对称去偏 2AFC 锦标赛）全套实测，四类现代感知/VLM 指标 100% 一致地纠正了传统 `PSNR(250)` 对 `repo_base` 的错误倒挂；同时修复了 PyTorch `cu128` 下 `Qwen3-VL` 视觉 `Conv3d(bf16)` 算子慢 3,000× 的回退问题（等价替换为 `F.linear`，全套 882 次前向推理仅需 102 秒）。

### 真机基准对比摘要（6 组 `Live3DGSAvatar` 模型）

| 模型（按人眼清晰度） | 传统 `PSNR(250)`↑ | A-FINE(0–100)↓ | DISTS↓ | TOPIQ-Face↑ | Qwen3-VL Ref-Cue 融合↑ | Qwen3-VL Ref-Cue 2AFC (BT)↑ |
|---|---:|---:|---:|---:|---:|---:|
| `none_real`（清晰） | 26.43 | **51.89** | **0.1697** | **0.5653** | **5.795** | **+2.81** |
| `repo_base`（清晰） | **25.03 (倒挂)** | **52.68** | **0.1741** | **0.5555** | **5.542** | **+1.97** |
| `syncfix`（清晰） | 26.05 | **53.88** | **0.1745** | **0.5481** | **5.609** | **+1.79** |
| `short_C_mgt`（模糊） | 25.65 | 60.89 | 0.2056 | 0.4812 | 5.071 | -2.02 |
| `paired_syncfix`（模糊） | 25.36 | 62.36 | 0.2077 | 0.4768 | 5.025 | -2.32 |
| `no_spill`（最糊） | 24.23 | 64.28 | 0.2101 | 0.4431 | 4.889 | -2.24 |

详细内容请直接阅读完整报告：[**`qa_exploration/3DGS_VLM_QA_Report.md`**](qa_exploration/3DGS_VLM_QA_Report.md) 或图文简报 [**`qa_exploration/3DGS_VLM_QA_Brief.pdf`**](qa_exploration/3DGS_VLM_QA_Brief.pdf)。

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

- [x] 完成本地 6 组真实渲染模型的 A-FINE / DISTS / TOPIQ-Face 与 `Qwen3-VL-8B-Instruct` 零样本 1–9 打分 + Ref-Cue + logit 对称去偏 2AFC 锦标赛实测
- [ ] 合入《Q-3DGS》投稿手稿 PDF 与 LoRA 权重后对比零样本 vs 微调读出校准效果
- [ ] 在 `bala`/`biden` 全量留出集（导出渲染 alpha）上运行四维评测与 `Qwen3-VL-8B-Instruct` 去偏 2AFC 锦标赛
- [ ] 实现 `.ply` 4D 参数级可控退化生成器与 `LiveQ-4DGS` 双侧 LoRA 微调脚本
