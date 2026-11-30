# `Live3DGSAvatar` 五大根因实拍可视化诊断：为何 PSNR/SSIM 拉不开差距（甚至倒挂），但肉眼实际有提升

基于 [`3DGS_VLM_QA_Report.md`](3DGS_VLM_QA_Report.md) 第 1.2 节定位的五大根因，直接从真实 `Live3DGSAvatar` 6 组渲染模型（`no_spill`、`paired_syncfix`、`short_C_mgt`、`repo_base`、`syncfix`、`none_real`）与 512×512 RGBA 实拍测试集及 121 帧 `sweep` 轨迹中抽取典型实测帧，生成 1 张总览图 + 5 张逐根因实证图（复现脚本：[`generate_root_cause_figures.py`](generate_root_cause_figures.py)）。

## 图集索引

| 图号 | 对应根因 | 关键实测“PSNR 倒挂/拉不开 vs 肉眼实际提升”证据 |
|---|---|---|
| [`figures/fig0_overview_psnr_paradox.png`](figures/fig0_overview_psnr_paradox.png) | **全局总览（100 帧动态段）** | `repo_base` 在 `PSNR(250)` 落后 `short_C`/`paired`，剥离 4px 边界+±2px 微偏移后反超 `+0.7~+1.1 dB`；自由空间干净度高 `6–14×`。 |
| [`figures/fig1_rc1_micro_shift_penalty.png`](figures/fig1_rc1_micro_shift_penalty.png) | **根因一：1–2 px 微偏移双边惩罚**（帧 `#00119`, `+16.4°`） | `short_C` `PSNR(250)=25.61` 看似领先 `repo_base (23.58)` `+2.03 dB`；实拍放大镜框锐度完胜，仅平移 `(-1,+2)px` 眼周 PSNR 回血 **`+1.65 dB`**（vs 糊脸 `+0.64 dB`）并反超。 |
| [`figures/fig2_rc2_hf_mse_paradox.png`](figures/fig2_rc2_hf_mse_paradox.png) | **根因二：高频细节 vs 条件均值 MSE 悖论**（帧 `#00134`, `-3.3°`） | `short_C` 拿下 **`PSNR=30.03` + `SSIM=0.911` 双第一**，但 `|∇²I|` 高频能量仅留 `40.7%`；`syncfix`/`none_real` 重建 `+36% ~ +55%` 锐利镜框高光峰谷，PSNR/SSIM 反而更低。 |
| [`figures/fig3_rc3_blackbg_mask_blindness.png`](figures/fig3_rc3_blackbg_mask_blindness.png) | **根因三：黑底合成 + 硬掩膜双重致盲**（帧 `#00114`, `+22.1°`） | 黑底看不见 `paired`/`none_real` 整圈脏光晕；白底显影下 `repo_base` 漂浮物少 **25 倍**（`0.025%` vs `0.624%`）；其 `PSNR(250)` 垫底是因为外圈 4px 软边环带独占全脸 **`41.3%`** 总 MSE，腐蚀 4px 立刻跃升 `+2.00 dB`。 |
| [`figures/fig4_rc4_frontal_skew_large_angle.png`](figures/fig4_rc4_frontal_skew_large_angle.png) | **根因四：89% 正脸偏斜掩盖大角度优势** | 450 帧测试集 **89.1% `<15°`、0 帧 `≥30°`**；`0°` 正脸外观高度接近，但 `±40°` 转头面外外溢差距拉大至 `3.51%` vs `5.66%`，全局 PSNR 对此完全失明。 |
| [`figures/fig5_rc5_temporal_flicker_blur_trap.png`](figures/fig5_rc5_temporal_flicker_blur_trap.png) | **根因五：帧间闪烁盲区 + 光流模糊作弊**（帧 `#00126–128` + `sweep`） | 传统协议时序权重=0；且糊脸把边缘梯度抹平，使其光流 `WarpL1`（`2.72–2.79`）甚至低于**实拍 GT 自身（`3.03`）**；而帧间感知 `LPIPS` 抖动证明锐利模型实际稳 **24%**（`0.0093` vs `0.0123`）。 |
