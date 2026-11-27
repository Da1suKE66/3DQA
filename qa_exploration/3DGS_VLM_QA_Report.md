# `Live3DGSAvatar` 感知评测诊断与新一代 VLM 3DGS/4DGS 质量评价（3DGS-QA）深度调研与方案报告

> **撰写日期**：2026-11-27  
> **研究对象**：[`CherryRH/Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar)（本地克隆路径：[`Live3DGSAvatar/`](https://github.com/CherryRH/Live3DGSAvatar)）与基于 VLM 微调的 3DGS/4DGS 质量评价体系  
> **配套原型代码**：[`region_and_temporal_metrics.py`](region_and_temporal_metrics.py)、[`vlm_qa_evaluator.py`](vlm_qa_evaluator.py)

> [!NOTE]
> **关于本地《Q-3DGS》PDF 的检索说明**：执行初始检索时，当前工作区 `<workspace>/3DQA` 为空目录，本机磁盘及公开 arXiv/OpenReview 亦未检出投稿手稿《*Q-3DGS: Bridging 2D Vision-Language Models to 3D Gaussian Splatting Quality Assessment via Synthetic Supervision*》的 PDF 文件。因此，本报告对《Q-3DGS》现有框架的分析严格锚定任务描述中给出的核心技术要素（Qwen3-VL-8B 骨干、1–9 数字 Token 概率期望打分、空背景/全图区域解耦伪标签、资产内 + 消除偏移的跨资产 Bradley-Terry 成对损失 + 冻结骨干 KL 正则）。待您将 PDF 放入工作区后，可立即补充论文原文中的精确公式编号、实验表数值与消融对照。

---

## 0. 执行摘要（Executive Summary）

1. **`Live3DGSAvatar`“观感更好但 PSNR 拉不开差距”的五重根因**：通过精读仓库核心源码、历史评审记录（[`REVIEW-2026-11-20.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-20.md)、[`REVIEW-2026-11-22.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-22.md)）并在本机真实 6 组模型渲染（100 帧含全部 `|yaw|≥15°` 动态转头测试段 + 49 帧连续视角 `sweep`）上实测验证，定位到传统像素级指标失效并非单一噪声，而是五重结构性错位叠加：
   - **边界掩膜主导效应与训练-评测阈值错位**：训练用 `alpha > 127`（[`sources.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/data/sources.py#L225)），评测用 `alpha > 250` 且硬置黑背景（[`render_test.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/scripts/render_test.py#L794-L800)）。实测仅将 GT 掩膜腐蚀 4 像素，各模型前景 PSNR 即跃升 **+1.17 至 +2.46 dB**；轮廓更干净的 `repo_base` 在 `PSNR(250)` 上看似落后 `none_real` **-1.40 dB**，但腐蚀前景内仅差 **0.14 dB**，自由空间漂浮物却少 **3.3 倍**！
   - **非刚性微偏移惩罚随锐度成倍放大**：实测 ±2 像素微平移补偿（`ΔAlign`）在锐度较高模型（`SharpRatio 0.63–0.67`）上高达 **+0.59 至 +0.64 dB**，是模糊基线（`no_spill`，`SharpRatio 0.55`，`ΔAlign = +0.26 dB`）的 **2.5 倍**；模型越锐利，1–2 px 跟踪/形变偏移越容易被逐像素 MSE 重罚。
   - **高频/生成式先验的感知-失真悖论**：`avatar` 配方引入盘状初始化、SyncFix 补全与反锐化掩模（`sharpen=0.35`），本质上在无观测大角度做生成式合理补全，偏离单帧条件均值，违背 PSNR 的最优估计解；同时 `sh_degree=0`（纯 DC）与静态 `scaling/opacity` 限制了高光与高频纹理（实测拉普拉斯高频能量仅恢复 GT 的 25%–38%）。
   - **黑底 Alpha 合成（$I = C + Tb$）与掩膜评测的漂浮物盲区**：黑底 $b = (0,0,0)$ 下暗色半透明薄雾贡献近零 L2 误差，且 `psnr_masked`/`ssim` 直接屏蔽掩膜外区域，完全看不到 `avatar` 在白底大角度上将 `haze` 压低 **22 倍**（`0.9%` vs `rgb` 基线 `20.5%`）的核心观感优势。
   - **测试集正脸偏斜 + 零时序指标 + 光流指标的“模糊作弊”**：留出集 90%+ 为近正脸（`bala` 中位 `|yaw|=0.9°`，`biden` 无 `≥20°` 帧）；现有 `protocol.py` 无任何时序指标；且实测揭示模糊基线的光流 Warp 误差反倒更低（`1.87` vs `2.19`），证明时序稳定性必须与锐度/VLM 感知联合评估。
2. **2026.08–2026.11 VLM-QA 与 3DGS-QA 前沿核心范式迁移**：
   - **翟广涛/徐异凌团队**：从静态多维 `3DGSI-Assessor`（`2608.03279`）演进至视频级参考灵活 `3DGSV-Assessor`（`2611.04498`，Qwen3.5-9B + LoRA + SigLIP `Ref-Cue` 有界门控 + 单次前向整体/几何/色彩三维回归），并与 `H4DQA/A3gent` 延伸至 4D 数字人。
   - **林维斯团队**：2026 年 11 月新预印本 `Lost in Read-out`（`arXiv:2611.22564`）给出关键机理解释——VLM 视觉与语言层**已编码图像质量**，零样本失效源于**最终读出层系统性高估色彩鲜艳度、低估图像锐度**，在末层 MLP 单神经元做岭回归闭式编辑即可恢复 86–100% 探针上限且零遗忘！
   - **马柯德团队**：`A-FINE`（CVPR 2025）放松“参考图完美”假设、解耦自然度与保真度；`VisualQuality-R1`（NeurIPS 2025）用 GRPO+Thurstone 强化排序解锁 CoT 推理；`MDS-VQA`（CVPR 2026 Highlight）以失败预测 + 多样性主动筛选仅 **5%** 样本即可显著提效；`LAPS`（`2609.32499`）提出锚定提示空间防遗忘。
   - **细粒度缺陷与 3D 原生感知**：`GaussFlaw`（`2611.02767`）建立 8 类 3DGS 缺陷谱系与 8 万像素级掩膜；`SpatialQ`（`2607.26595`）将 VGGT 3D 编码接入 Qwen MLLM；`GS-PQM`（`2610.00195`）实现纯参数域无渲染评价。
3. **双轨演进落地方案**：
   - **Track A（立即服务于 `Live3DGSAvatar` 论文实验）**：四维正交客观评测协议（腐蚀前景与微偏移容忍保真 + 自由空间/白底薄雾污染率 + 二阶加速度/遮挡感知光流 + 位置去偏 VLM 2AFC 成对锦标赛），已全部落地为可运行脚本。
   - **Track B（`Q-3DGS` 演进为 `LiveQ-4DGS`）**：引入 4D 原生可控退化合成 + `A-FINE` 广义参考伪标签 + `MDS-VQA` 主动 2AFC 人类偏好闭环；升级为连续驱动短视频 + 双背景条带 + `Ref-Cue` 有界门控输入；采用“闭式读出热启 → 渐进双侧 LoRA(`vis+llm`) → 区域解耦 + 去偏移 BT + KL 锚定（可选 GRPO）”三阶段微调方案。

---

## Phase 1：`Live3DGSAvatar` 代码库解剖与“观感-PSNR 错位”机理诊断

### 1.1 模型表征、驱动形变、渲染合成与损失管线梳理

通过对 [`Live3DGSAvatar`](https://github.com/CherryRH/Live3DGSAvatar) 源码的逐模块审查，其核心渲染与训练管线可精确概括如下：

| 管线环节 | 源码位置 | 实现细节与关键约束 |
|---|---|---|
| **高斯属性与初始化** | [`core/avatar.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/avatar.py#L7-L208)、[`configs/model.yaml`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/configs/model.yaml) | 高斯锚定于 FLAME UV 有效 texel（默认 `tex 256` 约 60,353 点；`avatar` 合并为统一 `tex 512` 集合并支持残差驱动 `split_unified`/`prune_unified`）。`rgb`/`base` 使用 `0.8 mm` 各向同性球；`avatar` 使用 **盘状初始化**（切向 `2.2 mm`、法向 `0.4 mm`）配合较低 `xyz_lr = 2e-4`。**仅 `sh_degree = 0`（纯 DC 颜色，无高阶球谐）**；**仅 `xyz/rotation/color` 参与 blendshape，而 `opacity` 与 `scaling` 跨表情/姿态完全静态**（[`core/avatar.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/avatar.py#L13-L14)）。 |
| **驱动形变与绑定** | [`core/deform/blend.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/deform/blend.py#L140-L179)、[`core/deform/bind.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/deform/bind.py#L221-L267)、[`core/deform/tbn.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/deform/tbn.py#L21-L91) | 129 维驱动向量经 `129 → 128 → 128 → 20` ReLU MLP 投影至 $K=20$ 个约简基权重，在切空间线性叠加后经逐面矩阵 $R = \text{TBN}[f]$ 变换至世界空间：$x_w = R x_t + \sum_i b_i v_i$，$q_w = q(R) \otimes q_t$。注意默认 `mode="reference"` 的 TBN **不正交**（$\hat{t}\cdot\hat{b} = -\cos\angle A'$），UV 剪切会耦合进 Shepperd 四分支 `matrix_to_quaternion`。 |
| **大角度头转语义** | [`tracking/pose_drive.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/tracking/pose_drive.py#L166-L199) | 采用纯蒙皮绕颈关节旋转 $v' = v + w_h(D(v-J)+J-v)$（头动肩不动），`turn(idx, 0)` 与烘焙 mesh 逐位零误差闭环。 |
| **Alpha 合成光栅化** | [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu#L385)、[`core/render/rasterizer.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/render/rasterizer.py#L84-L160) | 标准前向体积渲染合成：$I(p) = C(p) + T(p)\cdot b$，其中 $T(p) = 1 - \alpha(p)$ 为残余透过率，$b$ 为背景色。三个主配方（`rgb`/`base`/`avatar`）训练与评测均默认**纯黑背景** $b=(0,0,0)$。 |
| **损失函数与生成修复先验** | [`training/losses.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/training/losses.py)、[`training/objectives.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/training/objectives.py)、[`configs/train_avatar.yaml`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/configs/train_avatar.yaml)、[`scripts/make_repairs.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/scripts/make_repairs.py) | 统一主损失为 `L1 + 0.1·SSIM`（`lpips_weight=0.0` 默认关闭；`mask_weight=1.0` 监督背景）。`base`/`avatar` 叠加 `alpha=0.2`（拉向 GT 前景 mask）与新视角 `nv_spill=0.05`（在 FLAME 表面膨胀 12px 之外惩罚 $\alpha \in (0.05, 0.6)$ 的半透明薄雾带）。`avatar` 每批混入 2 张（退火后 1 张）**SyncFix 修复图**（由 `base` 渲染至 ±大角度灰底 → SyncFix 生成修复 → 灰底键控抠图 + 边界收缩 + `sharpen=0.35` 反锐化 + 最大孔洞 3000px / 轮廓外幻觉 1000px 截断）。 |
| **现有评测与早停协议** | [`core/metrics.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/core/metrics.py)、[`evaluation/protocol.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/evaluation/protocol.py)、[`scripts/render_test.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/scripts/render_test.py#L376-L438) | 末尾 30% 为留出集，按组合分 `PSNR + 50·SSIM + 50·(1−LPIPS)` 选 `model_best`（best-of-N on test）。GT 读入时以 `alpha > 250` 裁出前景 mask 并强制 `rgb[~mask] = bg`；PSNR 仅统计 `mask_250` 内；SSIM 将 mask 外置 0 并腐蚀 2px；LPIPS 使用全图 AlexNet（而训练可选 LPIPS 为掩膜 VGG）；另附无 GT 的 `±45°` 代理指标（`coverage/hole/outside/haze/sharp/area`），**无任何帧间时序指标**。 |

---

### 1.2 “观感明显更优，但 PSNR/SSIM 拉不开差距”的五大根因诊断

结合代码逻辑、[`REVIEW-2026-11-22.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-22.md) 记录的 `bala`/`biden` 结果，以及我们对本机 `capture-3d` 真实渲染图（`profile.png`、`comparison.jpg` 及 450 帧序列）的抽样目视与量化分析，五个失效根源精确对应如下：

#### 根因一：非刚性驱动/跟踪微偏移对高频细节的“双边惩罚”效应
在单目视频驱动（RDF / MediaPipe）中，头部快速转动、眨眼、说话以及眼镜框/发丝等非刚性区域不可避免存在 **1–2 像素级的投影微偏移**（且静态 `scaling/opacity` 与 $K=20$ 线性基无法完全吸收剧烈非线性局部形变）。
假设某高频边缘（例如 `profile.png` 眼周放大图中宽 1–2 px、对比度 $\Delta I \approx 120$ 的细金属镜框或睫毛）在渲染图中产生仅 1–2 像素位移：
- **锐利清晰模型**：在原位置缺边、新位置多边，产生“双倍误差带”，局部 MSE 飙升、PSNR 暴跌 **4–10 dB**；
- **过平滑模糊基线**：将边缘涂抹成低对比度灰带，反而降低了逐像素平方误差期望。

我们在真实 `Live3DGSAvatar` 100 帧动态转头段上实测了 `±2 px` 局部平移容忍 PSNR 增益 $\Delta\text{Align} = \text{PSNR}_{\text{shift}\pm 2} - \text{PSNR}_{\text{fg}}$（详见 Phase 4 表）：**高锐度模型（`SharpRatio 0.63–0.67`）的 $\Delta\text{Align}$ 达到 `+0.59 ~ +0.64 dB`，是低锐度模型（`no_spill`，`SharpRatio 0.55`，`ΔAlign = +0.26 dB`）的 2.5 倍**！这从数据上铁证了“模型越锐利，逐像素对齐噪声对 PSNR 的惩罚越重”。

#### 根因二：高频细节/生成式先验与平滑基线之间的 MSE 悖论（Perception-Distortion Tradeoff）
根据 Blau & Michaeli (CVPR 2018) 的感知-失真权衡理论，最小化像素 L2/L1 损失会促使渲染器输出条件后验均值 $\mathbb{E}[I_{\text{GT}} \mid \text{pose}]$（天然模糊）。而在 `Live3DGSAvatar` 中：
1. `avatar` 引入了 **SyncFix 修复图 + `sharpen=0.35` 锐化**，且在大角度（`bala ±90°`、`biden ±80°`）上已属于**合理生成补全（plausible completion）**而非与未知真值逐像素一致的观测；
2. 即使在留出测试集内，真实人脸的发丝、牙齿边缘、眼镜鼻托高光也带有视角相关随机高频，而 `Live3DGSAvatar` 的 `sh_degree=0`（无视角相关高阶 SH）只能靠 `color_b` 低秩基近似高光，进一步制造逐像素亮度残差。
3. 实测 6 组真实模型的高频拉普拉斯能量保持率（`HF-LapRatio`）仅为 GT 的 **25.3%–38.0%**，梯度锐度保持率仅 **54.4%–66.6%**——只要一味追求 PSNR，优化器就会偏向牺牲锐度换取均值平滑。

#### 根因三：黑底 Alpha 合成（$I = C + Tb$）与硬掩膜评测对自由空间漂浮物/薄雾的“双重致盲”
这是 `Live3DGSAvatar` 中**最具杀伤力的工程与评测盲区**：
1. **黑底隐身效应**：由 [`forward.cu:385`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu#L385) 可知 $I(p) = C(p) + (1-\alpha(p))b$。当背景为黑 $b=(0,0,0)$ 时，$I(p) = C(p)$，与残余透过率 $T(p)=1-\alpha(p)$ **解耦**！轮廓外大量半透明暗色薄雾（$\alpha \in (0.05, 0.6)$、暗色发丝残影或低不透明度针状高斯）在黑底上呈现近黑色，对黑底全图 PSNR/SSIM 几乎不产生惩罚；但一旦在视频通话真实场景或白底 $b=(1,1,1)$ 上合成，立刻显现为刺眼的灰黑“脏光晕”！
2. **硬掩膜屏蔽与阈值不一致**：[`sources.py:225`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/data/sources.py#L225) 训练使用 `alpha > 127`（保留半透明发丝），而 [`render_test.py:794-800`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/scripts/render_test.py#L794-L800) 评测改用 `alpha > 250` 并执行硬截断 `rgb[~mask] = bg`！结果有二：
   - 轮廓外自由空间的漂浮物与半透明外溢被 `psnr_masked` 与腐蚀 `ssim` **100% 屏蔽**；在 `bala +45°` 上，`avatar` 的白底薄雾 `haze` 仅为 **`0.9%`**，比 `rgb` 基线（**`20.5%`**）干净 **22 倍**（[`REVIEW-2026-11-22.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-22.md#L80-L83)），但 `biden` 留出集上 `rgb` 的 `mask PSNR` 反而以 `30.31` 击败 `avatar` 的 `29.87 dB`（+0.44 dB）！
   - 反过来，GT 软边界处 `127 < alpha <= 250` 的 2–4 像素环带在训练与评测口径错位，导致 `PSNR(250)` 被边界 4px 误差主导：实测仅将掩膜向内腐蚀 4px，`repo_base` PSNR 即暴涨 **+2.43 dB**（从 `25.03` 升至 `27.46 dB`），瞬间抹平其与 `none_real` 表面上 `-1.40 dB` 的虚假差距！

#### 根因四：留出集严重正脸偏斜 + 选模型偏差掩盖大角度优势
- 留出集视角高度集中在近正脸：`bala` 留出集中位 `|yaw| = 0.9°`（仅 77/1198 帧 `≥30°`），`biden` 留出集 **0 帧 `≥20°`**，`capture-3d` 留出集仅 49/450 帧 `≥15°`（最大 `22.1°`）。全局平均 PSNR 被 90% 的正脸帧淹没，完全无法体现 `avatar` 在侧脸（`±30°~±60°`）上几何完整、轮廓干净的主观优势。
- 现有协议在留出集上做 `best-of-N` 选模，已证实给不同模型注入 `+0.23 ~ +0.80 dB` 的不对称乐观偏差（[`REVIEW-2026-11-22.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-22.md#L99-L118)），而评测报告中的全图 AlexNet LPIPS 又与训练期掩膜 VGG LPIPS 存在口径割裂。

#### 根因五：连续驱动与相机轨迹下的帧间闪烁盲区与“光流模糊陷阱”
- `Live3DGSAvatar` 在实时驱动中有三大潜在闪烁源：(1) 大角度头转时各向异性盘状/针状高斯的逐 tile 深度排序翻转（popping）；(2) ReLU `weight_module` 对单目跟踪噪声的非平滑放大；(3) 非正交 TBN 矩阵经 `matrix_to_quaternion` 的四分支边界跳变。
- 然而 [`evaluation/protocol.py`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/src/live3dgsavatar/evaluation/protocol.py) 完全逐帧独立计算，**时序一致性权重为零**。更需警惕的是，我们在 Phase 4 实测中发现：单纯用光流扭曲误差（`WarpL1` / `SweepWarp`）也会陷入**模糊陷阱**——过度模糊的模型因空间梯度弱，光流扭曲 L1 反而比锐利模型更低（`1.87` vs `2.19`），因此必须用二阶加速度闪烁（`tAccel`）、帧间 LPIPS 抖动与视频级 VLM 评测共同约束。

---

## Phase 2：近三个月（2026.08–2026.11）核心团队文献精读与五维对比

围绕 VLM 视觉质量评价与 3DGS/4DGS-QA，我们系统追踪了 **2026 年 7 月至 11 月** 的最新 arXiv 预印本及关键前置代表作，梳理出三大领军团队与一条细粒度 3D 原生诊断主线的技术演进图谱：

```mermaid
flowchart LR
    subgraph Zhai["翟广涛 / 徐异凌团队 (SJTU)"]
        Z1["3DGSI-Assessor<br/>(2608.03279, 2026.08)<br/>层级特征+三维单次回归"] --> Z2["3DGSV-Assessor & 3DGS-VBench+<br/>(2611.04498, 2026.11)<br/>Qwen3.5-9B+Ref-Cue有界门控"]
        Z3["H4DQA & A3gent<br/>(IPM 2026)<br/>4D数字人多模态Agent"]
    end

    subgraph Lin["林维斯团队 (NTU)"]
        L1["Compare2Score<br/>(mPLUG-Owl2+锚点MAP)"] --> L2["MUGSQA<br/>(ICASSP 2026 Oral)<br/>多源不确定性3DGS基准"]
        L3["AgenticIQA<br/>(多智能体工具调用)"] --> L4["Lost in Read-out<br/>(2611.22564, 2026.11.17)<br/>读出层锐度低估+闭式单神经元编辑"]
    end

    subgraph Ma["马柯德团队 (CityU HK)"]
        M1["A-FINE (CVPR 2025)<br/>放松完美参考假设:自然度×保真度"] --> M2["VisualQuality-R1 (NeurIPS 2025)<br/>Qwen2.5-VL+GRPO+Thurstone"]
        M2 --> M3["MDS-VQA (CVPR 2026 Highlight)<br/>失败预测+多样性5%主动选样"]
        M3 --> M4["PrISM-IQA (2606.31626)<br/>& LAPS (2609.32499)"]
    end

    subgraph Frontier["3DGS/4DGS 原生前沿 (2026.07–11)"]
        F1["SpatialQ (2607.26595)<br/>VGGT 3D编码+Qwen推理"]
        F2["GS-PQM (2610.00195)<br/>纯参数域无渲染SVR"]
        F3["GaussFlaw & GeoCritic<br/>(2611.02767, 2026.11)<br/>8类缺陷80K掩膜反哺优化"]
    end
```

### 2.1 翟广涛 / 徐异凌团队（上海交通大学）

1. **`3DGSV-Assessor & 3DGS-VBench+`**（Yuke Xing, William Gordon, Jiarui Wang, Yujie Zhang, Guangtao Zhai, Yiling Xu，[`arXiv:2611.04498`](https://arxiv.org/abs/2611.04498)，2026 年 11 月）
   - **核心定位**：针对压缩 3DGS 的多维主观视频基准与参考灵活（Reference-Flexible）大视觉语言评价器。
   - **基准**：`3DGS-VBench+` 覆盖 11 个真实 + 22 个合成场景 × 6 类压缩算法，共 3,036 个 3DGS 重建视频与 9,108 个 MOS（分别标注**整体 Overall、几何 Geometry、色彩 Color**）。
   - **架构与三阶段训练**：
     - **Stage 1（无参考多维回归）**：以 **Qwen3.5-9B** 为视觉-语言骨干并施加 **LoRA**，在单次前向中同时生成评价文本并提取三个维度对应的隐藏状态拼接向量 $u = [h_o \parallel h_g \parallel h_c]$，经独立回归头 $\phi_d(u)$ 输出三维连续 MOS；联合优化自回归交叉熵 $\mathcal{L}_{ce}$ 与 MOS 回归损失 $\mathcal{L}_{reg}$。
     - **Stage 2（稀疏参考线索 `Ref-Cue` 对齐）**：针对真实场景缺乏沿任意相机轨迹像素对齐 GT 视频的痛点，用 **SigLIP** 视觉编码器提取**稀疏训练参考视角**的场景锚点特征与渲染轨迹特征，用场景内间隔排序损失 $\mathcal{L}_{rank}$（intra-scene margin-ranking loss）对齐参考相似度与质量序。
     - **Stage 3（有界门控融合，Reference-Flexible）**：冻结主干回归器，通过**有界门控（Bounded Gate）**将 `Ref-Cue` 融合为残差修正项——有稀疏参考视角时平滑切换为 **RR（缩减参考）** 提升精度，无参考时零退化回退至 **NR（无参考）**。
   - **对 `Live3DGSAvatar` 的启示**：`Live3DGSAvatar` 在 ±45°/±60° 大角度渲染时**恰好没有同视角 GT，但永远拥有训练集的 1–3 张正脸/微侧脸真实参考帧**！`Ref-Cue` + 有界门控设计堪称天作之合。

2. **`3DGSI-Assessor & 3DGS-IEval-15K+`**（Yuke Xing, Jiarui Wang, William Gordon, Zhu Li, Guangtao Zhai, Yiling Xu，[`arXiv:2608.03279`](https://arxiv.org/abs/2608.03279)，2026 年 8 月）
   - 构建 15,200 图 / 45,600 MOS 的三维单帧 3DGS IQA 数据集 `3DGS-IEval-15K+`。
   - **层级视觉特征编码**：指出纯通用 ViT 难以区分几何漂浮/散射与色彩失真，引入双支 **局部维度特定特征提取模块（LDS-FEM）**（由分别在几何/色彩 MOS 上预训练的 ResNet50 提取多尺度局部特征），与 LMM 全局语义融合，经两阶段 LoRA 微调后以 $\mathcal{L}_{ce} + \mathcal{L}_{reg}$ 单次前向联合输出三维分数。

3. **`H4DQA & A3gent`**（Yingjie Zhou, Zicheng Zhang, ..., Xiongkuo Min, Guangtao Zhai，*Information Processing & Management* Vol. 63(7), 2026）
   - 专门面向 **4D 数字人（4DDH）**，包含 3,220 个样本（`THQA-H4D` 2,000 个 Talking Head + `AHQA-H4D` 1,210 个 Animated Human），覆盖建模、运动驱动与传输 QoE 退化。
   - `A3gent` 将标准多视角投影视觉特征、说话人音素/唇形同步特征以及姿态几何特征注入 MLLM Agent 进行全合一打分，证明**动态 Avatar QA 必须显式融合外观 + 驱动姿态/唇形一致性**。

---

### 2.2 林维斯团队（南洋理工大学 NTU）

1. **`Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit`**（Zhuangzi Li, Shilv Cai, Jian Jin, Zhiyi Pan, Haihong Xiao, Weisi Lin，[`arXiv:2611.22564`](https://arxiv.org/abs/2611.22564)，**2026 年 11 月 17 日**）
   - **核心机理突破**：回答了一个困扰 VLM-QA 领域的根本问题——*“零样本 VLM 在 IQA 上表现平庸，究竟是**没看见**质量，还是**说不出来**？”*
   - 通过跨 5 个主流 VLM 的逐层线性探针（layer-wise linear probing），作者发现**图像质量信息从视觉编码器中间块一直到语言模型最后一层隐藏态都高度线性可解**；质量损失几乎全部发生在**最终的 Read-out 读出层**！
   - **极其关键的归因发现**：相较于人类主观感知，所有被测 VLM 的读出层都存在系统性偏差——**过度奖励色彩鲜艳度（over-reward colorfulness），却严重低估图像锐度（under-reward sharpness）**！
   - **闭式单神经元编辑**：无需会破坏通用推理能力的全量/无约束微调（如 Q-Align 易导致泛化坍塌），只需在少量提示上对 LLM 最后一层 MLP 的**单个神经元**做岭回归闭式权重编辑，即可恢复无约束外部线性探针 **86%–100%** 的性能差距，同时完全保留通用感知问答能力。
   - **对我们的直接指导意义**：这解释了为何未经微调的零样本 VLM 往往难以拉开发丝/镜框锐利的 `Live3DGSAvatar` 与平滑基线的分差；同时提示我们在《Q-3DGS》微调前可先做**闭式读出校准热启**，并明确了冻结骨干 KL 正则的深层合理性！

2. **`MUGSQA`**（Tianang Chen, Jian Jin, Shilv Cai, Zhuangzi Li, Weisi Lin，[`arXiv:2511.06830`](https://arxiv.org/abs/2511.06830)，ICASSP 2026 Oral）
   - 聚焦 3DGS 重建过程中的**多源数据不确定性**（输入视角数量、分辨率、观察距离、初始 SfM 点云精度），建立 2,414 个 3DGS 模型的多距离主观评测基准，模拟人类由远及近审视 3D 资产的行为；揭示传统 2D 指标在视角稀疏与距离变化下的剧烈失效。

3. **`Compare2Score`**（Hanwei Zhu, Haoning Wu, ..., Guangtao Zhai, Weisi Lin, Shiqi Wang）与 **`AgenticIQA`**（2025/2026）及 **`GT-PCQA` / `GMC`**（2026.03 / 2026.07）
   - `Compare2Score` 基于 mPLUG-Owl2，放弃直接让 LMM 吐绝对分，改为与多档锚点图进行**软成对比较**生成偏好概率矩阵，再经最大后验（MAP）推断连续质量分——这与《Q-3DGS》的跨资产成对排序在思想上高度共振。
   - `AgenticIQA` 将 IQA 重构为 Planner–Executor–Summarizer 多智能体协作调用传统工具与 VLM；`GMC`（2026.07）证明全局 PLCC/SRCC 会掩盖高质量区间（如 SOTA Avatar 对比）的局部排序失效。

---

### 2.3 马柯德团队（香港城市大学 CityU HK）

1. **`A-FINE: Toward Generalized Image Quality Assessment`**（Du Chen, Tianhe Wu, Kede Ma, Lei Zhang，[`arXiv:2503.11221`](https://arxiv.org/abs/2503.11221)，CVPR 2025）
   - **直击 `Live3DGSAvatar` 痛点的理论基石**：传统 FR-IQA（PSNR/SSIM/LPIPS/DISTS）隐含“参考图绝对完美”假设，导致凡是引入生成式增强或高频细节的重建图一旦略微偏离像素参考即被重罚。
   - **数学解耦**：独立估计保真度 $\mathcal{F}(\text{ref}, \text{dis})$ 与自然度 $\mathcal{N}(\cdot)$，通过相对自然度门控系数动态融合：
     $$\lambda = \exp\!\big(k\,(\mathcal{N}(\text{ref}) - \mathcal{N}(\text{dis}))\big), \qquad k > 0$$
     当参考图远优于待测图时平滑退化为传统 FR-IQA；当待测图更清晰自然或参考图有瑕疵/轻微错位时自动提高自然度权重。配合 18 万张扩散增强偏好库 **DiffIQA**，证明该范式可公正评价生成式增强模型。

2. **`VisualQuality-R1`**（Tianhe Wu, Jian Zou, Jie Liang, Lei Zhang, Kede Ma，[`arXiv:2505.14460`](https://arxiv.org/abs/2505.14460)，NeurIPS 2025 Spotlight）
   - 基于 **Qwen2.5-VL**，将 NR-IQA 建模为**推理驱动的强化学习排序（RL2R）**：采用 **GRPO（Group Relative Policy Optimization）** 结合 **Thurstone 连续保真度偏好奖励**，无需手工对齐不同数据集的 MOS 量纲即可跨库联合训练，并输出可解释的 CoT 视觉缺陷诊断文本 + 稳定数值打分。

3. **`MDS-VQA`**（Jian Zou, Xiaoyu Xu, Zhihua Wang, ..., Kede Ma，CVPR 2026 Highlight）与 **`PrISM-IQA`**（`arXiv:2606.31626`, 2026.06）与 **`LAPS`**（`arXiv:2609.32499`, 2026.09）
   - `MDS-VQA` 引入排序目标训练的**失败预测器 + 深层视频内容多样性贪心选样**，仅标注目标域 **5%** 高价值难例微调即可大幅拉升 SRCC 与 gMAD 对抗鲁棒性——对解决 3DGS Avatar 人类偏好标注昂贵问题极为关键。
   - `PrISM-IQA` 将单一总分重构为**多缺陷有序严重度诊断**（服务于真实 ISP/渲染管线调参反馈）；`LAPS`（2026.09）提出基于可学习 Bézier 控制点的**锚定提示空间**实现大模型持续领域适应且避免灾难性遗忘。

---

### 2.4 其他 2026.07–2026.11 3DGS / 4DGS / Avatar QA 前沿

1. **`GaussFlaw & GeoCritic`**（Shaocheng Shen, Zihan Zheng, Kejin Li, Lu Liu, Xiaoyun Zhang, Qiang Hu, Wenjun Zhang，SJTU，[`arXiv:2611.02767`](https://arxiv.org/abs/2611.02767)，**2026 年 11 月**）
   - 首个大规模细粒度 3DGS 缺陷诊断库 **GaussFlaw-80K**（14,289 张渲染图、80,049 个像素级缺陷掩膜），系统确立了三大类共 **8 种 3DGS 原生缺陷谱系**：
     - *几何/拓扑类*：`Floater`（漂浮物）、`Needle Stretch`（针状拉伸）、`Structure Missing`（结构缺失/孔洞）；
     - *透明度/混合类*：`Transparent Haze`（半透明薄雾）、`Ghosting`（重影）；
     - *纹理/光度类*：`Over-smooth`（过度平滑）、`High-frequency Blur`（高频模糊）、`Specular Collapse`（高光崩塌）。
   - 提出几何引导多任务模型 **GeoCritic**（融合 RGB 外观与深度几何线索定位并分类缺陷），并直接反馈指导高斯加密、属性修正与离群点剪枝——**这 8 类缺陷几乎逐条对应 `Live3DGSAvatar` 的所有故障模式**！

2. **`SpatialQ`**（Jingxuan Su, Shenglin Wang, Tiesong Zhao, Ge Li, Wei Gao，北京大学深圳研究生院/鹏城实验室/福州大学，[`arXiv:2607.26595`](https://arxiv.org/abs/2607.26595)，2026 年 7 月）
   - 针对 2D IQA 丢失跨视角几何一致性、通用 MLLM 回归不稳定的痛点，采用 **VGGT 3D 感知编码器 + 专用质量头** 聚合多视角一致性与几何表征，并联合输入原始多视角 RGB、深度图、点云渲染与相机位姿至 **Qwen MLLM** 执行有据可依的（grounded）多模态退化推理与分数精修。

3. **`GS-PQM`**（Pedro Martin, António Rodrigues, João Ascenso, Maria Paula Queluz，[`arXiv:2610.00195`](https://arxiv.org/abs/2610.00195)，2026 年 10 月）
   - **纯参数域无渲染全参考指标**：无需选择相机轨迹和光栅化，直接基于高斯原语自适应邻域计算对称参数畸变特征并用 SVR 映射人类 MOS，证明了**高斯原语几何/属性统计**可作为渲染域 VLM 的强互补信号。

4. **3DGS/4DGS 综述与动态场景基准**
   - `Quality Assessment of 3D Gaussian Splatting: Distortions, Benchmarks, and Open Challenges`（[`arXiv:2609.23027`](https://arxiv.org/abs/2609.23027)，2026 年 9 月）系统总结了从“2D 渲染代理”向“3D/4D 原生退化 + 轨迹/交互感知”演进的挑战；`3DGS-QA`（AAAI 2026）与 `R4D-Bench-QA`（`arXiv:2610.30326`，2026.10）、`DyGSBench` 进一步覆盖了动态 4DGS 中的短寿命高斯闪烁、时序冗余与动态前景掩膜评估。

---

### 2.5 五维核心方法横向对比总表

| 方法 / 论文 | 时间 / 团队 | 1. 骨干选择 | 2. 视觉特征提取（单帧/多视角/轨迹） | 3. 分数读出方式 | 4. 监督信号构造 | 5. 核心损失函数 |
|---|---|---|---|---|---|---|
| **Q-3DGS（您现有框架）** | 2026 投稿 | **Qwen3-VL-8B**（LLM LoRA，冻结骨干作 KL 锚） | 静态多视角（如 8 视角分别前向求均值） | **单次前向 1–9 数字 Token 概率期望** $\sum_{k=1}^9 k P(t_k)$ | **无人工 MOS 的合成退化伪标签**（空背景 + 全图区域解耦） | 资产内 BT + **去偏移跨资产 BT** + 冻结骨干 KL 正则 |
| **3DGSV-Assessor** (`2611.04498`) | 2026.11 翟广涛/徐异凌 | **Qwen3.5-9B** (LoRA) + **SigLIP** (`Ref-Cue`) | **连续渲染视频轨迹** + 可选稀疏训练参考视角 | 单次前向文本 + 隐藏态拼接 $u=[h_o\|h_g\|h_c]$ 经多维回归头 $\phi_d(u)$ + **有界门控 RR 融合** | `3DGS-VBench+` 人工三维 MOS（9,108 MOS） | $\mathcal{L}_{ce} + \mathcal{L}_{reg} + \mathcal{L}_{rank}$（场景内参考间隔排序） |
| **3DGSI-Assessor** (`2608.03279`) | 2026.08 翟广涛/徐异凌 | LMM (Qwen 系 LoRA) + 双 **ResNet50** (`LDS-FEM`) | 单视角层级特征（全局语义 + 几何/色彩局部多尺度特征） | 单次前向多维隐藏态线性回归头（Overall / Geom / Color） | `3DGS-IEval-15K+` 人工三维 MOS（45,600 MOS） | 两阶段 $\mathcal{L}_{ce} + \mathcal{L}_{reg}$ |
| **Lost in Read-out** (`2611.22564`) | 2026.11 林维斯 | 5 类主流 VLM（零样本骨干完全冻结） | 单帧默认 ViT 视觉编码（不改视觉权重） | 末层 MLP **单神经元闭式岭回归编辑**，矫正读出层色彩/锐度偏置 | 极少量标注提示上的岭回归校准 | 闭式 $L_2$ 岭回归（零反向传播、无遗忘） |
| **Compare2Score** | 2024–25 林维斯/翟广涛 | **mPLUG-Owl2** | 单帧与多档锚点图像组成图像对输入 | 成对软偏好概率矩阵 $\to$ **MAP 最大后验连续分** | 跨库相对质量比较指令微调 | 比较指令交叉熵 + 软概率校准 |
| **A-FINE** (`2503.11221`) | CVPR 2025 马柯德 | CLIP / DISTS 风格双分支视觉编码 | 参考图 + 待测图成对双流特征 | 解耦自然度 $\mathcal{N}$ 与保真度 $\mathcal{F}$ 经指数门控 $\lambda(\Delta\mathcal{N})$ 融合 | `DiffIQA` 180K 扩散增强人类三元偏好（优/平/劣） | 保真度排序 + 自然度排序 + 广义偏好融合损失 |
| **VisualQuality-R1** (`2505.14460`) | NeurIPS 2025 马柯德 | **Qwen2.5-VL** | 单帧视觉输入 | **CoT 缺陷推理解释 + 显式数值分数** | 多库 MOS（免量纲重标定的相对序） | **RL2R（GRPO 强化学习 + Thurstone 连续保真度奖励）** |
| **MDS-VQA** | CVPR 2026 马柯德 | 通用 VQA 骨干 + 失败预测器 | 视频时空特征 + 语义多样性度量 | 连续质量回归 | **主动选样 5% 高难+高多样样本**人工标注 | 失败排序损失 + 目标域微调损失 |
| **SpatialQ** (`2607.26595`) | 2026.07 PKU/鹏城 | **VGGT** 3D 编码器 + **Qwen MLLM** | 多视角 RGB + 深度图 + 点云渲染 + 相机位姿 | 3D 质量头初估 + MLLM 证据推理精修 | 3DGS 场景多维 MOS 与结构退化诊断指令 | 3D 质量回归 + MLLM 推理精修交叉熵 |
| **GaussFlaw / GeoCritic** (`2611.02767`) | 2026.11 SJTU | RGB + Depth 几何引导多任务网络 | 单视角 RGB + 渲染深度（像素级空间定位） | **像素级 8 类缺陷掩膜 + 类别概率**（可聚合为缺陷面积/严重度） | `GaussFlaw-80K` 80,049 人工精标缺陷区域 | 分割（Dice/BCE）+ 8 类细粒度缺陷分类 |
| **GS-PQM** (`2610.00195`) | 2026.10 IST/IT | 非 VLM（参数域统计 + SVR） | **无渲染纯 3D 高斯参数**（对称自适应邻域） | SVR 连续分数回归 | 压缩 3DGS 人工 MOS | $\epsilon$-SVR 回归损失 |

**核心横向洞察**：
1. **读出层范式收敛**：纯文本自回归吐分方差大且存在锐度低估（`Lost in Read-out`）；当前 SOTA 收敛为三种稳定路径——(a)《Q-3DGS》的**单次前向 1–9 概率期望**（快、连续、零额外参数、自带熵不确定性）；(b) `3DGSI/3DGSV-Assessor` 的**隐藏态拼接 + 多维回归头**（天然解耦整体/几何/色彩）；(c) `VisualQuality-R1` 的 **GRPO CoT 强化排序**（强解释性但推理延迟高 10–30×）。
2. **参考灵活是 3DGS Avatar 的刚需**：全参考像素指标（PSNR/SSIM）在微偏移与生成先验下崩溃，纯无参考模型（NR）又无法检查“是否像本人（身份漂移）”；因此 **`3DGSV-Assessor` 的稀疏 `Ref-Cue` 有界门控 + `A-FINE` 的自然度/保真度解耦** 构成评价 `Live3DGSAvatar` 的最佳理论组合。
3. **无人工 MOS 的合成监督天花板在于伪标签本身**：《Q-3DGS》用合成退化 + 区域解耦避免了昂贵的大规模 MOS 标注，但如果伪标签仍由像素级 PSNR/LPIPS 算得，面对带有 SyncFix 高频先验的 `Live3DGSAvatar` 就会把“旧指标偏见”蒸馏进 VLM！必须转向**可控原生退化单调序 + `A-FINE` 广义参考 + `MDS-VQA` 式极小样本（5%）主动 2AFC 人类偏好对齐**。

---

## Phase 3：面向 3DGS / `Live3DGSAvatar` 的 VLM-QA 方案设计

### 3.1 Track A（短期直接可用）：服务于 `Live3DGSAvatar` 论文投稿的四维感知评测协议

为在论文实验中公正、有说服力且经得起审稿人检验地呈现 `Live3DGSAvatar` 的主观观感优势（同时彻底修补 [`REVIEW-2026-11-22.md`](https://github.com/CherryRH/Live3DGSAvatar/blob/5a20bed/docs/Reviews/REVIEW-2026-11-22.md) 指出的口径漏洞），建议采用以下**四维正交评测矩阵**替代“单表正脸 PSNR/SSIM”：

| 评测维度 | 核心指标 | 物理/感知含义 | 如何直接破除 PSNR 错位 |
|---|---|---|---|
| **D1. 腐蚀前景与微偏移容忍保真** | `FG-LPIPS`（腐蚀 4px 掩膜内）、`Shift-PSNR (±2px)` 与 `ΔAlign`、`SharpRatio` / `HF-LapRatio`、`A-FINE`（如安装 `pyiqa`/官方权重） | 剥离 `alpha∈(127,250)` 边界噪声；分离“跟踪微偏移误差”与“真实外观失真”；定量暴露过平滑基线的高频坍塌 | 防止模糊基线靠条件均值偷高 PSNR，揭示高锐度模型的真实表征能力 |
| **D2. 三区空间解耦与双背景漂浮物污染率** | `FreeContam%`（膨胀 6px 外自由空间污染像素占比）、`White-Bg Haze%`（显式 $I=C+(1-\alpha)\cdot\mathbf{1}$ 合成）、`CollarHaze%`（边界环带薄雾） | 精准量化黑底下不可见、白底/真实视频通话背景下极刺眼的半透明薄雾与外溢漂浮物 | 直接把 `avatar` 的 22× 轮廓干净度优势（`0.9%` vs `20.5%`）显性化 |
| **D3. 动态驱动与大角度轨迹稳定性** | 留出集 `tAccel↓`（二阶加速度闪烁）+ 遮挡感知 `E_warp↓`；无 GT 大角度 `±45°/±60°` 分桶 `sweep` 轨迹 `SweepAccel↓` + `SweepLPIPS↓` + `ArcFace id_cos↑` | 量化高斯排序翻转闪烁与大角度几何/身份保持（**明确将 `E_warp` 与 `SharpRatio` 并列汇报**，堵死“靠模糊压低光流误差”的假象） | 解决留出集 90% 正脸偏斜与大角度无 GT 无法评价的痛点 |
| **D4. VLM 感知评价与去偏成对锦标赛** | 1) `Q-3DGS` 1–9 期望分（NR + 稀疏正脸 `Ref-Cue` RR）；2) **位置交换去偏 2AFC Pairwise Judge** + **Bradley-Terry 排序分**；3) 按 `\|yaw\|` 分桶（`<10°`, `10–30°`, `≥30°`）汇报 | 直接逼近人类在真实视频通话中的整体观感与细节偏好；正反序平均彻底消除 VLM 首位置偏置 | 对无 GT 的 `±45°/±60°` 大角度渲染给出与人类高度一致的定量排名 |

**投稿级实验纪律补充（对应 `REVIEW-2026-11-22`）**：
1. 统一训练与评测掩膜口径（报告同时给 `alpha>250` 传统列与 `FG-Eroded (4px)` 清洗列）；
2. 补齐固定步数末段 checkpoint（如固定 7,000 步）与 `avatar_norep`（仅关 SyncFix 修复图）单变量消融，彻底排除 `best-of-N on test` 的 `+0.7–0.8 dB` 选择偏差质疑；
3. 若使用零样本 `Qwen3-VL-8B-Instruct` 做 Pairwise Judge，建议先在 30–50 帧小验证集上启用 `ClosedFormReadoutCalibrator`（见 [`vlm_qa_evaluator.py`](vlm_qa_evaluator.py)）验证无“低估锐度”偏置。

---

### 3.2 Track B（中长期方法创新）：`Q-3DGS → LiveQ-4DGS` 新一代动态 3DGS/Avatar VLM-QA 微调方案

针对《Q-3DGS》面向静态 3DGS 物体设计的局限性（静态 8 视角平均、PSNR/SSIM/LPIPS 伪标签对生成式高频不友好、纯 LLM LoRA 对 3DGS 细微几何纹理退化敏感度受限），我们设计面向动态 3DGS / 可驱动 Avatar 的下一代微调框架 **`LiveQ-4DGS`**。

```mermaid
flowchart TD
    subgraph Data["Stage 1: 4D原生退化合成 + 混合弱/主动监督"]
        P["真实3DGS/Avatar资产 (.ply + 驱动序列)"] --> D1["8+1类4D原生可控退化<br/>(过平滑/针状拉伸/离面漂浮/半透明薄雾/<br/>孔洞/SH色偏/帧间闪烁/视角不一致)"]
        D1 --> R["双背景轨迹渲染<br/>(连续8-12帧 + 自由空间白底诊断条带)"]
        R --> L1["可控退化单调强序对 (免PSNR偏置)"]
        R --> L2["A-FINE 广义参考软分<br/>(保护合理高频与微偏移)"]
        R --> L3["MDS-VQA 主动选样 2AFC<br/>(仅200-500对高熵/高分歧人类标注)"]
    end

    subgraph Model["Stage 2: 参考灵活时空 VLM 架构 (Qwen3-VL-8B)"]
        R --> V["Qwen3-VL ViT<br/>+ 深层 LoRA(vis, r=8)"]
        REF["可选稀疏实拍 Ref-Cue (1-3帧)"] --> SIG["冻结 SigLIP 场景/身份锚点"]
        V --> LLM["Qwen3-VL LLM<br/>+ LoRA(llm, r=16)<br/>(3D MRoPE时空交互)"]
        LLM --> HEAD1["单次前向 1-9 数字Token期望<br/>5轴Prompt: Overall/Geom/HF/Edge/Temp"]
        SIG --> GATE["有界门控融合<br/>g_max·tanh(γ·Δ_RR)"]
        HEAD1 --> GATE
        GATE --> OUT["最终连续感知分 S_hat + 熵不确定度 H(p)"]
    end

    subgraph Loss["Stage 3: 渐进防遗忘优化目标"]
        L1 & L2 & L3 --> OBJ["L_intra-BT + α1·L_cross-debiased-BT<br/>+ α2·L_region/axis + α3·L_human-2AFC<br/>+ β·KL(P_θ || P_ref) (+ 可选 GRPO CoT)"]
        OUT --> OBJ
    end
```

#### 3.2.1 退化合成与伪标签升级（打破“像素伪标签反噬高质量细节”）
当评价对象包含 SyncFix 高频先验或非刚性动态驱动时，**严禁再用原始全图 PSNR/SSIM 给微偏移样本贴硬伪标签**。改为三层混合监督构造：

1. **原生 3D/4D 高斯参数级可控退化引擎（对标 `GaussFlaw` 8 类缺陷 + 动态时序退化）**：
   直接对 `.ply` 高斯属性与驱动前向施加物理可解释、严重度单调递增的扰动等级 $l \in \{0, 1, 2, 3, 4\}$：
   - **过平滑与高频模糊**：切向尺度乘子 $s_{x,y} \leftarrow (1 + \eta_l) s_{x,y}$ 或 SH DC 空间低通滤波；
   - **针状高斯拉伸（Needle Stretch）**：随机选中局部面片高斯拉长单轴纵横比 $s_x / s_y \gg 10$；
   - **自由空间漂浮物与半透明薄雾（Floater & Transparent Haze）**：沿绑定面法向施加离面位移 $\Delta z \sim \mathcal{U}(3\text{ mm}, 25\text{ mm})$，并将外扩高斯不透明度设为 $\alpha \in [0.08, 0.45]$（专门在白底与灰底下显性化！）；
   - **大角度结构缺失（Structure Missing / Holes）**：按局部 FLAME 区域（耳周、下颌、头顶）以概率 $p_l$ 剪枝高斯；
   - **色偏与高光崩塌**：对 `color` 与 `color_b` 施加通道漂移或压低动态范围；
   - **4D 动态驱动闪烁（Temporal Popping & Jitter）**：向逐帧 `blend_weight` 注入高频高斯抖动 $\epsilon_t \sim \mathcal{N}(0, \sigma_l^2 I)$、随机翻转相邻帧微弱深度排序或逐帧随机丢弃 1%–5% 高斯。
   - **关键优势**：同一资产上同一退化轴的不同等级 $(x_a^{(l_1)}, x_a^{(l_2)})$ ($l_1 < l_2$) **天然满足严格单调人类感知序 $x_a^{(l_1)} \succ x_a^{(l_2)}$**，完全不依赖易失真的 PSNR/LPIPS 计算！

2. **真实跨方法样本的 `A-FINE` 广义参考软伪标签**：
   对于跨算法对比（如 `rgb` vs `base` vs `avatar` vs `SyncFix` 等无法用人工退化等级直接排序的真实渲染），用 `A-FINE` 距离 $\mathcal{D}_{\text{A-FINE}}$（并辅以显式白底自由空间污染惩罚项 $\gamma_{\text{free}} \cdot C_{\text{free}}$ 与二阶时序闪烁惩罚 $\gamma_{\text{temp}} \cdot E_{\text{accel}}$）构造广义质量代理分：
   $$q_{\text{pseudo}}(x) = -\Big[\lambda(\Delta\mathcal{N})\,\mathcal{F}_{\text{erode}}(x, x_{\text{ref}}) + \big(1 - \lambda(\Delta\mathcal{N})\big)\,\mathcal{N}(x)\Big] - \gamma_{\text{free}} C_{\text{free}}(x) - \gamma_{\text{temp}} E_{\text{accel}}(x)$$
   其中 $\lambda(\Delta\mathcal{N}) = \sigma\!\big(k\,(\mathcal{N}(x_{\text{ref}}) - \mathcal{N}(x))\big)$，当渲染图在腐蚀前景内比微糊/微偏参考图更自然清晰时，自动降低逐像素保真惩罚、提升自然度与轮廓干净度话语权。

3. **`MDS-VQA` 风格小样本主动 2AFC 人类偏好闭环**：
   利用当前 VLM 预测的 1–9 分布熵 $H(p)$ 与“传统指标 vs VLM 排序分歧度”定义每对样本 $(x_i, x_j)$ 的信息获取函数：
   $$\mathcal{A}(x_i, x_j) = \underbrace{\frac{H(p_i) + H(p_j)}{2}}_{\text{认知不确定性}} + \eta_1 \underbrace{\big|\mathbb{I}[\text{PSNR}_i > \text{PSNR}_j] - P_\theta(x_i \succ x_j)\big|}_{\text{观感-PSNR 核心冲突样本}} + \eta_2 \underbrace{d_{\text{div}}(\phi(x_i, x_j), \mathcal{S})}_{\text{语义与姿态多样性}}$$
   每轮仅主动挑选 **200–500 对高冲突真实 Avatar 视频对**（如 `avatar` vs `rgb` 的正脸细节与 ±45° 侧脸）由人类做极低成本 2AFC 标注（单次标注仅需 2–3 秒，远比打 1–9 绝对 MOS 稳定），用极少真实人类信号完成“最后一公里”校准。

#### 3.2.2 架构升级：从静态 8 视角均值走向“时空轨迹 + 双背景诊断 + `Ref-Cue` + 渐进双侧 LoRA”
1. **输入表征升级（必须升级为连续轨迹片段！）**：
   - 静态 8 视角独立前向求平均存在两大硬伤：一是**彻底丢失帧间闪烁/popping 信号**，二是**无法感知跨视角几何连贯性**（例如转头时耳朵漂移、左右脸不对称）。
   - 升级为 **8–12 帧连续轨迹视频片段**（覆盖 `0° → +45° → -45°` 头转或真实说话片段），直接利用 `Qwen3-VL` 原生视频 Token 与 3D MRoPE 建模时空关联；同时在输入末尾附加 1 张**白底合成轮廓诊断拼图（White-Bg Collar/Free-Space Strip）**，使 VLM 一眼看清黑底下隐藏的半透明薄雾。
2. **参考灵活 `Ref-Cue` 有界门控**：
   - 借鉴 `3DGSV-Assessor`（`2611.04498`），当推理提供 1–3 张稀疏实拍参考帧 $r$ 时，计算无参考得分 $s_\theta^{\text{NR}}(x)$ 与带参考提示得分 $s_\theta^{\text{RR}}(x, r)$（或冻结 SigLIP 相似度特征预测的残差 $\Delta_{\text{RR}}$），经有界门控融合：
     $$\hat{s}(x, r) = \text{clip}_{[1, 9]}\!\Big(s_\theta^{\text{NR}}(x) + g_{\max}\tanh\!\big(\gamma \cdot \Delta_{\text{RR}}(x, r)\big)\Big)$$
   - 无参考图时 $\Delta_{\text{RR}} \equiv 0$，严格退化为 NR 模式；有参考图时最多做 $\pm g_{\max}$（如 $\pm 1.0$ 分）有界修正，避免参考视角/姿态差异反噬打分。
3. **微调策略：是否需要放开视觉编码器 `LoRA(vis)`？**
   - 综合 `Lost in Read-out`（`2611.22564`）与 `3DGSI/3DGSV-Assessor`（`2608.03279`, `2611.04498`）的结论，**答案是“分阶段局部放开”而非“全冻”或“全放”**：
     - **Stage 0（读出层热启）**：冻结全部主干，仅在 100–200 条校准样本上做闭式岭回归读出探针检查，定位并矫正零样本 VLM 的色彩/锐度偏置；
     - **Stage 1（双侧低秩微调）**：冻结浅层 ViT patch stem（保留通用底层边缘滤波器），**仅对视觉编码器后 1/3 块挂 `LoRA(vis, r=8, α=16)`**（赋予模型捕捉针状拉伸、低透明度薄雾、时空闪烁的专用视觉感知），同时对 LLM 挂 **`LoRA(llm, r=16, α=32)`**，通过 5 轴解耦系统提示（`overall / geometry / hf_detail / edge_cleanliness / temporal_consistency`）共享单次前向 1–9 数字 Token 概率期望头，**免去外挂 MLP 回归头破坏语言空间的问题**。

#### 3.2.3 完整数学定义与复合损失函数
记输入轨迹为 $x$，模型在提示维度 $d \in \mathcal{D} = \{\text{ov}, \text{geo}, \text{hf}, \text{edge}, \text{tmp}\}$ 下最后一位输出在数字 Token 集合 $\{t_1, \dots, t_9\}$ 上的 logits 为 $z_\theta^{(d)}(x) \in \mathbb{R}^9$。其温度 $\tau$ 下的概率分布与连续期望得分为：
$$P_\theta^{(d)}(k \mid x) = \frac{\exp\!\big(z_{\theta, k}^{(d)}(x) / \tau\big)}{\sum_{j=1}^{9} \exp\!\big(z_{\theta, j}^{(d)}(x) / \tau\big)}, \qquad s_\theta^{(d)}(x) = \sum_{k=1}^{9} k \cdot P_\theta^{(d)}(k \mid x) \in [1, 9]$$

完整训练总损失延续《Q-3DGS》的数学优雅性，并扩展至多轴解耦与人类 2AFC 对齐：
$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{BT}}^{\text{intra}} + \alpha_1 \mathcal{L}_{\text{BT}}^{\text{cross-debias}} + \alpha_2 \mathcal{L}_{\text{axis-decouple}} + \alpha_3 \mathcal{L}_{\text{2AFC}}^{\text{human}} + \beta \, \mathcal{L}_{\text{KL}}^{\text{anchor}}$$

各项显式定义如下：
1. **资产内单调退化 Bradley-Terry 损失（免像素指标偏置）**：对同一资产 $a$ 的退化对 $(x_a^{(i)}, x_a^{(j)})$（已知目标胜率 $y_{ij} \in [0, 1]$，严格单调轴取 $y_{ij}=1$）：
   $$\mathcal{L}_{\text{BT}}^{\text{intra}} = -\mathbb{E}_{(i,j)\in\mathcal{P}_a}\Big[y_{ij}\log \sigma\!\big(\kappa (s_\theta(x_a^{(i)}) - s_\theta(x_a^{(j)}))\big) + (1-y_{ij})\log \sigma\!\big(\kappa (s_\theta(x_a^{(j)}) - s_\theta(x_a^{(i)}))\big)\Big]$$
2. **消除内容偏移的跨资产 Bradley-Terry 损失（继承《Q-3DGS》核心创新）**：不同人物身份/光照/发型的伪标签存在固有内容基线偏移 $\mu_a$（例如穿深色衣服或戴眼镜的身份在传统指标上系统性偏低）。对跨资产对 $(x_a, x_b)$ 先做资产级中心化 $\tilde{q}(x_a) = \big(q(x_a) - \mu_a\big)/\sigma_a$，再构建软目标 $y_{ab}^{\text{cross}} = \sigma\!\big(\kappa_0(\tilde{q}(x_a) - \tilde{q}(x_b))\big)$，仅对高置信对（$|\tilde{q}(x_a) - \tilde{q}(x_b)| > \delta_{\text{margin}}$）计算 BT 交叉熵：
   $$\mathcal{L}_{\text{BT}}^{\text{cross-debias}} = \mathbb{E}_{(x_a, x_b)\in\mathcal{P}_{\text{cross}}}\Big[\mathbb{I}\!\big(|\tilde{q}(x_a)-\tilde{q}(x_b)|>\delta\big)\cdot \text{BCE}\!\big(\sigma(\kappa(s_\theta(x_a)-s_\theta(x_b))),\, y_{ab}^{\text{cross}}\big)\Big]$$
3. **空间区域与多维属性解耦损失（升级《Q-3DGS》空背景/全图解耦）**：对 4 个子维度 $d \in \{\text{geo}, \text{hf}, \text{edge}, \text{tmp}\}$ 分别施加对应专属退化轴的 BT 排序监督（例如白底自由空间薄雾退化只重罚 `edge` 轴，驱动抖动退化只重罚 `tmp` 轴，切向过平滑退化只重罚 `hf` 轴），并加一阶一致性约束防止总分脱离各子维：
   $$\mathcal{L}_{\text{axis-decouple}} = \sum_{d\in\{\text{geo,hf,edge,tmp}\}} w_d \mathcal{L}_{\text{BT}}^{(d)} + \lambda_{\text{cons}}\,\Big\|s_\theta^{(\text{ov})}(x) - \sum_{d} \pi_d s_\theta^{(d)}(x)\Big\|_1$$
4. **主动人类 2AFC 偏好损失**：在 `MDS-VQA` 式主动筛选的真实人工偏好集 $\mathcal{P}_{\text{human}}$ 上以更高权重 $\alpha_3$ 做成对 BT 对齐（并可选叠加 **Thurstone 连续保真度奖励的 GRPO 强化精调阶段**，对应 `VisualQuality-R1`，用于训练模型先输出 2–3 句精准缺陷定位 CoT 再输出 1–9 评分，满足工业诊断与论文定性分析需求）。
5. **冻结骨干全词表/数字分布 KL 锚定正则**：抑制 LoRA 微调导致的概率坍塌（退化为非 1 即 9 的极端独热分布）与通用视觉语义遗忘：
   $$\mathcal{L}_{\text{KL}}^{\text{anchor}} = \mathbb{E}_{x, d}\Big[\mathcal{D}_{\text{KL}}\!\big(P_{\theta_{\text{init}}}^{(d)}(\cdot \mid x)\,\big\|\,P_{\theta}^{(d)}(\cdot \mid x)\big)\Big]$$
   （注意：实作中也可与 `LAPS` 的软提示锚定结合，在不同目标域——如静态物体 3DGS 与动态人脸 4DGS——之间平滑迁移。）

---

## Phase 4：代码原型实现与实测验证结果

在仓库下独立新建了 [`qa_exploration/`](./) 目录（经 `git status` 确认零修改原有训练/评测代码），实现了两套模块化原型脚本并完成了合成自测与真实渲染实跑验证：

1. **[`region_and_temporal_metrics.py`](region_and_temporal_metrics.py)**：
   - 完整实现三区空间分解（腐蚀前景 `fg_eroded` / 边界环带 `collar` / 膨胀自由空间 `freespace`）、`±2px` 微平移容忍 PSNR 与偏移增益 `ΔAlign`、前景腐蚀 LPIPS/SSIM、梯度与拉普拉斯高频保持率、白底/黑底漂浮物污染率，以及带前后向遮挡检测的稠密光流扭曲误差（`E_warp`，含跨模型 GT 光流缓存加速）、二阶时间加速度闪烁（`tAccel`）与无 GT 连续视角 `sweep` 稳定性评估。
2. **[`vlm_qa_evaluator.py`](vlm_qa_evaluator.py)**：
   - 完整支持 HuggingFace `Qwen3-VL`（`Qwen3VLForConditionalGeneration` / `AutoModelForImageTextToText`）与 `Qwen2.5-VL` + 可选 `peft` LoRA（含双侧视觉+语言 LoRA）；
   - 实现单次前向 1–9 数字 Token 概率期望打分（含熵不确定度与数字概率质量占比健康诊断）、参考灵活 `Ref-Cue` 有界门控融合、正反序位置去偏 2AFC 成对比较器（输出 `position_bias_gap`）、多模型 Bradley-Terry MLE 锦标赛求解器，以及借鉴 `Lost in Read-out` 的 `ClosedFormReadoutCalibrator` 岭回归闭式校准模块。

---

### 4.1 实验一：可控合成自测（定量复现“观感-PSNR 倒挂”）

运行命令：
```bash
python \
    qa_exploration/region_and_temporal_metrics.py --mock \
    --out qa_exploration/mock_metrics_results.json
```

构造 8 帧含细金属镜框与五官高频纹理的动态合成头像，对比三个受控候选模型，实测输出如下（完整 JSON 见 [`mock_metrics_results.json`](mock_metrics_results.json)）：

| 合成候选模型 | PSNR(250)↑ | FG-PSNR↑ | Shift-PSNR↑ | ΔAlign | FG-SSIM↑ | FG-LPIPS↓ | SharpRatio | HF-LapRatio | FreeContam%↓ | CollarHaze%↓ | tAccel↓ | WarpL1↓ | CompScore↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blurry_aligned`（严重高斯模糊、零偏移） | 20.93 | 22.53 | 22.53 | +0.00 | 0.8436 | 0.0589 | 0.503 | 0.186 | 0.000% | 40.41% | 9.41 | 0.56 | 74.09 |
| **`sharp_micro_shift`（锐利清晰、2px 微偏移）** | **17.03（垫底!）** | **19.32** | **99.00** | **+79.68** | 0.7913 | **0.0083（7× 优!）** | **1.002** | **1.001** | **0.000%** | 8.25% | 14.23 | 1.61 | **85.83（#1）** |
| `floater_flicker`（零偏移 + 自由空间漂浮物 + 帧间闪烁） | **29.05（冠军!）** | 29.04 | 29.04 | +0.00 | 0.8505 | 0.0229 | 1.363 | 1.813 | **3.370%（重污染）** | 5.69% | **17.57（重闪烁）** | **9.69** | 78.43 |

**结论**：传统 `PSNR(250)` 将肉眼最差的“漂浮闪烁”评为第一（29.05 dB）、“严重糊脸”评为第二（20.93 dB）、观感最优但微偏移 2px 的锐利头像评为垫底（17.03 dB）；而我们的区域解耦+微偏移容忍+时序评估套件精准剥离了每类故障并将 `sharp_micro_shift` 排在绝对第一（`85.83`）。

---

### 4.2 实验二：真实 `Live3DGSAvatar` 6 组模型渲染对比实测（RTX 4090）

在本机真实测试集 `<runs>/capture-3d/datasets/test/images`（512×512 RGBA GT）上，选取包含**全部 49 帧 `|yaw| ≥ 15°` 侧脸转头与正侧脸切换的 100 帧连续动态片段（frames `00085`–`00184`）**，联合每组模型的 49 帧连续虚拟视角 `sweep` 轨迹，对 6 组真实渲染模型实测如下（完整 JSON 见 [`real_eval_results.json`](real_eval_results.json)）：

| 真实渲染模型 | N | PSNR(250)↑ | FG-PSNR↑ | Shift-PSNR↑ | ΔAlign | FG-SSIM↑ | FG-LPIPS↓ | SharpRatio | HF-LapRatio | FreeContam%↓ | CollarHaze%↓ | tAccel↓ | WarpL1↓ | SweepWarp↓ | SweepAccel↓ | CompScore↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_spill`（关轮廓约束基线） | 100 | 24.23 | 26.69 | 26.95 | +0.26 | 0.8739 | 0.0606 | 0.552 | 0.255 | 0.093% | 53.87% | 8.18 | 1.89 | 0.63 | 2.43 | 76.36 |
| `repo_base`（仓库默认基础+`nv_spill`） | 100 | 25.03 | 27.46 | 28.07 | +0.61 | 0.8873 | 0.0400 | 0.664 | 0.373 | **0.022%** | **34.66%** | 7.99 | 2.19 | 0.81 | 2.73 | 80.55 |
| `none_real`（仓库仅真实帧续训） | 100 | **26.43** | **27.60** | **28.25** | **+0.64** | **0.8896** | **0.0365** | **0.666** | **0.380** | 0.072% | 58.65% | **7.90** | 2.19 | 0.79 | 2.69 | **80.84** |
| `syncfix`（仓库默认 SyncFix 后训） | 100 | 26.05 | 27.23 | 27.82 | +0.59 | 0.8858 | 0.0415 | 0.632 | 0.344 | 0.045% | 54.55% | 7.97 | 2.15 | 0.80 | 2.86 | 79.65 |
| `paired_syncfix`（短预算同批 SyncFix） | 100 | 25.36 | 26.52 | 26.97 | +0.44 | 0.8735 | 0.0583 | 0.544 | 0.253 | 0.316% | 76.31% | 8.14 | 1.88 | 0.64 | 2.42 | 76.07 |
| `short_C_mgt`（短预算眼口+局部 MGT） | 100 | 25.65 | 26.96 | 27.37 | +0.41 | 0.8780 | 0.0573 | 0.549 | 0.257 | 0.254% | 71.46% | 8.02 | **1.87** | **0.63** | **2.36** | 76.47 |

**四条直接影响论文策略的真实实证发现**：
1. **`PSNR(250)` 被 4px 轮廓环带严重绑架**：`repo_base` 在 `PSNR(250)` 上落后 `none_real` 达 `-1.40 dB`，但向内腐蚀仅 4 像素后 `FG-PSNR` 仅差 `0.14 dB`（`27.46` vs `27.60`），同时 `repo_base` 凭借轮廓约束将自由空间漂浮物污染率压低 **3.3 倍**（`0.022%` vs `0.072%`）、边缘外溢降低 **41%**（`34.66%` vs `58.65%`）。相比 `no_spill`，`nv_spill` 将自由空间污染压低 **4.2 倍**（`0.093% → 0.022%`）！
2. **锐度越高、微偏移 PSNR 惩罚越狠**：较锐利的三组（`repo_base`/`none_real`/`syncfix`，`SharpRatio 0.63–0.67`）的 `ΔAlign` 均在 **`+0.59 ~ +0.64 dB`**，是模糊组（`no_spill`，`+0.26 dB`）的 **2.3–2.5 倍**。
3. **揭示光流扭曲误差的“模糊作弊”现象**：最糊的三组短预算模型（`no_spill`/`paired_syncfix`/`short_C_mgt`，`HF-LapRatio ≈ 0.25`）在 `WarpL1`（`1.87–1.89`）和 `SweepWarp`（`0.63–0.64`）上反而看似优于细节更丰富的模型（`2.15–2.19` / `0.79–0.81`），原因正是平滑模糊抑制了空间梯度——这再次印证**必须由微调 VLM 做人类感知主导评判，传统光流仅作辅助约束**。
4. **`syncfix` 在轮廓干净度上稳定优于纯真实续训**：`syncfix` 较 `none_real` 自由空间污染率降低 **37.5%**（`0.045%` vs `0.072%`），边缘外溢降低 `4.1` 个百分点；而在 `capture-3d` 上其前景 PSNR 略低 `0.37 dB`（仅用了 2 张正面 SyncFix 图），更说明需在完整 FLAME 大角度（`bala ±45°/±60°`）数据集上配合我们的 VLM 评测协议展示完整增益。

---

### 4.3 实验三：`vlm_qa_evaluator.py` 兼容性与离线闭环自测 + 真实模型开箱即用命令

在 `python`（PyTorch `2.9.1+cu128`、`transformers 4.57.6`、`peft 0.18.1`、双 RTX 4090）上完成了两轮自测（见 [`mock_vlm_results.json`](mock_vlm_results.json) 与 [`real_vlm_mock_results.json`](real_vlm_mock_results.json)）：
- **API 兼容性**：已验证 `Qwen3VLForConditionalGeneration = True`、`Qwen2_5_VLForConditionalGeneration = True`、`AutoModelForImageTextToText = True`；
- **数学引擎验证**：
  - 单次前向 1–9 数字概率期望、熵不确定度与 `digit_mass_ratio` 计算精确；
  - 人工注入 `+0.30` 首位置偏置后，正反序位置交换去偏成功将 `position_bias_gap` 显性暴露（`0.141–0.149`）并准确中和，Bradley-Terry MLE 稳定收敛（合成自测排序 `sharp_clean_avatar (+2.33) > blurry_baseline (+2.22) > hazy_floater_baseline (-4.54)`）；
  - `ClosedFormReadoutCalibrator`（`Lost in Read-out` 岭回归闭式校准）在留出测试特征上达到 Pearson $r = 0.9970$。

> [!TIP]
> **对接真实 `Qwen3-VL-8B-Instruct`（及您已训好的《Q-3DGS》LoRA 权重）开箱即用命令**（因本机尚未预下载 16GB Qwen3-VL 权重，未静默触发大文件拉取，拉取权重后可直接运行）：
> ```bash
> # 1. 单模型多维打分（单次前向 1-9 期望 + 可选 Ref-Cue 稀疏真实参考图）
> python qa_exploration/vlm_qa_evaluator.py \
>   --mode score \
>   --model-id Qwen/Qwen3-VL-8B-Instruct \
>   --lora-path /path/to/your_q3dgs_lora \
>   --images <runs>/github-reference/renders/syncfix/00120.png \
>            <runs>/github-reference/renders/syncfix/sweep/0000.png \
>   --ref-image <runs>/capture-3d/datasets/test/images/00120.png \
>   --dimensions overall geometry hf_detail edge_cleanliness \
>   --out qa_exploration/qwen3vl_score_syncfix.json
>
> # 2. 多版本位置去偏 2AFC 成对锦标赛 + Bradley-Terry 排序
> python qa_exploration/vlm_qa_evaluator.py \
>   --mode pairwise \
>   --model-id Qwen/Qwen3-VL-8B-Instruct \
>   --methods \
>     no_spill=<runs>/github-reference/renders/no_spill \
>     repo_base=<runs>/github-reference/renders/repo_base \
>     none_real=<runs>/github-reference/renders/none \
>     syncfix=<runs>/github-reference/renders/syncfix \
>   --ref-dir <runs>/capture-3d/datasets/test/images \
>   --num-frames 12 \
>   --out qa_exploration/qwen3vl_pairwise_tournament.json
> ```

---

## 5. 下一步可执行 Roadmap（8 周研究与工程路线图）

| 阶段 | 时间 | 核心交付物 | 关键验证指标 |
|---|---|---|---|
| **M1. `Live3DGSAvatar` 论文评测升级（Track A）** | Week 1–2 | 1. 补跑 `avatar` vs `avatar_norep`（固定步数 + 独立验证切分）；<br>2. 将 [`region_and_temporal_metrics.py`](region_and_temporal_metrics.py) 接入 `bala`/`biden` 全量留出集（同时保存渲染 alpha 以算精确 `White-Bg Haze`）；<br>3. 下载 `Qwen3-VL-8B-Instruct`（并加载您现有的《Q-3DGS》LoRA）跑全量 `±45°/±60°` 去偏 Pairwise 锦标赛。 | 完整四维评测主表 + 按 `\|yaw\|` 分桶表 + 位置去偏 BT 人类对齐排名（同步补跑 30 组盲测 User Study 互证） |
| **M2. 读出层闭式校准与 4D 退化引擎（Track B-1）** | Week 3–4 | 1. 在 `Live3DGSAvatar` 100 帧标注小集上复现 `Lost in Read-out` 闭式岭回归编辑，定量测量零样本 Qwen3-VL 锐度敏感度提升；<br>2. 实现 `.ply` 参数级 8+1 类 4D Avatar 退化生成器（针状拉伸、离面薄雾、大角度孔洞、驱动闪烁）并生成 5,000+ 条双背景连续轨迹片段。 | 零样本→闭式校准 SRCC 增益；合成退化轴单调性人工抽检准确率 `>98%` |
| **M3. `LiveQ-4DGS` 双侧 LoRA 微调与主动 2AFC（Track B-2）** | Week 5–6 | 1. 基于 `A-FINE` 广义参考软伪标签 + 退化单调序训练 Qwen3-VL-8B（`LoRA(vis)` 深层 + `LoRA(llm)` + `Ref-Cue` 有界门控 + 去偏移跨资产 BT + KL 锚定）；<br>2. 启动 2 轮 `MDS-VQA` 式高分歧主动 2AFC 人类偏好标注（仅 300–500 对真实 Avatar 视频对）完成对齐精调。 | 在真实 Avatar 盲测 2AFC 集上超越 PSNR/SSIM/LPIPS 与静态 `Q-3DGS`（目标 Pairwise 准确率 `>85%`、SRCC `>0.88`） |
| **M4. 消融、诊断反哺与论文整理** | Week 7–8 | 1. 可选接通 `VisualQuality-R1` 式 GRPO CoT 缺陷解释，并对比“静态 8 视角 vs 连续轨迹”、“LLM-only LoRA vs 双侧 LoRA”、“PSNR 伪标签 vs A-FINE+退化序”；<br>2. 探索将 `LiveQ-4DGS` 的 `edge_cleanliness` / `hf_detail` 得分直接接入 `Live3DGSAvatar` 的早停选模与 SyncFix 修复图筛选（替代人工阈值 `max_hole_px` / `max_invented_px`）。 | 形成《Q-3DGS》的 4D/动态 Avatar 强升级后续工作投稿草稿，实现“以评促建”闭环 |

---

## 参考文献（核心精读清单）

1. Yuke Xing, William Gordon, Jiarui Wang, Yujie Zhang, Guangtao Zhai, Yiling Xu. *3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment*. **arXiv:2611.04498**, Nov 2026.
2. Zhuangzi Li, Shilv Cai, Jian Jin, Zhiyi Pan, Haihong Xiao, Weisi Lin. *Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit*. **arXiv:2611.22564**, Nov 2026.
3. Shaocheng Shen, Zihan Zheng, Kejin Li, Lu Liu, Xiaoyun Zhang, Qiang Hu, Wenjun Zhang. *GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting*. **arXiv:2611.02767**, Nov 2026.
4. Pedro Martin, António Rodrigues, João Ascenso, Maria Paula Queluz. *GS-PQM: A Parameter-Domain Quality Metric for Compressed Gaussian Splatting*. **arXiv:2610.00195**, Oct 2026.
5. Rongguang Ye, Zhan Zhuang, Yichen Wu, Ming Tang, Kede Ma. *Learning an Anchored Prompt Space for Continual Adaptation of Large Language Models (LAPS)*. **arXiv:2609.32499**, Sep 2026.
6. *Quality Assessment of 3D Gaussian Splatting: Distortions, Benchmarks, and Open Challenges*. **arXiv:2609.23027**, Sep 2026.
7. Yuke Xing, Jiarui Wang, William Gordon, Zhu Li, Guangtao Zhai, Yiling Xu. *3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment*. **arXiv:2608.03279**, Aug 2026.
8. Jingxuan Su, Shenglin Wang, Tiesong Zhao, Ge Li, Wei Gao. *SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM*. **arXiv:2607.26595**, Jul 2026.
9. Shuyan Zhai, Jiaqi He, Weixia Zhang, Liang Wang, Zhenjie Lee, Zufeng Zhang, Kede Ma. *PrISM-IQA: Image Quality Assessment Made Practical for Smartphone Photography*. **arXiv:2606.31626**, Jun 2026.
10. Jian Zou, Xiaoyu Xu, Zhihua Wang, Yilin Wang, Balu Adsumilli, Kede Ma. *MDS-VQA: Model-Informed Data Selection for Video Quality Assessment*. **CVPR 2026 (Highlight)**.
11. Tianang Chen, Jian Jin, Shilv Cai, Zhuangzi Li, Weisi Lin. *MUGSQA: Novel Multi-Uncertainty-Based Gaussian Splatting Quality Assessment Method, Dataset, and Benchmarks*. **ICASSP 2026 (Oral)** / arXiv:2511.06830.
12. Yingjie Zhou, Zicheng Zhang, Farong Wen, ..., Xiongkuo Min, Yu Wang, Guangtao Zhai. *An All-in-One Quality Assessment Agent for 4D Digital Human: Bridging Talking Heads and Animated Human (H4DQA & A3gent)*. **Information Processing & Management**, Vol. 63(7), 2026.
13. Tianhe Wu, Jian Zou, Jie Liang, Lei Zhang, Kede Ma. *VisualQuality-R1: Reasoning-Induced Image Quality Assessment via Reinforcement Learning to Rank*. **NeurIPS 2025 (Spotlight)** / arXiv:2505.14460.
14. Du Chen, Tianhe Wu, Kede Ma, Lei Zhang. *A-FINE: Toward Generalized Image Quality Assessment: Relaxing the Perfect Reference Quality Assumption*. **CVPR 2025** / arXiv:2503.11221.
15. Hanwei Zhu, Haoning Wu, Yixuan Li, Zicheng Zhang, Baoliang Chen, Lingyu Zhu, Yuming Fang, Guangtao Zhai, Weisi Lin, Shiqi Wang. *Adaptive Image Quality Assessment via Teaching Large Multimodal Model to Compare (Compare2Score)*. **NeurIPS / arXiv**, 2024–2025.
