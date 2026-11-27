# Per-token 动态专家路由在 GPT-SoVITS 上的可行性研究

**负结果报告**  
日期：2026-11-27  
项目：voice-gen  
研究目录：本仓库根目录

---

## 摘要

本研究验证：两个同架构、同底模、不同数据/训练的 GPT-SoVITS 专家，能否在 **semantic token 级** 用动态 gate 选择或混合，从而优于任一单模型。

共三组双专家：

1. **Group D 双版本**：不同录音；用留出变体重训 D1_HO；
2. **单角色双 GPT**：同一单角色数据，另训一个 GPT；
3. **同 CV 双角色**：角色 A / 角色 B，同一 CV、不同游戏角色，两个专家都强。

三组都有明显 teacher-forced 分歧；同 CV 组的 oracle CE 增益达到 **23.45%**。但进入实际音频后：

- entropy gate 失败：单角色组 11.91% vs A 8.69%；同 CV 组 6.99% vs A 4.80%；
- 学习型硬切换 gate：同 CV 组音频 CER **99.8%**，大量早 EOS；
- 学习型软混 + gate 平滑：30 条只有 **2 条**通过时长守门（平均 2.58s vs 目标 5.07s）；
- 句子级分类器：test CER 5.81%，不如最佳单模型 B 的 **4.50%**；
- GT token decoder ceiling 尝试：6.88%/7.10%，仍差于 B，且注入/对齐存在不确定性，不能作为有效上限。

**结论：在当前数据、实现和解码器下，逐 token / 句子级动态路由都没有音频收益。负结果成立；最佳方案是最强单模型 B（4.50% CER）。**

---

## 1. 研究问题与假设

**问题**：两个 GPT-SoVITS 专家在 semantic token 级做动态路由，能否优于单模型、全局融合、层间固定 gate？

**假设**：
- H1：per-token gating 能降低长文退化；
- H2：同源小数据上，学习型 gate 容易塌缩；
- H3：token 级路由优于句子级/整段级；
- H4：GPT 输出层路由比 SoVITS 解码器内路由更可控。

**结论先行**：H1–H4 均未获得音频层面支持。teacher-forced 层面 H1/H3 有信号，但无法外推到自回归音频。

---

## 2. 数据与专家

| 组 | 专家 A | 专家 B | 数据特点 | held-out |
|---|---|---|---|---|
| Group D | D1_HO（108 段重训） | D2（37 段） | 不同录音/转录；B 很弱 | 30 段 / 6,917 token |
| 单角色 | 现有 GPT（s1v3） | 同数据新 GPT（811 段，seed 1235） | 同数据、不同 seed；B 较弱 | 30 段 / 3,029 token |
| 同 CV 双角色 | 角色 A GPT（1,336 段） | 角色 B GPT（545 段） | 同一 CV、不同游戏角色；两个都强 | 205 段 / 26,348 token |

同 CV 组数据为中文、JSON 转写 + WAV；按 1–10s 过滤，90/10 train/test。

---

## 3. 方法

### 3.1 双专家推理

- 两个 GPT 同时运行，共享同一 token 前缀；
- 路由发生在 semantic token 级；
- 音频统一用 **同一个 SoVITS** 解码，隔离 token 变量：
  - 前两组用对应 SoVITS；
  - 同 CV 组用 base `s2Gv4` 零样本 + 一条 5.34s 参考。

### 3.2 路由方案

| 方案 | 做法 |
|---|---|
| **R1** | entropy softmax gate，软混 logits |
| **R2** | 学习型 gate（hA/hB + entropy + margin），硬切换专家 |
| **R3** | 学习型 gate 概率做窗口 7 平滑，再软混 logits，不 argmax |
| **句子级 gate** | 用每句平均 gate 概率选 A/B |
| **句子级分类器** | 文本/时长/ASR logprob 特征 + LogisticRegression |

### 3.3 评测

- teacher-forced：top-1 一致率、KL、CE、oracle CE；
- 音频：ASR CER、时长、RTF；
- 守门：时长偏差 >±10% 判失败；失败即不看主指标；
- checkpoint 选择：用音频 CER，不用 teacher-forced CE。

---

## 4. 结果

### 4.1 Teacher-forced：都有可利用分歧

| 组 | top-1 一致率 | KL | CE A / B | CE oracle | Oracle 增益 |
|---|---:|---:|---:|---:|---:|
| Group D | 47.26% | 0.491 | 2.8175 / 3.1872 | 2.5769 | **8.54%** |
| 单角色 | 23.97% | 2.891 | 3.9083 / 5.0198 | 3.3167 | **15.14%** |
| 同 CV 双角色 | 29.09% | 1.532 | 3.7548 / 3.7435 | 2.8658 | **23.45%** |

同 CV 组两个专家 **同样强**（CE 几乎相同），是最理想的一组。

### 4.2 音频：全部失败

| 实验 | 结果 |
|---|---|
| D B（D2） | CER **80.86%**，25/31 空音频 → B 不可用 |
| D A/B seed 变体 | A 6.15%、B 8.82%，但 oracle 仅 **2.01%** → 太相似 |
| 单角色 R1（entropy） | A 8.69%、B 11.37%、R1 **11.91%** → 比 A 差 |
| 单角色 B2（修 B 的 CE） | B2 CE 3.494 < A 3.908，但音频 CER **12.35%** → CE 不代理音频 |
| 同 CV 组零样本 | A **5.79%**、B **4.50%**，0 空 → 音频基线可用 |
| 同 CV 组 R1 | **6.99%** → 比 A 差 |
| 同 CV 组 R2（学习型硬切） | **99.8%**，平均 1.87s，大量早 EOS |
| 同 CV 组 R3（软混+平滑） | 时长守门 **2/30 通过**，平均 2.58s vs 目标 5.07s |
| 同 CV 组句子级 oracle | **3.97%**（cheating 上限） |
| 同 CV 组句子级 gate | **5.02%** |
| 同 CV 组句子级分类器 | **5.81%** |

**关键修正**：早期 A 4.80 / B 6.00 是各自只测自己 domain 的 15 条；同一批 30 条上 B **4.50%**、A **5.79%**，B 更好。双专家对比必须用同一 test。

### 4.3 R1 失败分析（同 CV 组）

| 指标 | 值 |
|---|---|
| entropy gate 选对「哪个专家 CE 更低」 | **53.0%** |
| 误选 B（B 实际更差） | 18.0% |
| 漏选 B（B 实际更好） | 29.0% |
| 硬选低 entropy 的 CE | 3.8235（比 A/B 都差） |
| soft blend 的 teacher-forced CE | 3.4294（比 A/B 好） |
| blend top1 是 A/B 都不选的 token | **11.5%** |
| 平均 entropy A / B | 1.254 / 1.486 |

### 4.4 R2 学习型 gate

| 指标 | 值 |
|---|---|
| 训练 token / 验证 token | 71,867 / 12,177 |
| val accuracy | **89.4%** |
| test teacher-forced 选对率 | **60.3%** |
| teacher-forced CE（被 gate 选中） | **3.480** |
| 实际音频 CER | **99.8%** |
| 平均时长 | **1.87s** |

### 4.5 R3 软混 + 平滑 + 时长守门

- 30 条中 **2/30** 通过时长守门；
- 平均生成 2.58s vs 目标 5.07s；
- 按约定失败即停，未看 CER。

### 4.6 句子级分类器

- 60 条训练（角色 A 30 + 角色 B 30），12 条验证；
- 特征：文本长度、标点数、A/B 时长、A/B ASR logprob、时长差；
- val accuracy 83.3%，但 test 选 B 仅 23.3%，最终 CER **5.81%**；
- 不如 B 单模型 4.50%，也略差于 A 5.79%。

### 4.7 GT token decoder ceiling

| 方法 | CER mean |
|---|---:|
| GT v4 token + base `s2Gv4` | 7.49% |
| GT v4 token + 角色 A SoVITS e10 | 6.88% |
| GT v2 token + 角色 A SoVITS e10 | 7.10% |
| A token round-trip | 5.98% |

- 第一次 round-trip 173% 是因为把 prompt+generated 整个 `y` 注入；改成 `y[-idx:]` 后回到 5.98%，注入路径基本可用；
- 但 GT token 仍差于 B 4.50%，**decoder ceiling 未建立**，不能据此判断数据/解码器上限。

---

## 5. 失败原因

1. **entropy 不是质量信号**：gate 选对 CE 赢家的准确率只有 53%，接近随机。
2. **软混合制造“第三类 token”**：11.5% 的 token 两个专家都不选，SoVITS 收到训练分布外序列。
3. **teacher-forced 不能外推到自回归**：训练用真实前缀，推理用模型自己生成的前缀；gate/CE 校准失效。
4. **硬切换破坏连续性**：逐 token 换专家，前缀对两个专家都 OOD；B 很快输出 EOS。
5. **强数据不等于可路由**：同 CV 组 oracle 23.45%，但 gate 在自回归状态下无法可靠选择。
6. **句子级也救不了**：oracle 只有 3.97%，实际 gate/分类器都低于 B 4.50%。

---

## 6. 结论

1. **逐 token 动态路由在当前实现下不可行**；entropy / learned / hard / soft + smoothing 全部失败。
2. **teacher-forced CE / oracle 不能作为音频收益代理**；必须用音频 CER/盲听 + 时长/EOS 守门。
3. **句子级路由也没有超过最佳单模型**；分类器 test 5.81% vs B 4.50%。
4. **当前最优是单模型 B（4.50% CER）**；句子 oracle 3.97% 只是上限。
5. **负结果成立**，不进入 R4；不建议用于生产语音。

---

## 7. 可复用经验

### 有效
- 同 CV、不同角色的双数据集构造；
- 两个 GPT 从 s1v3 起、共享 SoVITS 的受控实验；
- teacher-forced oracle 作为“上限诊断”，而不是结论；
- 音频时长/EOS 守门；
- 零样本 base `s2Gv4` + 干净参考的快速音频基线。

### 无效/需避免
- 用纯 entropy 当质量信号；
- 软混合 logits；
- 逐 token 硬切换；
- 用 teacher-forced CE 选 checkpoint；
- 在 test 上调 gate 阈值；
- 小验证集上 83% accuracy 就相信分类器。

### 工程坑
- TTS 的 Accel/CUDA Graph 路径会绕过 `infer_panel` patch，必须先把 `create_acceleration` 置空；
- `infer_panel` 返回的 `y` 包含 prompt+generated，token 回注必须只取 `y[-idx:]`；
- GPT-SoVITS list 必须严格 `path|speaker|lang|text`，转写中的换行/竖线会破坏解析；
- 时长守门 target 要兼容带/不带 `.wav` 的名字；
- 双专家对比必须同一 test，不能各测各 domain。

---

## 8. 后续建议

| 方向 | 说明 |
|---|---|
| **停** | 接受负结果；把资源转回主线语音/RVC |
| 句子级 gate | 已试，未超过 B；不建议继续调 |
| free-running 前缀 gate | 成本高，且当前 oracle 上限只有 3.97% |
| 联合训练 MoE | 需要更多角色/数据，当前两专家数据不足以支撑 |
| 更大数据/更强标签 | UTMOS、音色相似度、语义模型；收益上限约 0.5 点，性价比低 |

**建议：停止逐 token/句子级路由研究，保留负结果报告。**

---

## 9. 限制

- ASR CER 是代理指标，不等于人耳自然度；
- test 只有 30/205 条，统计功效有限；
- 只研究了 GPT token 路由，未系统研究 SoVITS 帧级融合；
- GT token decoder ceiling 受注入/解码器/评价指标影响，未建立；
- 游戏语音数据与权重不随本报告分发。

---

## 10. 产物

- 本报告为汇总版；
- 内部实验记录、脚本、音频、数据、权重和 gate 模型不随本仓库分发；
- 数据/音频/权重/gate 模型均不包含在公开包内。


