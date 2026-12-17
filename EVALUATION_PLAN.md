# ProGen-Loop 评测方案：模型规模、循环深度与推理成本

**要判定的三件事。** 第一，官方 `progen2-medium` 是否比 `progen2-small` 更能预测留出的天然蛋白序列。第二，约 152M 参数的 ProGen-Loop 经过微调后，能缩小多少与 medium 的差距；对同一份权重，多运行一次中间两层能否带来改善。第三，这些改善要多花多少时间和显存。复用已经完成的九次训练，先补 medium 在项目测试集上的一份评分。

## 1. 原论文怎样比较 small 与 medium

这里对应 Nijkamp 等人在 *Cell Systems* 发表的第二代模型论文 **ProGen2**。作者从 UniRef90 + BFD30 的序列中按 90% 和 50% 序列一致性聚类，分别取留出簇的代表序列作为测试集。聚类把相似序列放在一起，整簇留出使测试更能检验对陌生序列的预测。作者让模型逐位预测实际氨基酸，用困惑度 `perplexity`（PPL）评分；越低，模型给真实序列分配的概率越高。[正文 Figure 1C、1D 和 Equation 1](https://doi.org/10.1016/j.cels.2023.10.002) · [STAR Methods 的 Evaluation data](https://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23.pdf#page=14)

| 原论文留出集 | small（151M）PPL | medium（764M）PPL | medium 降低的绝对值 | 相对 small 降幅 |
|---|---:|---:|---:|---:|
| Test-max90 | 12.9 | 11.2 | 1.7 | 13.2% |
| Test-max50 | 15.0 | 14.3 | 0.7 | 4.7% |

两套留出集上 medium 都更好。更严格的 Test-max50 对两个模型都更难，两者的差距也更小。百分比由表中一位小数的 PPL 换算。正式版补充 Table S2 给出点估计，该表没有列配对置信区间、p 值或样本数。两模型上下文均为 1,024，batch 均为 500k token，均训练 350,000 步；层数从 12 增至 27，学习率也从 0.0006 改为 0.00025。因此，这是两份已发布权重的对照，参数量的独立因果效应需要额外的受控训练实验。[正式版 Tables S1–S2](https://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23_sm.pdf#page=17) · [预印本 Table 2](https://arxiv.org/pdf/2206.13517#page=4)

**功能与结构要看另一组证据。** 正文 Table 1A 的零样本适应度排序用 Spearman 相关系数衡量；平均值 0.456、0.505 分别来自 `small` 和 `base`。`base` 虽然也有 764M 参数，但上下文为 2,048，训练了 400,000 步，是另一份 checkpoint。通用生成结构分析主要评测 `xlarge`。因此，原文支持“medium 在两套留出集上 PPL 较低”；“medium 对功能排序或生成结构也更好”需要分别比较这两份权重。[正文 Table 1 和 Figures 2–5](https://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23.pdf#page=9) · [官方 checkpoint 列表](https://github.com/salesforce/progen/tree/c27a419c234a0997923761e1fe7daffcebf0eaf5/progen2)

## 2. 项目已有的证据与缺口

当前数据是固定 release `UniRef90 2026_04` 的多类群天然蛋白，长度 50–512。训练、验证、测试分别有 19,830、2,479、2,479 条序列，分属 16,361、2,045、2,046 个同源簇。项目在 identity ≥30%、双方 coverage ≥80% 的条件下进行六向 MMseqs2 审计，未检出跨集合命中。该审计覆盖本次微调划分；两份官方模型的历史预训练语料与项目数据可能重叠。[数据审计](runs/data-audit/trial-5m-seed42/check/summary.json)

| 本项目的实测指标 | 官方 small | 官方 medium | 解读 |
|---|---:|---:|---|
| 训练集 loss，含 EOS | 2.32894 | 2.02724 | 固定权重后在项目训练集评分 |
| 验证集 loss，含 EOS | 2.34134 | 2.04992 | 包含每条序列的结束符 |
| 验证集 residue NLL | 2.32556 | 2.03711 | 只计真实氨基酸，按残基数加权 |
| 验证集 residue PPL | 10.2324 | 7.6684 | 上一行取指数 |
| 历史测试集 residue PPL | 10.277 | 待补测 | 相同的 617,279 个残基，可直接配对 |

项目已得到 181 份 validation 和 25 份 test 评分，以及 20 行完整的 train/validation 对照。前两项计数来自原 small/Loop 正式矩阵。九次训练的三种方案各有三个 seed。已有测试结果表明，固定双步训练的三个 seed 都从第二次循环获益；固定单步组的三个区间都包含零，课程组则在双步推理时略差。**同一模型从第二步获益**与**其最终表现超过另一训练方案**是两个问题，分别做配对比较。[现有质量与成本报告](runs/formal-eval-v01/REPORT.md) · [模型规模实测](runs/model-size-loss/measurements.json) · [独立环境复算](runs/reproducibility/formal-v01/ACCEPTANCE.md)

## 3. 固定模型、数据和主比较

| 要回答的问题 | 固定的比较 | 数据与判读 |
|---|---|---|
| 规模是否改善天然序列预测？**主问题** | 官方 medium 对官方 small，均冻结、FP32、关闭 dropout | 先补历史 test，再在分析前封存的新测试集上确认。主效应为 medium 减 small 的 residue NLL |
| 循环本身是否有用？ | 同一 checkpoint 的 `k_eval=2` 对 `k_eval=1`；中间 L5–L6 运行两次或一次 | 三种训练方案分别报告，逐 seed 配对。每次只改变推理深度 |
| 哪种训练安排更好？ | `fixed1`、`fixed2`、`curriculum`，同一 seed、同一推理深度比较 | 主比较固定 epoch 10。课程组前 2 轮单步、后 8 轮双步，epoch 2 仅用于诊断切换 |
| 小模型缩小多少差距？ | 各 Loop 方案分别对官方 small、medium | 报告两个绝对 ΔNLL。若 small 与 medium 的差距清楚大于零，另给缩小比例 `(NLL_small − NLL_loop) / (NLL_small − NLL_medium)` |
| 改善是否值得推理成本？ | 同一张卡、相同输入、精度和缓存协议，比较 small、medium 和 Loop | 同时展示质量、吞吐、延迟和显存；保留精度与成本各有优势的配置 |

沿用 seed 42、43、44 和每次 10 个 epoch、6,200 步。每次训练见到 50,132,400 个残基；九次训练合计 6.19 GPU 小时。正式矩阵包含 2 份官方模型 + 9 个最终 checkpoint × 2 个推理深度，共 20 行。epoch 2 的课程诊断另表保存。历史 validation 最优 epoch 另列为描述性结果，避免按 test 结果选择权重。[冻结训练计划](runs/formal-matrix-v01/plan.json) · [原始正式评估](runs/formal-eval-v01/REPORT.md)

## 4. 分清三个评分口径

令 `Sᵢ` 为第 i 条序列所有真实氨基酸的负对数概率之和，`Lᵢ` 为其氨基酸数。三个指标均使用自然对数，padding 和起始标记不计为预测目标。

| 指标 | 算法 | 用途 |
|---|---|---|
| 项目主要指标 `residue_nll`、`residue_ppl` | `ΣSᵢ / ΣLᵢ`，再取指数得到 PPL | 每个真实氨基酸权重相同；继续使用现有正向、完整输出词表归一化 |
| 项目 `train_loss`、`validation_loss` | 再加入每条序列真实 EOS 的损失，除以残基数与 EOS 数之和 | 延续现有 20 行对照。第 10 轮边更新边记录的训练日志 loss 单列 |
| 论文口径核对用 `mean_sequence_ppl` | `meanᵢ(exp(Sᵢ / Lᵢ))` | 每条序列权重相同。正文先定义单序列 PPL，再说明对留出分区报告平均 PPL |

即使使用相同序列，先给整库 NLL 取指数，与先对每条序列取指数再求平均，也可能得出不同的数字。现有逐序列 `loss_sum` 和长度足够离线补出**项目正向评分**的平均单序列 PPL。官方 `likelihood.py` 的示例还会移除末端目标、仅在 token ID 5–29 上重新归一化，并平均正反方向的 log-likelihood。若要核对论文精确值，须确认 Table S2 实际用的方向、词表、端标记和聚合实现；查不到的项标为待核。报告按协议分别命名，所有模型在同一列使用相同规则。[论文 Equation 1](https://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23.pdf#page=3) · [官方评分实现](https://github.com/salesforce/progen/blob/c27a419c234a0997923761e1fe7daffcebf0eaf5/progen2/likelihood.py#L153-L177) · [方向汇总](https://github.com/salesforce/progen/blob/c27a419c234a0997923761e1fe7daffcebf0eaf5/progen2/likelihood.py#L252-L267)

## 5. 执行顺序与交付

1. **补齐项目历史 test。** 在新目录保存一份 medium 原始评分。核对 test 的 2,479 条序列、2,046 簇、617,279 个残基和 619,758 个含 EOS 目标，逐条对齐 accession、长度和簇 ID。复用已有 small 与 Loop 的同集原始结果，再离线计算配对差值。历史 test 的部分成绩已经公开，此轮用来补齐对照矩阵。
2. **建立独立确认集。** 从当前 release 尚未用于训练、选模型或查看 loss 的候选中，按固定种子抽取，保持原长度范围和类群覆盖。去掉与现有三个 split 重复或在原 identity/coverage 条件下命中的序列，按簇整体保留。评分前保存候选来源、筛选规则、seed、accession、簇 ID、分层计数及 SHA-256，冻结全部模型和主比较。以接近历史 test 的约 2,000 个簇为规模目标；不足时记实数和区间宽度。此集检验对**本项目**新样本的泛化，不能据此判断与官方预训练库的距离。
3. **核对原论文留出集。** 作者 Zenodo 数据记录列出 fitness 与生成序列两个归档。已核查的发布入口尚未确认 Test-max90/50 的逐序列清单。取得可核验的原始清单、版本与评分定义时，按两套原始清单分别测 small、medium，与 S2 的一位小数结果及排序核对。缺少清单时继续完成项目独立确认；报告称为“项目留出集验证”。如另做相似度分层，须明确参考库版本、相似度与覆盖定义，并使用项目自己的集合名。[作者数据归档](https://zenodo.org/records/7877981) · [作者代码归档](https://zenodo.org/records/8078725)
4. **补成本、画质量与成本曲线。** 在同一张 A800-SXM4-80GB 重新交错测 small 和 medium，并以相同条件对齐已有 Loop 结果。沿用 FP32 权重、BF16 计算、batch 1、固定 128 个输入 token 和 16 个后续 token、KV cache、预热 10 次、CUDA 同步计时 30 次。报告 prefill tokens/s、decode p50/p95 ms/token、峰值显存 MiB。训练预算图沿用等训练 token 主分析，在各组共同覆盖的 GPU-hours 区间比较 validation NLL；另记 FP32 全序列评分的残基/s 和 GPU-hours。[成本协议与实测](runs/formal-matrix-v01/decode-cost.json)
5. **如要检验功能预测，单列一个零样本实验。** 可先用已公开的 GFP 荧光测量和固定测试划分，对冻结的 small、medium 按预先固定的同一序列评分规则预测排序；测试标签只用于最后比较。连续荧光值报告 Spearman ρ，只有在复用已核验的原文二元标签及划分时才与原文的 ROC-AUC 对照。按相同样本配对估计 medium 与 small 的指标差；保留每项实验的数据量和标签方向。这一结果只解释该测量任务，结构质量和其他蛋白功能另需各自证据。[论文 Table 1](https://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23.pdf#page=9) · [TAPE 的数据与任务说明](https://github.com/songlab-cal/tape)

**现有入口。** 在共享项目根目录取得一张空闲卡并设定 `CUDA_VISIBLE_DEVICES` 后，可单独运行下列命令。当前规模对照队列默认排 train/validation，历史 test 使用评估 CLI。新汇总须读取新增原始 JSON 和已有逐序列结果。

```sh
.envs/progen-loop-repro-dgx4/bin/python -B -m progen_loop evaluate \
  --config runs/formal-matrix-v01/config.yaml \
  --checkpoint assets/checkpoints/progen2-medium \
  --split test --k 1 --output runs/eval-size-v02/test/progen2-medium.json
```

**工作量。** 现有 25 份 test 结果中，19 份对应原始 small 和九次训练的最终权重，另 6 份用于课程切换诊断。补一份 medium 就能凑齐 20 行最终模型对照。独立环境曾用一张 A800 在约 127 秒内评完同样有 2,479 条序列的 medium 验证集，可据此为本次 test 预留数分钟，另计排队和文件校验。[单卡实测时间](runs/reproducibility/formal-v01/clean-dgx4/validation-progen2-medium.json)

## 6. 统计判据与验收

- **主效应。** 写明 `ΔNLL = candidate − reference`，负值有利于候选。按同源簇做配对 bootstrap，seed 42，有放回抽 2,000 次。每次把同一批簇用于两个模型，按抽中簇的损失和及残基数重算差值，取 2.5% 和 97.5% 分位数。95% CI 上界小于零时，表述为“在该留出集检测到改善”；跨零时说明方向尚不确定。small 和 medium 各是一份权重，区间反映测试簇抽样的不确定性。[现有实现](progen_loop/bootstrap.py)
- **训练随机性。** Loop 同时报三个 seed 的原值、配对差值、均值和范围。若为三次训练的平均效果给数据抽样区间，每一轮先以相同的簇重算三个 seed 的差，再取平均。多组、长度档和类群结果作探索性描述；若将多个对照同时升级为正式优越性主张，事先指定比较族并做 Holm 校正。
- **误差来自哪里。** 同表给出 top-1 accuracy、EOS NLL、三个长度档（50–150、151–300、301–512）、序列位置及主要类群的 residue NLL。每行附序列数、簇数、残基数，尤其标明低样本层。现有逐条输出保存残基损失；若要给**含 EOS 的 loss** 做配对区间，需补存每条序列的 EOS 损失，只有全库均值无法重建该区间。
- **怎样选推理深度。** 同一 checkpoint 的额外循环若在独立集降低 NLL，连同多花的毫秒数和 MiB 一起报告。若差值区间跨零且更慢，沿用 `k_eval=1`。固定双步训练、固定单步训练、课程训练分别下结论。若出现训练方案间分歧，再看课程切换前后 checkpoint 以及 gate、`β` 的变化，仅作机制诊断。
- **交付物。** 新结果放在 `runs/eval-size-v02/`。交付原始逐序列分数、分组计数、配对差与 CI 表、质量与成本表、复算记录和中文结论。每份结果记录模型权重/adapter、tokenizer、config、数据 manifest 的 SHA-256，以及命令、精度、硬件、seed 和分片数。验收时先核 ID 与 token 分母，再从逐序列记录重建表格。论文原值、项目已有实测、项目新增实测分别标注；有数据支持哪项，就报告哪项。
