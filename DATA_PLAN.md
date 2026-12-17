# ProGen-Loop v0.1 数据方案

已确认使用固定版本的 UniRef90 多类群子集。先统计类群、序列长度和残基 token 数，再决定物种和抽样配额。候选版本为 2026_04。DDBJ 镜像的 release note 确认为 2026-11-04 发布，镜像目录将完整 FASTA 压缩文件标为约 30 GB。实际训练数据版本在抽样时核验并锁定。

优先用 UniRef REST API 做小规模盘点，再分批收集代表序列。对每批检查实际 release，保存原始响应、请求参数和 SHA-256。记录类群字段的含义，区分 cluster 共同分类和代表序列所属物种。分析各类群与长度区间的实际 token 数，再定抽样配额和随机种子。保留每个原始 FASTA 和最终 manifest，便于在另一台机器重建。

沿用长度 50–512、标准 20 种氨基酸、完整序列去重和同源簇划分。完整性需用上游元数据核查。按 identity ≥30% 且双方 alignment coverage ≥80% 检查跨集合命中。按物种与 split 报告序列数、同源簇数和残基 token 数。每个 epoch 约 500 万训练残基 token 是暂定预算，最终结合实测吞吐决定。

来源可对齐部分 ProGen2 预训练数据分布。LoRA 留出集可能与基础模型预训练数据重叠。

用户已选定从完整 UniRef90 FASTA 可复现地抽样。固定 release 为 2026_04，发布清单给出压缩文件大小 32692271968 字节，MD5 为 `9410e1bb6269000a1b1c332854c75322`。服务器目录为 `data/raw/uniref90/2026_04/`。下载器保留分块进度，校验后生成 SHA-256；下载日志为该目录的 `download.log`。

此前的 96 条 API 候选中，95 条通过、共 23045 个残基，其中 94 条来自同一代表物种。这批数据用于流程验收和初步测速。正式候选改从全库按固定种子抽取，记录各长度档和代表类群的实际覆盖，再完成完整性、去重和同源审计。

2026-12-10 用户选择方案 1，按每个 epoch 约 500 万个训练残基试算。为沿用约 80/10/10 的同源簇划分，先在 37,911 条合格候选中按当前类群和三个长度档的残基比例抽取约 625 万个残基。各档内以种子 42 对序列标识排序取样。同源簇整体分配，以实际划分后的训练残基数估算九次实验耗时。正式训练由用户在看到估时后决定。

- [UniRef90 2026_04 release note](https://ddbj.nig.ac.jp/public/mirror_database/uniprot/uniref/uniref90/uniref90.release_note)
- [DDBJ 镜像文件目录](https://ddbj.nig.ac.jp/public/mirror_database/uniprot/uniref/uniref90/)
- [UniRef API 文档](https://www.uniprot.org/api-documentation/uniref)
