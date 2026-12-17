# TileOPs-Metax 206 算子 C500 适配与调试测试汇总

- **算子库基线**：`TileOPs-Metax@9162218 (dev)`（共 **206** 个算子）
- **运行平台**：沐曦 MetaX C500 64G（`maca` 后端，TileLang-MetaX `0.1.15`）
- **插桩策略**：分算子族自动锚点规划（`auto_plan.py`，单算子 ≤ 6 个观测点，无手写探针）
- **总体结果**：**176** 个可运行算子全部完成端到端调试（**166 通过 + 10 检出异常/告警**，0 编译/运行失败）；另 **30** 个算子因底层算子库自身在 C500 尚不支持而未运行。
- **全量明细表**：[tileops-metax-family-176-6pt-results.xlsx](tileops-metax-family-176-6pt-results.xlsx)

## 按算子家族统计（206 算子全量分流 & 176 跑通结果）

| 算子家族 | 206 总数 | C500 跑通 | 通过 | 检出异常/告警 | C500 不支持 | 检出算子 |
|---|---:|---:|---:|---:|---:|---|
| `attention` | 22 | 13 | 12 | 1 | 9 | `NSACompressedVarlenFwdOp`（数值偏差异常） |
| `convolution` | 3 | 3 | 3 | 0 | 0 | — |
| `elementwise` | 69 | 68 | 64 | 4 | 1 | `GELUAndMulFwdOp`（数值偏差异常）、`IsfiniteFwdOp`（NaN/Inf 产生与传播）、`IsinfFwdOp`（NaN/Inf 产生与传播）、`IsnanFwdOp`（NaN/Inf 产生与传播） |
| `fft` | 1 | 1 | 1 | 0 | 0 | — |
| `gemm` | 8 | 3 | 3 | 0 | 5 | — |
| `linear_attention` | 10 | 7 | 7 | 0 | 3 | — |
| `mamba` | 10 | 9 | 9 | 0 | 1 | — |
| `moe` | 12 | 7 | 7 | 0 | 5 | — |
| `norm` | 12 | 10 | 8 | 2 | 2 | `BatchNormFwdOp`（数值偏差异常）、`GroupNormFwdOp`（数值偏差异常） |
| `pool` | 13 | 13 | 13 | 0 | 0 | — |
| `quantization` | 10 | 9 | 9 | 0 | 1 | — |
| `reduction` | 19 | 19 | 17 | 2 | 0 | `CumprodFwdOp`（数值偏差异常）、`CumsumFwdOp`（数值偏差异常） |
| `rope` | 5 | 5 | 5 | 0 | 0 | — |
| `sampling` | 6 | 5 | 5 | 0 | 1 | — |
| `sequence_modeling` | 5 | 4 | 3 | 1 | 1 | `EngramGateConvBwdOp`（数值偏差异常） |
| `transform` | 1 | 0 | 0 | 0 | 1 | — |
| **合计** | **206** | **176** | **166** | **10** | **30** | 共 10 个（详见 `../detected_bugs_10/`） |

## C500 暂不支持的 30 个算子清单（算子库自身限制）

| 算子名称 | 所属家族 | 状态 |
|---|---|---|
| `BMMFP8FwdOp` | `gemm` | `discover_failed` |
| `CausalConv1dFwdOp` | `mamba` | `discover_failed` |
| `DSAPagedFwdOp` | `attention` | `discover_failed` |
| `DeltaNetChunkBwdOp` | `linear_attention` | `discover_failed` |
| `DropoutFwdOp` | `elementwise` | `discover_failed` |
| `EngramDecodeFwdOp` | `sequence_modeling` | `discover_failed` |
| `FP8LightningIndexerFwdOp` | `attention` | `discover_failed` |
| `FP8QuantPerBlockFwdOp` | `quantization` | `discover_failed` |
| `FusedAddLayerNormFwdOp` | `norm` | `discover_failed` |
| `FusedAddRMSNormPerTokenQuantFwdOp` | `norm` | `discover_failed` |
| `FusedMoEExpertsFwdOp` | `moe` | `discover_failed` |
| `FusedMoESharedExpertFwdOp` | `moe` | `discover_failed` |
| `GEMMFP8FwdOp` | `gemm` | `discover_failed` |
| `GEMMINT8W8A8FwdOp` | `gemm` | `discover_failed` |
| `GEMMW4A16FwdOp` | `gemm` | `discover_failed` |
| `GEMMW4A8FwdOp` | `gemm` | `discover_failed` |
| `GLAChunkBwdOp` | `linear_attention` | `discover_failed` |
| `GQADenseBwdOp` | `attention` | `discover_failed` |
| `GQADenseFwdOp` | `attention` | `discover_failed` |
| `GQADenseWithLSEFwdOp` | `attention` | `discover_failed` |
| `HadamardTransformFwdOp` | `transform` | `discover_failed` |
| `KDAFwdOp` | `linear_attention` | `discover_failed` |
| `MLADenseBwdOp` | `attention` | `discover_failed` |
| `MLAPagedFwdOp` | `attention` | `discover_failed` |
| `MLAVarlenBwdOp` | `attention` | `discover_failed` |
| `MoEGroupedGEMMFP8FwdOp` | `moe` | `discover_failed` |
| `MoEPermuteAlignFwdOp` | `moe` | `discover_failed` |
| `MoEPrePermuteFwdOp` | `moe` | `discover_failed` |
| `TopKSelectFwdOp` | `attention` | `discover_failed` |
| `TopPMaskFwdOp` | `sampling` | `discover_failed` |
