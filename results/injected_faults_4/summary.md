# 真实算子故障注入验证汇总（4 算子复合故障 + 24 变体单缺陷对照）

- **平台与策略**：沐曦 MetaX C500（`maca` 后端），分算子族自动插桩（`auto_plan.py`，无手写探针）
- **单缺陷对照验证**：4 算子 12 组单缺陷用例共 **24 / 24** 变体全部符合预期（12 个正常版 0 误报，12 个故障版 100% 检出目标异常）
- **复合故障单份报告**：下列 4 个典型算子各自通过单次自动插桩运行产出唯一 1 份 MD 与 HTML 复合诊断报告，完整覆盖五类异常：

| 算子 | 算子族 | 精度 | 算子功能 | 检出的异常类型 | 未注入异常状态 | 报告与证据 |
|---|---|---|---|---|---|---|
| `MLADenseDecodeFwdOp` | `attention` | `float16` | 多头潜在注意力（MLA）解码计算（前向） | 数值偏差异常、NaN/Inf 产生与传播、数据类型转换精度异常、数值敏感操作异常、异常访问模式 | 无（五类全覆盖） | [MD](MLADenseDecodeFwdOp/bug-report.md) · [HTML](MLADenseDecodeFwdOp/report.html) · [diagnosis.json](MLADenseDecodeFwdOp/diagnosis.json) · [monitor.json](MLADenseDecodeFwdOp/monitor.json) |
| `BMMFwdOp` | `gemm` | `float16` | 批量矩阵乘法（前向） | 数值偏差异常、数据类型转换精度异常、异常访问模式 | NaN/Inf 产生与传播（正常）、数值敏感操作异常（未配置） | [MD](BMMFwdOp/bug-report.md) · [HTML](BMMFwdOp/report.html) · [diagnosis.json](BMMFwdOp/diagnosis.json) · [monitor.json](BMMFwdOp/monitor.json) |
| `SoftplusFwdOp` | `elementwise` | `float16` | 逐元素 Softplus 激活（前向） | 数值偏差异常、NaN/Inf 产生与传播、数值敏感操作异常 | 数据类型转换精度异常、异常访问模式 | [MD](SoftplusFwdOp/bug-report.md) · [HTML](SoftplusFwdOp/report.html) · [diagnosis.json](SoftplusFwdOp/diagnosis.json) · [monitor.json](SoftplusFwdOp/monitor.json) |
| `SoftmaxFwdOp` | `reduction` | `float32` | Softmax 归一化计算（前向） | 数值偏差异常、NaN/Inf 产生与传播 | 数据类型转换精度异常、数值敏感操作异常、异常访问模式 | [MD](SoftmaxFwdOp/bug-report.md) · [HTML](SoftmaxFwdOp/report.html) · [diagnosis.json](SoftmaxFwdOp/diagnosis.json) · [monitor.json](SoftmaxFwdOp/monitor.json) |
