# tilelang-debugger-Metax

面向沐曦 MetaX C500（`maca` 后端）适配的 TileLang 源码级错误调试工具，基于 `tilelang-debugger`（基线 `ed742c0`）扩展实现分算子族自动插桩规划、五类异常结构化诊断与离线交互式报告。

## 核心内容

- **核心源码（`src/tilelang_debugger/`）**：
  - `source_analysis/auto_plan.py`：面向 `TileOPs-Metax` 15 个可运行算子族的自动锚点规划引擎（Schema 3，单算子 ≤ 6 个观测点，无手写探针）
  - `runtime/maca_capture.py`、`output_analysis/maca*.py`、`reporting/maca.py`：C500 MACA 运行时双轨采集、输出比对与写回定位适配
  - `debug_pipeline.py`、`diagnostics/classify.py`、`reporting/assets/app.js`：一站式调试流水线、五类异常诊断与离线交互式 HTML / Markdown 报告
- **插桩策略（`strategy/`）**：[分算子族自动插桩策略](strategy/family-instrumentation-strategy.md)
- **206 算子测试（176 跑通）（`results/tileops_206_summary/`）**：
  - [206 算子分流与 176 跑通汇总](results/tileops_206_summary/summary.md)（166 通过 + 10 检出异常/告警，0 编译/运行失败；30 个因算子库自身限制暂不支持）
  - [176 算子全量测试明细表（Excel）](results/tileops_206_summary/tileops-metax-family-176-6pt-results.xlsx)
- **10 个检出异常算子（`results/detected_bugs_10/`）**：
  - [10 个检出算子汇总表（Excel，含输入/输出/Shape）](results/detected_bugs_10/tileops-metax-10-bugs.xlsx)
  - 包含 `NSACompressedVarlenFwdOp`、`GELUAndMulFwdOp`、`IsfiniteFwdOp`、`IsinfFwdOp`、`IsnanFwdOp`、`BatchNormFwdOp`、`GroupNormFwdOp`、`CumprodFwdOp`、`CumsumFwdOp`、`EngramGateConvBwdOp` 各自的 `bug-report.md`、`report.html`、`diagnosis.json`、`monitor.json`、`case.json`
- **4 个真实算子故障注入用例（`results/injected_faults_4/`）**：
  - [4 算子复合故障注入汇总](results/injected_faults_4/summary.md)（覆盖全部五类异常：数值偏差异常、NaN/Inf 产生与传播、数据类型转换精度异常、数值敏感操作异常、异常访问模式）
  - 包含 `MLADenseDecodeFwdOp`、`BMMFwdOp`、`SoftplusFwdOp`、`SoftmaxFwdOp` 各自唯一 1 份复合 `bug-report.md`、`report.html`、`diagnosis.json`、`monitor.json`、`case.json`
- **测试与导出脚本（`tests/`）**：
  - `validate_tileops_metax.py`：TileOPs-Metax 全量/指定算子 C500 端到端验证入口
  - `fault_injection_suite.py`：真实算子故障注入验证套件（24/24 单缺陷对照）
  - `export_tileops_excel.py`：测试结果与检出 Bug 算子 Excel 导出脚本
  - `test_*.py`：核心 CPU 单元测试

## 快速使用（C500 环境）

```bash
# 运行核心 CPU 单元测试
PYTHONPATH=src pytest tests/test_c500_classify.py tests/test_debug_pipeline.py -q

# 运行单个 TileOPs-Metax 算子自动插桩调试
PYTHONPATH=src python tests/validate_tileops_metax.py --ops BMMFwdOp --output /tmp/out --html

# 运行真实算子故障注入验证套件
PYTHONPATH=src python tests/fault_injection_suite.py --output /tmp/fault-out

# 导出 Excel 明细表（加 --bugs-only 仅导出检出异常算子）
python tests/export_tileops_excel.py --input /tmp/out --output /tmp/results.xlsx
```

## 致谢

感谢以下社区对本项目的支持：

- [tile-ai 社区](https://github.com/tile-ai/) 提供指导和支持。
