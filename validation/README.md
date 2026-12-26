# 受试者级保留集实验包

[分析方案](plan.md) · [冻结清单](protocol-lock.json) · [无标注预测摘要](prediction-lock.json) · [首次结果清单](first/receipt.json) · [结果解读](../docs/validation.md)

## 检查顺序

冻结清单包含模型副本、代码、数据划分、原始输入摘要清单和依赖文件的 SHA-256。无标注预测摘要记录冻结清单摘要、各条记录的中间数组摘要及不含标签的分数表摘要。首次结果清单记录预测摘要文件的摘要、全部结果表摘要和本机 UTC 时间。公开项目应保留这些文件的原始字节。上述本地记录便于重现与发现变化，没有第三方时间戳认证。

首次运行按 freeze、fetch-signals、predict、fetch-labels、score 的顺序执行。只有首次运行需要从原 28 条开发记录重新检查拟合结果。已有锁定文件时不能重写冻结方案，不能覆盖首次输出。对已发布项目，只执行以下复核步骤。

## 从源码复核

安装 [README](../README.md) 中的固定依赖。若只浏览报告、检查代码和结果摘要，无需原始心电文件。以下命令在项目根目录运行，联网获取 20 条公开记录。每个文件按 checksums.txt 核验，已在本地时不重复下载。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe confirm.py fetch-signals
.\.venv\Scripts\python.exe confirm.py predict
.\.venv\Scripts\python.exe confirm.py fetch-labels
.\.venv\Scripts\python.exe confirm.py replay
```

回放写入 runtime/holdout/replay，不覆盖 validation/first。冻结代码要求依赖版本相符。不同硬件、操作系统或数学库可能导致末位浮点差异，逐字节复核遇到差异会停止，请保留差异记录。不要删除锁文件或以新结果覆盖原结果。当前的 WFDB 与 pandas 组合可能打印未来版本兼容性提醒，项目显式设定旧版字符串推断行为。

## 表格说明

| 文件 | 统计单位与用途 |
|---|---|
| first/windows.csv | 每个 10 秒片段的漏检、误检和各方法分数。起点单位为秒 |
| first/records.csv、first/subjects.csv | 各预算下逐记录、逐受试者的原错误、期望覆盖和命中统计 |
| first/metrics.csv | 主分析的 4 种预算 × 8 种方法汇总 |
| first/comparison.json | 主差值与配对重抽样结果，含未屏蔽区间的敏感性分析 |
| first/audit.csv | 首导联、屏蔽区间采样点、计数前后差异以及 18 段的事后上限 |
| first/unmasked_metrics.csv | 不屏蔽特殊区间、沿用早期开发集口径的敏感性分析 |
| first/strata.csv | 单条 10% 预算时，无分歧和有分歧片段中的错误及覆盖 |
| first/influence.csv | 每次移除 1 名受试者后重算主差值，不重新训练 |
| first/batch_records.csv | 预定种子下每批每人各策略的实际入选索引，从 0 开始，按时间列出 |
| first/batch_rounds.csv | 30 种分组的补充结果。better、same、worse 仅计有错者，比较同方法的固定分配 |

保留集首次结果公开后，针对这些结果作出的调整均须标为事后分析。开发工作台仍禁止原样导入保留集波形，避免误混入演示库或后续开发。
