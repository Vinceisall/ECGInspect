# 调度实验 · 先看九段，再决定名额

[方案与比较指标](plan.md) · [预测锁](predictions.json) · [分析脚本指纹](evaluation-lock.json) · [INCART 逐条评价](audit.csv) · [INCART 首轮批次](incart/batches.csv) · [三十轮结果](incart/rounds.csv)

这是使用公开标注的离线模拟。普通工作台仍按静态方案保存任务。没有招募参与者、计时或测量人工修改正确率。

## 回放调度实验

打开本地工作台的“反馈调度回放”。也可在源码目录用 Python 3.12 运行 `python adaptive_demo.py`，双击生成的 ECGInspect-Adaptive.html。生成独立页面只用标准库和仓库中的派生结果，无需下载信号。页面不请求网络。初始位置是前一半名额用完时，可从头看或直接看结局。

- **INCART 第 8 批**。保底完成后 I57 报告 150 次，模型预测约 178.5 次。I08 报告 90 次，预测约 212.6 次。反馈校正将 6 个名额从 I08 转给 I57。前者少覆盖 69 次，后者多覆盖 99 次，净增 30 次。
- **INCART 第 6 批**。I18 的 2 个名额转给 I12，分别少覆盖 38 次和多覆盖 24 次，净减 14 次。模型在已看段上的偏差未必能代表下一段。
- **SVDB**。选择“漏报与误报并存”，首轮增量从 42 次变为 25 次。模拟反馈决定下一步，统计覆盖数始终以原始参考标注为准。

## 固定预算下的结果

每条记录含 180 段，批内总预算等于每条 18 段。每条先看 9 段，之后每次只选一段，最多 36 段。下表为首次分组的可评价错误次数。各方法使用同一模型和记录内次序。

| 数据 | 全部错误 | 平均分配 | 静态保底 | 历史反馈率 | 后验均值 | 均值加标准差 | 后验均值相对静态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INCART（主要评价） | 12998 | 3247 | 4448 | 4375 | 4468 | 4468 | +20 |
| [MIT-BIH 保留集](mitdb/rounds.csv) | 293 | 184 | 254 | 199 | 248 | 248 | −6 |
| [SVDB](svdb/rounds.csv) | 1508 | 629 | 805 | 846 | 847 | 845 | +42 |

INCART 的差值为 +0.15 个百分点，[按批配对重抽样的 95% 区间](incart/primary.json)为 −0.25 至 +0.73 个百分点。8 批中 2 批增加、3 批减少、3 批持平。实验仅从 32 份源 Holter 各取首条，在第一导联上对照综合多导联产生的参考标注。该库的心搏标注可能存在位置偏移，库间错误率不能直接解释为人群差异。

预设的 30 次分组中，INCART 后验均值相对静态保底的覆盖数差在 −170 至 +131 之间，19 次提高。MIT-BIH 保留集只有 1 次提高，SVDB 30 次均提高。前两阶段的记录已用于其他分析，均作补充证据。重复分组不增加独立样本量。上限 72 及反馈扰动的全部结果见各库 rounds.csv。同一行中各列方法预算、上限和分组相同。固定配额总为每条 18 段。

## 怎样复算

按主说明安装 requirements-lock.txt 中的依赖。INCART 新增信号下载约 340 MiB。INCART 和 MIT-BIH 复算不依赖 SVDB 数据。最后一行在已完成 [SVDB 预测和标注下载](../external/README.md) 后运行。

```powershell
.\.venv\Scripts\python.exe incart_fetch.py
.\.venv\Scripts\python.exe incart_predict.py
.\.venv\Scripts\python.exe adaptive_study.py incart --fetch-labels
.\.venv\Scripts\python.exe adaptive_study.py mitdb
.\.venv\Scripts\python.exe adaptive_study.py svdb
```

初次运行前核验原实验代码与模型。预测缓存和复算结果在 runtime/adaptive，仓库里的首次结果保持不变。再次复算已有 INCART 数据可省略 --fetch-labels。运行 `python adaptive_figure.py` 可从表格生成分组敏感性图。运行 `node --test tests/adaptive.test.js` 可核对浏览器与 Python 的 120 组首轮结果、未来反馈隔离测试。

- 调度器只接受分数、同分随机数和当前已选片段的反馈。回放器独立保管参考计数并根据最终入选片段计分。前九轮也计入总预算。
- demo.json 仅保存每条记录前 72 个候选的片段序号、模型分数、原始错误计数、模拟保留数、额外误报和同分随机数。页面评分与决策分离。离线文件含评测结果，不能当作盲测工具。
- 锁文件为本地一致性记录，不提供第三方时间证明。表中次数是漏检和误检的总和。一次偏移可能同时计作两种错误。

## 数据署名

Yakushenko E. [St Petersburg INCART 12-lead Arrhythmia Database v1.0.0](https://physionet.org/content/incartdb/1.0.0/). PhysioNet, 2008. DOI 10.13026/C2V88N. [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)。PhysioNet 平台引文见 [Pollard 等](https://doi.org/10.1038/s44360-026-00096-z)。另两库的归属见[主说明](../README.md)和 [SVDB 说明](../external/README.md)。MIT 许可用于项目代码，不改变各数据库的授权条款。
