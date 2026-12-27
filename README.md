# ECGInspect · 心电信号智能复核系统

**本地工作台 v0.11 · 离线实验版 v0.2.1**　面向医学人工智能课程、心电信号分析教学与算法调试。软件对已经记录完毕的心电首导联进行分段排序，帮助使用者决定先检查哪些心搏标记。不能用于患者诊断、临床监护或自动治疗决策。

## 深度集成与模型核查

打开单条记录，从“排序依据”选择“深度集成 · 五网平均”“深度集成 · 校正计数”或“深度集成 · 网络分歧”。前两种按预计检测错误数排序，第三种帮助检查模型自身可能失准的位置。页面显示五个独立训练网络的校正结果、分歧排名及网络、校正层和交互项的方差占比。只有选择深度集成时才加载五网推理，默认排序不变。模型之间高度一致时仍可能一起预测错误。

顶部“深度集成实验”可切换两个数据库、复核预算和参考间隙上限。运行 `python deep_demo.py` 可生成不需要联网的 ECGInspect-Deep.html。

在后续 153 个半小时块，五网平均相对原单网的计数平均绝对误差在长程 ST 与 MIT-BIH 长程库分别下降 10.75% 和 17.09%。主预算每块选 18 段，按网络分歧选段相对原网校正层分歧的偏差捕获占比变化为 +1.30 和 −1.40 个百分点，两库的配对区间均包含零。[方案与结果](deep/README.md) · [复核明细](deep/selections.csv) · [事后敏感性分析](deep/sensitivity.csv)

## 不确定性估计与风险感知决策

打开单条记录，在“排序依据”中选择“风险感知 · 稳健换位”，可查看 128 个校正层的分数范围、候选与原段的波形和换入依据。复核比例固定时只改变队列成员，保留原默认策略。完整半小时记录另显示检测错误总数的名义 90% 预测区间。

工作台顶部的“风险决策实验”可切换数据库和预算，查看换位得失、区间漏掉的记录和暂缓判断的代价。运行 `python risk_demo.py` 可生成独立的 ECGInspect-Risk.html，无需联网或安装第三方包。

在长程 ST 库后续时段的 10% 预算下，风险规则将换位从 175 次减至 90 次，覆盖从 843 次变为 842 次，相对卷积的损失没有减少。缩放区间在两库分别覆盖 38/40 和 78/83 个整块，平均宽度较固定半径缩小 44.7% 和 38.4%。[第七阶段结果与复算](risk/README.md) · [评分前方案](risk/plan.md) · [逐对核查](risk/changes.csv)

## 跨数据库自适应复核

在单条复核中选择“跨库自适应 · 心搏模板”。系统只利用当前记录的心搏形态、典型间隔与检测器分歧调整排序，可对照原始卷积模型查看本段排名与队列换入数。运行 `python transfer_demo.py` 后双击 ECGInspect-Transfer.html 查看两个外部库的汇总和单条记录影响。演示页只需 Python 标准库生成。

长程 ST 库每半小时复核 18 段，自适应排序覆盖 973 次错误，保守对照覆盖 953 次，但平均计数偏差上升。MIT-BIH 长程库七条记录的补充复核中，平均偏差下降 11.83%，覆盖数只多 1 次。两项指标不能互相替代，系统保留原默认策略。[实验设计、数据来源与复算](transfer/README.md) · [逐条结果](transfer/records.csv) · [第二库结果](transfer/replication/summary.json)

## 预测的错误次数可靠吗

在“一维卷积 · 逐秒定位”下展开“计数校准对照”，可比较原始、全局幂校准和保守校准。保守校准只调整预期错误数低于一次的十秒片段。运行 `python calibration_demo.py` 后双击 ECGInspect-Calibration.html，离线查看五个实验场景的分组偏差和逐条结果。

长程房颤库首半小时存在参考标注空白，固定幂校准在审计后未显示稳定收益。在相同 84 条记录的第 60 至 90 分钟，保守校准将平均泊松偏差从 0.21255 降到 0.20258。69 条改善，15 条变差，复核覆盖数和排序不变。该探索检验时间迁移，跨人群效果仍待验证。[第五阶段的校准与审计报告](calibration/README.md) · [原方案](calibration/plan.md) · [后续时段结果](calibration/later/results.json)

## 从十秒选段到一秒定位

在单条复核的“排序依据”中选“一维卷积 · 逐秒定位”。模型联合读取波形和检测位置，分别给出逐秒漏检与误检预测，波形上以浅色标出建议核对的一秒。部署时不需要 PyTorch。

在欧洲 ST-T 数据库 90 条记录的各前 30 分钟上，每条选择 18 段，完整网络覆盖 836/1208 次检测错误（69.21%），同训练数据重拟合回归覆盖 798 次（66.06%）。差值的 95% 配对区间为 −0.10 至 +7.89 个百分点。移除波形通道后重训，网络覆盖 741 次。第四阶段已将前三个数据库的指定记录用作研发资料。详见[第四阶段的训练与复算说明](wave/README.md)、[外部评价方案](wave/plan.md)与[各预算结果](wave/results/summary.csv)。

## 直接体验反馈调度

在项目根目录执行 `python adaptive_demo.py`，双击生成的 ECGInspect-Adaptive.html。只需 Python 3.12 标准库，无需安装依赖或下载波形。也可从工作台进入“反馈调度回放”。

在第三个数据库 INCART 的 32 条记录上，首轮选 576 段，平均分配、静态保底、后验反馈调度分别覆盖 3247、4448、4468 次检测错误。反馈相对静态保底提高 0.15 个百分点，按批重抽样 95% 区间为 −0.25 至 +0.73。不同数据库和批次的增量方向不一致，工作台保留原静态调度。[回放说明、三库对照及数据署名](adaptive/README.md) · [预定方案](adaptive/plan.md)

## 研究结果

在 MIT-BIH 同库保留集的 20 名受试者、3600 个片段上，每条复核 10% 时，融合模型覆盖 62.80% 的可评价错误，分歧比例覆盖 67.98%。差值的 95% 配对重抽样区间跨零。补充实验中，保持模型和总预算不变，预定分组下保底调度使覆盖数从 184 增至 254（共 293 次）。尚未进行真人复核计时研究。

新增 [SVDB 跨库实验与 876 号案例](external/README.md)。冻结模型后，在第二个数据库的 78 条记录上，每条复核 10%，分歧比例相同时按模型排序比随机处理同分提高 1.48 个百分点（配对重抽样 95% 区间 +0.49 至 +3.88）。按最大 RR 偏差处理同分也有近似表现。保持融合模型及总段数不变，预定分组下从固定改为保底分配，覆盖数由 629 增至 805（共 1508 次）。

[同库评测与失败案例](docs/validation.md) · [冻结方案及复核命令](validation/README.md) · [批量调度说明](docs/scheduling.md)

![推理和评价的数据流](docs/figures/pipeline.png)

## 本地工作台

在已配置的 Windows 项目目录双击 **Start-ECGInspect.cmd**，保留启动窗口，打开 [本地记录库](http://127.0.0.1:8765/)。停止服务可在启动窗口按 Ctrl+C。请勿直接双击 web/studio.html。

1. 点击“加载公开样例”，或同时选择同名的 .hea 和 .dat 文件，再点击“开始分析”。仅使用公开或已去标识化的数据。
2. 在“排序依据”切换“分歧比例”和“分歧比例 · 同分看模型”，观察相同预算下标为“换入”的片段。勾选“修改标记”进行增删，填写备注。保存草稿或确认完成后，回到记录库重新打开即可继续复核。
3. 在已保存的片段点击“修订历史”。载入历史版本后，保存会追加新版本。导出 JSON 可取得自动标记、人工修订、备注和当前心搏序列。
4. 打开[批量复核](http://127.0.0.1:8765/?view=batch)，点“体验 3 条公开样例”或批量导入自己的文件。选择总段数，比较固定、保底和自由三种分配方式。点击方案卡片后保存任务，进入跨记录复核。已保存任务可继续查看。详见[使用方法与调度实验](docs/scheduling.md)。
5. 顶栏“批量调度实验”会另开离线实验页，需已有 ECGInspect-Batch.html。该页使用开发集预计算结果，进度与本地 SQLite 记录库分开。
6. 点击“反馈调度回放”，在 INCART 第 8 批点击“看结局”，再切换第 6 批对照。页面用公开标注模拟已看片段的反馈，不访问私人记录。若旧版服务仍在运行，重新双击启动脚本会尝试使用 8766 端口。

**首次从源码安装**　使用 Python 3.12，在项目根目录执行以下 PowerShell 命令。仓库附带开发集模型和派生结果，样例命令只获取并校验 104、105、108 号的六个公开信号文件。已有其他合规文件时可跳过样例下载。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe prepare.py --batch-samples
.\.venv\Scripts\python.exe server.py --open
```

使用 uv 时，前两步可换为 `uv venv --python 3.12` 和 `uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt`。详见[系统设计、接口及验收说明](docs/studio.md)。

## 离线实验演示

从源码首次安装后，需要按下方“复现实验”生成离线包。本地多记录调度可直接在工作台的“批量复核”中运行。

要直接进入批量调度，打开 **ECGInspect-Batch.html**。常规入口 **ECGInspect.html** 默认打开单条复核。两个入口的顶部均有“单条复核”和“批量调度实验”按钮，右侧显示 v0.2.1。浏览器可能为不同本地文件分别保存进度，切换文件前请先导出重要修改。

本地已有离线演示包时，双击 ECGInspect.html，在当前版本的 Edge 或 Chrome 中使用。无需服务器、账号或独立显卡。默认包内含全部 28 条开发记录，排序与批量实验结果由 Python 离线预计算。

**答辩演示入口**　进入“批量调度实验”，依次切换固定、保底、自由分配。选择“全部记录”查看总量，再选第 1 批对比 108 号与 104 号。点击“复核”进入该方案实际选出的队列。批量实验只使用第一版融合模型，按受试者五折划分。切回“单条复核”则可对照不同模型的按人留一结果。两种模式共用同一记录的人工修改，原始评测仍保持不变。

1. 选择 105 号记录与 10% 复核比例。30 分钟波形分为 180 段，左侧显示排名最高的 18 段。
2. 保持专家标注关闭，先观察 XQRS 和 GQRS 标记及心搏间隔偏差。切换排序方法，比较不同队列。
3. 选择“查看算法一致时的误检”，观察 17 分 00 秒开始的 10 秒。这一教学入口会显示专家标注。两算法分歧为零，但最右侧有一个多余的检测标记。当前融合模型也没把此段排进前 18。
4. 勾选“修改标记”，点击多余的红叉移除它。空白位置点击可补充标记。撤销只覆盖当前片段本次操作。完成后进入尚未处理的最高优先级片段。
5. 导出当前记录的 JSON，保存修订前后的心搏位置和完成状态。位置从零开始，以整条记录的采样点为单位。队列下标也从零开始。原始信号和论文统计不受修改影响。浏览器可能限制本地文件的持久存储，请及时导出。

离线实验页仅支持打包时指定的 MIT-BIH 记录。两个版本均不支持将导出的 JSON 反向导入。工作台可直接回读数据库中的修订。

## 复现实验

安装上述环境后，在项目根目录执行以下命令。首次完整复现会从 PhysioNet 获取约 55 MB 的开发数据，逐文件核验 SHA-256。正式测试集不参与默认流程。重新生成模型后请重启工作台。

```powershell
.\.venv\Scripts\python.exe prepare.py --partition dev --workers 4
.\.venv\Scripts\python.exe study.py
.\.venv\Scripts\python.exe compare.py
.\.venv\Scripts\python.exe round2.py
.\.venv\Scripts\python.exe batch.py
.\.venv\Scripts\python.exe queue_study.py
.\.venv\Scripts\python.exe stress.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify_studio.py
.\.venv\Scripts\python.exe build.py
```

默认打包包含全部开发记录。执行 `build.py --lite` 可仅嵌入 105、108、203、208 号波形，仍保留全量统计。运行 `preview.py` 可在本机预览离线实验版，访问 http://127.0.0.1:8764/ 。如已有 Node.js 22 或更高版本，可执行 `node --test tests/studio.test.js tests/adaptive.test.js tests/calibration.test.js tests/transfer.test.js tests/risk.test.js tests/deep.test.js` 检查前端交互逻辑。启动工作台不需要 Node.js。

## 工程结构

| 路径 | 责任 |
|---|---|
| split.json、checksums.txt | 固定记录划分和源文件完整性 |
| prepare.py | 数据校验、双检测器、11 个特征、参考标注匹配 |
| study.py | 按人留一验证、对照与消融、全开发集模型拟合 |
| compare.py | 按受试者配对重抽样，检查结果对样本构成的敏感性 |
| local_rr.py、round2.py | 局部心搏间隔假设、分歧方向、预算上限和对照实验 |
| batch.py、stress.py | 分组验证、约束调度、重复分组和去掉两条高错误记录后重训 |
| scheduling.py、queue_study.py | 不等长记录分配、队列查看顺序、五折结果回放 |
| web/、build.py | Canvas 波形与本地复核工作流、打包 |
| inference.py、verify_studio.py | 无标注推理、开发集复算一致性检查 |
| server.py、storage.py | 本地 HTTP 接口、SQLite 记录库、分片修订与冲突检测 |
| tests/ | 规则、泄漏防范和端到端复算测试 |
| [开题与实验方案](docs/protocol.md) | 研究问题、指标、局限与后续验收 |
| [开发集实验记录](docs/development.md) | 结果、失败案例和结论边界 |
| [文献调研](docs/literature.md) | 9 项相关工作的来源、方法和启发 |
| [第二轮实验报告](docs/round2-results.md) | 单条排序、批量调度、反例和敏感性分析 |

## 数据、归属和发布

第二阶段使用 [MIT-BIH Supraventricular Arrhythmia Database v1.0.0](https://physionet.org/content/svdb/1.0.0/)，同样遵循 ODC Attribution 1.0。[引用信息与复算步骤](external/README.md)列出了数据源及相关文献。

原始数据来自 Moody G, Mark R. [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/). PhysioNet, 2005. DOI 10.13026/C2F305。数据按 [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/) 使用。原始波形、标注、依赖和内嵌数据的离线包默认不进入版本库。派生分析结果请保留来源声明。

心搏检测器采用 [WFDB Python](https://github.com/MIT-LCP/wfdb-python) 的现有实现。本项目的片段特征、计数回归训练、排序评测、复核交互和测试等代码采用 [MIT 许可](LICENSE)。数据及其来源声明按上文保留，第三方依赖各自遵循原有许可。项目开发使用了生成式 AI 辅助编程、测试和文档整理。
