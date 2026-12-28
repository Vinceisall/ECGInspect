# ECGInspect · 有限预算下的心电复核系统

**v1.0**　四条半小时心电记录，只够检查 72 个十秒片段。每条各看 18 段，还是把一部分名额转给疑似错误更多的记录？ECGInspect 提供波形与检测标记对照、跨记录分配、人工修订和历史追踪。仅供教学与算法研究，不能用于诊断或临床监护。

**快速查看**　按下方说明安装依赖后，在项目根目录运行 `.\.venv\Scripts\python.exe closing_demo.py`，双击生成的 `ECGInspect-Results.html`。无需另行下载波形。工作台顶部的“核心结果”也可直接打开同一报告。

## 总名额相同，覆盖了多少次检测错误？

| 同一人群的新时段 | 参考错误总数 | 固定分配 | 普通保底 | 保护分配 | 保护相对固定的覆盖率差与 95% 区间 |
|---|---:|---:|---:|---:|---:|
| 长程 ST，80 条 | 1926 | 615 | 893 | 894 | +14.49 个百分点 [0.00, 15.82] |
| 长程房颤，84 条 | 6860 | 1804 | 2796 | 2559 | +11.01 个百分点 [4.44, 21.18] |

三种策略共用计数网络和条内排序。普通保底允许每条分到 9 至 36 段。保护分配将每条让出片段的累计预测分数限制在 0.05 以内。

**哪些记录可能受损？** 只有让出名额且原先覆盖过错误的记录才可能低于固定分配。保护分配下，164 条记录中有 94 条让出名额，其中 43 条原先覆盖过错误，本次均未下降。普通保底下有 5 条记录下降。两种策略让出名额的记录并不完全相同，不能保证未来无损。

**保护的代价有多大？** 与普通保底相比，保护分配在房颤库让 4 条记录多覆盖 13 次，另 10 条少覆盖 250 次，净减少 237 次。若只追求本库覆盖总数，普通保底更好。打开房颤第 19 批可逐条核对。长程 ST 的 279 次增量中，233 次来自 s30691，区间包含零。结果衡量队列中的检测错误，未测量人工纠错率或操作用时。

[最终验证与复现](closing/README.md) · [逐条数据](closing/records.csv) · [早期基线、鲁棒性和代价敏感排序等专题实验](EXPERIMENTS.md)

## 本地工作台

在已配置的 Windows 项目目录双击 **Start-ECGInspect.cmd**，保留启动窗口，使用启动脚本打开的地址（默认端口 8765，遇到旧版服务时会尝试后续端口）。停止服务可在启动窗口按 Ctrl+C。请勿直接双击 web/studio.html。

1. 点击“加载公开样例”，或同时选择同名的 .hea 和 .dat 文件，再点击“开始分析”。仅使用公开或已去标识化的数据。
2. 在“排序依据”切换“分歧比例”和“分歧比例 · 同分看模型”，观察相同预算下标为“换入”的片段。勾选“修改标记”进行增删，填写备注。保存草稿或确认完成后，回到记录库重新打开即可继续复核。
3. 在已保存的片段点击“修订历史”。载入历史版本后，保存会追加新版本。导出 JSON 可取得自动标记、人工修订、备注和当前心搏序列。
4. 打开“批量复核”，点“体验 3 条公开样例”或批量导入自己的文件。选择总段数，比较固定、保底和自由三种分配方式。勾选“使用计数网络，增加保护分配”可在同一模型下比较四种方案。点击方案卡片后保存任务，进入跨记录复核。已保存任务可继续查看。详见[使用方法与调度实验](docs/scheduling.md)。
5. 顶栏“批量调度实验”会另开离线实验页，需已有 ECGInspect-Batch.html。该页使用开发集预计算结果，进度与本地 SQLite 记录库分开。
6. 在“专题实验”中点击“反馈调度回放”，在 INCART 第 8 批点击“看结局”，再切换第 6 批对照。页面用公开标注模拟已看片段的反馈，不访问私人记录。

**首次从源码安装**　使用 Python 3.12，在项目根目录执行以下 PowerShell 命令。仓库附带开发集模型和派生结果，样例命令只获取并校验 104、105、108 号的六个公开信号文件。已有其他合规文件时可跳过样例下载。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe prepare.py --batch-samples
.\.venv\Scripts\python.exe server.py --open
```

使用 uv 时，前两步可换为 `uv venv --python 3.12` 和 `uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt`。详见[系统设计、接口及验收说明](docs/studio.md)。

## 离线实验演示

从源码首次安装后，需要按下方“复现早期开发集实验”生成离线包。本地多记录调度可直接在工作台的“批量复核”中运行。

要直接进入批量调度，打开 **ECGInspect-Batch.html**。常规入口 **ECGInspect.html** 默认打开单条复核。两个入口的顶部均有“单条复核”和“批量调度实验”按钮，右侧显示 v0.2.1。浏览器可能为不同本地文件分别保存进度，切换文件前请先导出重要修改。

本地已有离线演示包时，双击 ECGInspect.html，在当前版本的 Edge 或 Chrome 中使用。无需服务器、账号或独立显卡。默认包内含全部 28 条开发记录，排序与批量实验结果由 Python 离线预计算。

**答辩演示入口**　进入“批量调度实验”，依次切换固定、保底、自由分配。选择“全部记录”查看总量，再选第 1 批对比 108 号与 104 号。点击“复核”进入该方案实际选出的队列。批量实验只使用第一版融合模型，按受试者五折划分。切回“单条复核”则可对照不同模型的按人留一结果。两种模式共用同一记录的人工修改，原始评测仍保持不变。

1. 选择 105 号记录与 10% 复核比例。30 分钟波形分为 180 段，左侧显示排名最高的 18 段。
2. 保持专家标注关闭，先观察 XQRS 和 GQRS 标记及心搏间隔偏差。切换排序方法，比较不同队列。
3. 选择“查看算法一致时的误检”，观察 17 分 00 秒开始的 10 秒。这一教学入口会显示专家标注。两算法分歧为零，但最右侧有一个多余的检测标记。当前融合模型也没把此段排进前 18。
4. 勾选“修改标记”，点击多余的红叉移除它。空白位置点击可补充标记。撤销只覆盖当前片段本次操作。完成后进入尚未处理的最高优先级片段。
5. 导出当前记录的 JSON，保存修订前后的心搏位置和完成状态。位置从零开始，以整条记录的采样点为单位。队列下标也从零开始。原始信号和论文统计不受修改影响。浏览器可能限制本地文件的持久存储，请及时导出。

离线实验页仅支持打包时指定的 MIT-BIH 记录。两个版本均不支持将导出的 JSON 反向导入。工作台可直接回读数据库中的修订。

## 复现早期开发集实验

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

默认打包包含全部开发记录。执行 `build.py --lite` 可仅嵌入 105、108、203、208 号波形，仍保留全量统计。运行 `preview.py` 可在本机预览离线实验版，访问 http://127.0.0.1:8764/ 。如已有 Node.js 22 或更高版本，可执行 `node --test tests/studio.test.js tests/adaptive.test.js tests/calibration.test.js tests/transfer.test.js tests/risk.test.js tests/deep.test.js tests/ood.test.js tests/multi.test.js tests/robust.test.js tests/ranking.test.js tests/cost.test.js tests/results.test.js` 检查前端交互逻辑。启动工作台不需要 Node.js。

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
| joint_planner.py、closing/ | 批量保护分配、冻结方案、逐条结果与区间 |
| tests/ | 规则、泄漏防范和端到端复算测试 |
| [开题与实验方案](docs/protocol.md) | 研究问题、指标、局限与后续验收 |
| [开发集实验记录](docs/development.md) | 结果、失败案例和结论边界 |
| [文献调研](docs/literature.md) | 9 项相关工作的来源、方法和启发 |
| [第二轮实验报告](docs/round2-results.md) | 单条排序、批量调度、反例和敏感性分析 |

## 数据、归属和发布

第二阶段使用 [MIT-BIH Supraventricular Arrhythmia Database v1.0.0](https://physionet.org/content/svdb/1.0.0/)，同样遵循 ODC Attribution 1.0。[引用信息与复算步骤](external/README.md)列出了数据源及相关文献。

原始数据来自 Moody G, Mark R. [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/). PhysioNet, 2005. DOI 10.13026/C2F305。数据按 [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/) 使用。原始波形、标注、依赖和内嵌数据的离线包默认不进入版本库。派生分析结果请保留来源声明。

心搏检测器采用 [WFDB Python](https://github.com/MIT-LCP/wfdb-python) 的现有实现。本项目的片段特征、计数回归训练、排序评测、复核交互和测试等代码采用 [MIT 许可](LICENSE)。数据及其来源声明按上文保留，第三方依赖各自遵循原有许可。项目开发使用了生成式 AI 辅助编程、测试和文档整理。
