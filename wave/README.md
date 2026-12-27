# 十秒选段与一秒定位

[评价方案](plan.md) · [训练、验证分组及逐轮表现](training.json) · [模型与预测指纹](prediction-lock.json) · [逐记录结果](results/records.csv) · [覆盖汇总](results/summary.csv) · [按人比较](results/comparisons.json) · [定位](results/seconds.csv)

## 如何使用

启动工作台，加载公开样例，在单条复核的排序依据中选择“一维卷积 · 逐秒定位”。十格色带对应十个整秒，鼠标悬停可看分项预测。波形浅色高亮对应预测计数最大的那一秒。最高分也可能落在没有错误的位置。请保留上下文并核对整段。实际工作台不读取参考标注，不会因用户修订重新生成预测。批量调度仍使用原模型。

卷积网络采用五个输入通道，分别为去基线的心电、XQRS 和 GQRS 标记、两路各自未配对的标记。四层卷积和两个计数输出共有 9554 个参数。网络在每个整秒预测漏检和误检的数量，按段求和排序。推理时同时计算原始和翻转极性的输出并取均值。权重以普通 JSON 保存，部署端仅需 NumPy 和 SciPy，工作台不需要安装 PyTorch。

## 独立评价

训练使用 111 条记录，按内部验证 27 条记录选择轮次。两者均来自 MIT-BIH 原开发集、SVDB 和 INCART 子集。第一阶段 MIT-BIH 保留集未参与。SVDB 和 INCART 现在属于模型研发资料，不再作为新模型的外部测试集。

新测试集使用欧洲 ST-T 数据库 90 条记录的首导联前 30 分钟，共 79 名受试者、16200 段。每条选择 18 段。共有 451 次漏检和 757 次误检，单条预算下的事后最优总覆盖数为 904 次。

| 方法 | 覆盖错误次数 | 覆盖率 |
|---|---:|---:|
| 分歧比例，截止同分取期望 | 706.82 | 58.51% |
| 比例同分看最大 RR 偏差 | 735 | 60.84% |
| 原冻结回归 | 739 | 61.18% |
| 同训练记录重拟合回归 | 798 | 66.06% |
| 仅用标记重训网络 | 741 | 61.34% |
| 单极性卷积 | 827 | 68.46% |
| 双极性卷积 | 836 | 69.21% |

- 主比较相对重训回归多覆盖 38 次（其中 32 次漏检、6 次误检），差值为 +3.15 个百分点，按人配对重抽样的 95% 区间为 −0.10 至 +7.89 个百分点。19 人增加、5 人减少、39 人不变、16 人没有错误。
- 相比原冻结模型多覆盖 97 次，但其中 59 次在重训回归时已经出现。相比关闭波形通道后重训的网络多覆盖 95 次（+7.86 个百分点，区间 +2.17 至 +17.78）。补充比较未校正多重性，单次训练无法估计不同初始化带来的变化。
- 另在每个十秒片段只选一秒，随机期望覆盖 120.8 次，仅标记网络 592 次，单极性 642 次，双极性 639 次，事后上限 749 次。定位率和十秒选段覆盖率的分母相同，所选时间结构不同。
- 模型在外部数据上累计预测约 795 次漏检、884 次误检，高于实际计数。输出用于复核排序，不代表疾病概率或实际纠错率。标注不完备、导联差异和跨库分布变化都可能影响结果。

## 复算与重训

仓库根目录使用 Python 3.12 及 requirements-lock.txt。下列命令只核验和使用随仓库发布的模型，不需要训练依赖。下载的 EDB 信号约 486 MB，先锁定预测再申请标注。结果写到 runtime/wave。已存在预测锁时跳过 predict，重新评分可省略 --fetch-labels。要全新复算可在新的源码副本执行。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe edb_fetch.py
.\.venv\Scripts\python.exe wave_data.py edb
.\.venv\Scripts\python.exe wave_eval.py predict
.\.venv\Scripts\python.exe wave_eval.py score --fetch-labels
.\.venv\Scripts\python.exe wave_audit.py
.\.venv\Scripts\python.exe wave_cases.py
```

最后一条命令在 runtime/wave/cases.html 生成三个带参考标注的本地案例，均为事后选取。e0817 和 e0302 是定位命中案例，e0305 是未命中案例。不同硬件的浮点误差可能造成指纹差异。锁文件用于本地一致性检查，不提供独立时间证明。

如需重新训练，先按主说明取得 MIT-BIH 开发集，并依照 [SVDB 说明](../external/README.md)和 [INCART 说明](../adaptive/README.md)获取两个研发库的信号和标注。额外安装 torch==2.9.1，运行以下两条命令。训练脚本保留发布权重不变，将新的模型保存到 runtime/wave，可对照 training.json 核对分组和最佳轮次。本次 CPU 训练用四个线程、随机种子 20261228。工作台默认只使用已发布的模型。

```powershell
.\.venv\Scripts\python.exe wave_data.py train
.\.venv\Scripts\python.exe wave_train.py
```

## 来源

[European ST-T Database 1.0.0](https://physionet.org/content/edb/1.0.0/)，PhysioNet，DOI 10.13026/C2D59Z，[ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)。Taddei A, Distante G, Emdin M, et al. The European ST-T Database: standard for evaluating systems for the analysis of ST-T changes in ambulatory electrocardiography. European Heart Journal, 1992, 13: 1164–1172. [PhysioNet 平台引文](https://doi.org/10.1038/s44360-026-00096-z)。训练库署名见主说明与各阶段说明。代码采用 MIT 许可，不改变数据授权。仓库不含原始波形和参考标注。
