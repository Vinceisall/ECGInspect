# 给一条记录分配十八个复核名额

目标为在各自半小时内选出 18 个十秒片段，使片内的可计分 XQRS 漏检和误检之和尽可能大。选一个片段算一个名额，无论其中有几次错误。先用信号和自动标记选段，再用参考标注评价。无效段占名额且不补位。本实验不估计疾病、操作耗时或人工纠错率。

## 从计数到入选权重

参见[首轮方案](plan.md)、[同源处理](overlap.md)与[复验方案](later.md)。每条记录构成一个含 180 个候选的训练批。对每段的双通道逐秒输出求和，加 0.00001 后取对数得到分数 s。求共享阈值 t，使 p = sigmoid((s − t) / 0.35) 的总和等于 18。设 y 是各段的真实错误数，H 是真实计数最大的十八段之和。排序损失为 (H − p·y) / max(1, H)。由总和固定可得 dt/dsⱼ = pⱼ(1−pⱼ) / Σᵢpᵢ(1−pᵢ)。实现使用二分法求阈值并补入其隐式一阶导数，零错误记录的排序梯度为零。卷积、频谱融合与计数输出层共同更新。训练的记录级归一化与评测的总次数加权有差别。

成对对照借鉴 [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)，用真实错误数差加权。名额约束借鉴[可微 Top-k](https://arxiv.org/abs/2002.06504)的连续松弛思路，代码直接求一维阈值。部署时对原始和反向极性、三个种子的输出求均值，取最高的 k 段，同分按时间先后。排序模型的分数没有做错误计数校准。

## 外部自然波形

首轮和复验分别覆盖欧洲 ST-T 的 90 条与长程 ST 的 80 条记录。已知的十处共同来源合并后共有 149 簇。两轮受试者重复，欧洲 ST-T 的复验波形也曾用于模拟干扰分类。预测锁是本地来源和数据摘要，不是第三方预注册。每轮先生成本时段的锁，再用已持有的参考文件切取时段评分。区间为一万次配对簇重抽样的百分位数。

|阶段|方法|9 段|18 段|36 段|
|---|---|---:|---:|---:|
|首轮共 3241 次|整条计数|1181|1692|2332|
|首轮|计数加成对|1186|1680|2333|
|首轮|计数加名额|1188|1689|2330|
|首轮|仅排序|1247|1768|2453|
|首轮|上一版单任务|1316|1843|2515|
|复验共 2817 次|上一版单任务|930|1305|1731|
|复验|继续计数|930|1309|1744|
|复验|仅排序微调|923|1294|1698|

首轮比较计数加名额减整条计数，按库分层的差值为 −0.09 个百分点，95% 区间为 −0.35 至 0.05。仅排序作为探索对照，换入 787 段，多覆盖 76 次，其中 e1301 占 63 次。按来源合簇后增益区间为 −0.07 至 4.42 个百分点。首轮强模型训练批次与步数不同，无法据此识别单独的批归一化效应。

追加复验用已折叠归一化的强计数模型为起点，匹配两路训练配置。纯排序相对未动的强模型，换入 313 段带入 65 次、移出 76 次。三个来源簇受益、两个减少。主差值为 −0.39 个百分点，95% 区间为 −0.74 至 0.46。相对同程计数微调少覆盖 15 次，差值区间为 −0.86 至 0.38 个百分点。案例对每轮按主预算的纯排序增减选两端记录，事后选择，不能估计一般效果。

## 复算与使用

按项目根目录说明配置 Python 3.12 和运行依赖。在根目录执行以下命令即可检查已发布的聚合表、权重与锁，并生成无网络依赖的页面。可选训练依赖未安装时，数值梯度测试会跳过。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m unittest discover -s tests -p test_rank.py
node --test tests/ranking.test.js tests/studio.test.js
python rank_demo.py
```

在独立副本内从公开波形复算，先按 [robust 说明](../robust/README.md)准备两个基础库及其标注。以下命令复用已发布权重。运行目录 runtime/ranking 和 runtime/rank-later 应从空目录开始，以免覆盖已封存的预测。

```powershell
python rank_fetch.py
python rank_input.py edb
python rank_input.py st
python rank_predict.py
python rank_study.py
python rank_overlap.py
python rank_later_fetch.py
python rank_later_input.py edb
python rank_later_input.py st
python rank_later_predict.py
python rank_later_study.py
```

对照两份 records.csv 及 summary.json 的 results 字段。all 为库内分层，linked 为合并同源，excluded 为剔除十条同源长程 ST。首轮 linked 和 excluded 位于 overlap.json。各方法的 entered、left 为换入和换出的错误次数，swaps 为换入段数，invalid 为入选但不可计分段数，fn 为全部入选段中覆盖的有效漏检次数。首轮基准为 count，复验基准为 previous。页面固定读取发布版汇总。rank_cases.py 仅在本地预测与发布版锁一致时重建案例摘要，不导出波形或逐搏坐标。

如需重新训练，在另一个工作副本先按 [multi 说明](../multi/README.md)准备训练缓存，安装 torch==2.9.1 CPU。以下步骤会更新该副本的权重和历史文件，应在对应阶段的波形预测前执行。首轮训练重用同一预训练权重，第二轮使用 robust/single 的原始三组权重。独立重训后需重新预测与评分，不能套用发布结果。

```powershell
foreach ($seed in 7511,7512,7513) { python rank_train.py $seed }
python rank_export.py
foreach ($seed in 7411,7412,7413) { python rank_later_train.py $seed }
python rank_later_export.py
```

感谢 [PhysioNet 欧洲 ST-T](https://physionet.org/content/edb/1.0.0/) 与 [长程 ST](https://physionet.org/content/ltstdb/1.0.0/) 数据建设者。数据与第三方工具按各自许可使用，仓库不分发原始波形、参考心搏文件或私人复核记录。
