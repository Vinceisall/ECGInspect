# 噪声下的特征学习与梯度冲突

[评价方案](plan.md) · [训练来源与部署误差](training.json) · [预测封存](prediction-lock.json) · [逐记录结果](paired.csv) · [主分析](summary.json) · [特征距离补充分析](distance.json) · [追加方案](isolation.md) · [追加结果](isolation.json)

## 交互与使用边界

工作台顶部点击“鲁棒性实验”。无训练环境时可以直接在项目根目录运行 `python robust_demo.py`，仅用标准库生成 ECGInspect-Robust.html。可按数据库、干扰强度和名额查看 36 组结果，按轮次和共享层查看投影前后的真实日志。额外的四强度波形只在本机已有对应预测锁的案例文件时展示。

单条记录的“排序依据”提供两组实验入口。普通联合和配对与投影比较同一段在两种训练方法下的预计错误数与排名。梯度隔离的两项排序共用冻结单任务计数主干，通过只读特征计算独立的干扰分数。干扰定位和预计检测错误有不同目标，逐秒高亮始终依据计数。未注入指没有额外加入模拟干扰，不能视为自然信号无噪声。所有模型均在完整记录上工作，不提供诊断。

## 设计与结果

在上一版的两个检查点，用内部验证样本按类别各取九批计算梯度。肌电干扰的首个卷积块 15/18 批有冲突，电极运动的融合层 13/18 批有冲突。见 [prior.json](prior.json)。这是对折叠批归一化后网络的诊断。训练日志另按真实训练批次保存，包含每轮五个共享层的冲突率、原始范数比和投影移除比例，以及内部验证诊断。

四组联合训练采用 2 × 2 设计。投影仅修正对主任务反向的辅助分量，保留主梯度。配对损失对标签完全未变的注入段约束逐秒表征，对错误总数改变的注入段约束变化方向。只用训练标签选择损失，推理时不需要原样副本、外部标注或注入位置。单任务对照使用相同网络、相同配对输入和相同三次初始化。十五个模型全部取第八轮。每个模型同时对原始与翻转极性推理，先平均再排序。设计参考 [Yu 等的梯度投影](https://arxiv.org/abs/2001.06782) 和 [Du 等的梯度相似性研究](https://arxiv.org/abs/1812.02224)，使用逐层单向投影，未复现对称的多任务更新方法。

[欧洲 ST-T](https://physionet.org/content/edb/1.0.0/) 79 人 90 条记录取第 60–90 分钟。[长程 ST](https://physionet.org/content/ltstdb/1.0.0/) 80 人各一条取第 420–450 分钟。每条在相同位置叠加 [NSTDB](https://physionet.org/content/nstdb/1.0.0/) 三种噪声。按时间与本轮训练分开，但测试噪声池和人群与既往研究重复。680 个版本并非 680 名独立受试者。按数据库分层、按人配对重抽样一万次。每条先取十八段再排除无效贡献，不补位。

|方法|0 dB 新增段 / 985|6 dB / 284|12 dB / 38|原样覆盖次数 / 2292|
|---|---:|---:|---:|---:|
|单任务|912|269|35|1573|
|普通联合|910|267|35|1571|
|仅加投影|910|267|35|1570|
|仅加配对|911|268|35|1570|
|配对与投影|911|268|35|1570|
|上一版多任务|914|267|35|1576|
|上一版单任务频谱|909|268|35|1573|

主比较是 0 dB 注入位置从无错变为有错的片段检出率。两项合用减普通联合为 +0.10 个百分点，95% 区间 −0.21 到 +0.44。两人增加、一人减少、其余持平。种子 7411、7412、7413 单独比较为 0、−3、−2 段。欧洲 ST-T 两组均为 489/550，长程 ST 为 422/435 和 421/435。原样错误次数覆盖率差 −0.04 个百分点，区间 −0.12 到 0.00，通过预设的工程保护界值。主终点没有通过，不改默认排序。旧模型的训练方式和种子数量不同，列作参考。

训练中配对与投影组在五个共享层的负向分量全部被移除，投影后没有达到冲突阈值的批次。辅助梯度平方范数移除占比的轮均值从 0.79% 至 7.66%。这是更新前的几何结果。0 dB 下始终无错的 3950 个注入段中，末层同位置与错位平均距离之比从 0.4685 下降到 0.3983，单任务为 0.3273。配对使联合模型更稳定，单任务仍有更低比值。平均绝对计数漂移从 0.07081 降至 0.07021 次。全部有效段的计数 MAE 却从 0.09756 升至 0.09986 次，覆盖错误次数从 5307 减至 5295。仅有表征距离或梯度几何的变化不足以证明复核任务改善。次要结果未做多重校正。

### 追加的冻结模型实验

在主分析后，另取欧洲 ST-T 的第 90–120 分钟，测试此前未用于配对训练的 3 dB。冻结单任务网络和归一化统计量，训练三个分类分支，每个分支采用三个种子，均为 48、24 维隐层和普通交叉熵。输入包括原五频带、补充的十四个频带或末层按秒表示的时间均值与标准差。由训练数据估计标准化参数。对 324000 个逐秒输出与独立单任务推理做完全相等检查。无差异。

|方法|四类宏 F1|注入定位 / 2700|
|---|---:|---:|
|普通联合|0.4761|1869|
|配对与投影|0.4753|1878|
|隔离，隐藏特征与原五频带|0.4981|1733|
|隔离，仅频谱|0.5225|1819|
|隔离，隐藏特征与细分频谱|0.5392|1762|

隔离联合输入减普通联合的宏 F1 差为 0.0631，按 79 人配对重抽样区间 0.0386 至 0.0899。未注入误报从 4368 降到 867，基线漂移正确分型从 576/900 降到 151/900。容量、输入和类别权重同时改变，效果不能单独归因于切断梯度。分型准确性和固定预算定位需分开解释。见[输出摘要](isolation-lock.json)和[逐条表格](isolation.csv)。

## 复算

Python 3.12，先按根目录说明安装 requirements-lock.txt。仅核对发布表格和模型不需要原始数据。运行 `python -m unittest discover -s tests -p test_robust.py`，训练相关的四个测试需 PyTorch，未安装时自动跳过。

从已发布权重复算时在根目录激活虚拟环境，以下 PowerShell 命令假设本机尚无对应预测锁。若已有锁，跳过相应预测与输入生成命令。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python nst_noise.py
python edb_fetch.py
python ltst_fetch.py
python robust_fetch.py
python robust_data.py edb
python robust_data.py st
python robust_predict.py
python -c "import edb_fetch,ltst_fetch; edb_fetch.files(labels=True,download=True); ltst_fetch.files(labels=True,download=True)"
python robust_study.py
python robust_distance.py
python isolated_eval.py predict
python isolated_eval.py score
python robust_examples.py
python robust_demo.py
```

结果写入 runtime/robust。时间戳及环境浮点差异会影响摘要。发布版回放固定读取 robust 中的数值。案例导出要求本地预测及来源与发布锁匹配。波形仅在本机生成。主表 paired.csv 中的 incident 列为新增含错段总数，events 为事件次数，后缀 9、18、36 指名额。aligned 和 control 为始终无错段的同位置和错位距离之和，后缀 new 对应新增含错段。isolation.csv 中 c0 至 c15 是按行展开的四类混淆矩阵，行是真值，类别顺序为未注入、基线漂移、肌电干扰、电极运动。

要重训请在独立工作副本中按[上一阶段](../multi/README.md)生成 multi_data.py 缓存，安装 torch==2.9.1 CPU。训练缓存的文件摘要可与 training.json 核对。以下导出会替换该副本的 robust 参数和日志。重训后重新运行信号预测及评分，勿套用旧结果。

```powershell
python robust_probe.py
python robust_train.py 7411 joint project pair both single
python robust_train.py 7412 joint project pair both single
python robust_train.py 7413 joint project pair both single
python robust_export.py
python isolated_train.py
```

追加实验的来源检查还会核对主实验的预测锁。若重训后权重发生变化，须在该工作副本中把重算出的 runtime/robust/prediction-lock.json 作为新的 robust/prediction-lock.json，再运行追加实验。目录中不包含原始波形、参考心搏标注、私人记录或课程论文。感谢 PhysioNet 和数据建设者，各数据集仍按其许可使用。
