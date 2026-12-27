# 跨数据库自适应排序

[方案](plan.md) · [开发对照](development.csv) · [模型参数](model.json) · [外部预测锁](prediction-lock.json) · [主结果](summary.json) · [逐条核对](records.csv) · [补充方案](replication.md) · [第二库结果](replication/summary.json)

工作台打开单条复核，选择“跨库自适应 · 心搏模板”。系统从整条记录估计典型心搏和 RR 间隔，显示本段的分数与名次变化。队列里的“换入”相对于原始 CNN，十格色带仍是原 CNN 的逐秒提示。模型不读取修订和参考标注，批量分配保持原样。运行 `python transfer_demo.py` 可在本地生成 ECGInspect-Transfer.html，以汇总表离线演示两个数据库，并探索去除单条记录的影响。

## 适配方式

- 复用第四阶段冻结网络的五通道输入。在两个检测器配对成功的位置截取 29 个采样点的心搏片段，去均值、归一化并逐点取中位数。计算典型心搏时只用当前记录，不更新网络。搜索 −3、0、+3 个采样点的对齐位置。估计典型 RR 时取 90 Hz 下 20 至 200 个采样点的间隔中位数。
- 以四库重新拟合的低分保守映射为起点。固定对照加入原始分数、双检测器分歧计数、心搏数、粗糙度、幅度和截距。完整模型再加入十个特征，包括相对间隔、间隔离散程度、相对噪声、模板差异、未匹配标记的相似度及记录背景分歧。标准化时截断到正负三个标准差，缩放因子为 1/(1+原始分数)。用加权泊松损失和 L2 惩罚拟合对数乘数，在推理时限制于 [−1.5,1.5]。每条记录的拟合权重为 min(1,30/(1+原始分数和))。
- 少于 12 个片段、少于 12 个一致心搏或中位模板范数低于 0.15 时退回保守映射。这些数值是工程设定。自适应是对当前完整记录的离线统计适配，不能用于实时监护。
- 源数据为 MIT-BIH、SVDB、INCART 的内部验证子集 5、16、6 条和 LTAFDB 第 30–60 分钟 84 条。按库轮流留出，单独重拟合每折的基础指数和标准化参数。按相对偏差比等权平均选择固定对照惩罚 10、自适应惩罚 50，四库合并时基础指数约为 1.12096。前三库参加过 CNN 研发，因此只把轮流留出用于校正层选参。
- 探索时曾用欧洲 ST-T 库试验特征。长程 ST 库的部分录音与它重合，例如 s20021 包含 e0113 的来源片段。主对照与自适应模型已移除欧洲 ST-T 库并重新拟合。不能排除早期设计的间接影响。v8_power 和 v8_guarded 是带有该库信息的历史参照。

## 长程 ST 外部结果

86 条记录来自 80 人，首通道第 60 至 90 分钟。15480 段中 15477 段可评价，计 2625 次匹配差异。每条选 18 段。以下覆盖率代表潜在复核机会。

|方法|平均泊松偏差|每条总量平均绝对误差|覆盖次数|覆盖率|
|---|---:|---:|---:|---:|
|原始 CNN|0.08066|8.42|953|36.30%|
|重拟合保守校准|0.07929|8.11|953|36.30%|
|固定局部特征|0.08943|9.28|950|36.19%|
|记录自适应|0.09080|9.92|973|37.07%|

主指标为保守校准减自适应的平均泊松偏差，差为 −0.01151，按人配对重抽样的 95% 区间为 [−0.03194, 0.00084]。54 人下降，26 人上升。逐次剔除一人，平均差仍为负。当前实验不支持用自适应分数估计工作量。

次要指标覆盖率增加 0.76 个百分点，区间 [0.24, 1.48] 个百分点。194 段换入，6 人增加，74 人持平。20 次增量中 14 次来自 s30691。三通道来源子集仅取首通道，覆盖率差为 0.68 个百分点，区间 [0.00, 1.13]。辅助比较没有校正多重性。

## MIT-BIH 长程库的补充复核

查看上述结果后，保持模型不变，取七条长记录各第 1 至 7 小时，每条十二个独立处理的半小时块。均按整条原始记录配对重抽样，避免把 84 块当成 84 人。数据仅七条，区间用于描述。

- 15120 段中有 579 次匹配差异。保守校准与自适应模型的平均泊松偏差分别为 0.05504 与 0.04853，相对下降 11.83%。绝对下降量 0.00651，区间 [0.00121, 0.01183]。6 条下降，1 条上升。每半小时总量绝对误差均值由 2.45 次降至 1.59 次。
- 覆盖 506 次与 507 次，净差 1 次，差值区间 [−0.72, 3.57] 个百分点。14149 少 2 次，14172 多 1 次，15814 多 2 次，其余持平。该结果不足以说明覆盖增益稳定。
- 两库的计数效果方向不同。应用保留独立的可选排序，默认策略未改。没有真人计时或临床验证。

## 复算步骤

使用 Python 3.12 和 requirements-lock.txt，主目录执行以下命令。发布版已带模型和汇总表。外部复算不需要训练网络。完整 LTDB 波形约 210 MB。LTSTDB 只获取每条 30 分钟的指定字节区间，校验 Content-Range 并与首次保存的片段哈希比较。该校验不能代替整条信号文件的发布方摘要。两个数据库的文件头、参考标注及 LTDB 整条信号均核对发布方文件校验和。LTSTDB 的本地 .dat 是截取片段，请只用这里的区间读取代码，不可按原时间轴直接打开。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe ltst_fetch.py
.\.venv\Scripts\python.exe transfer_study.py predict
.\.venv\Scripts\python.exe transfer_study.py score --fetch-labels
.\.venv\Scripts\python.exe ltdb_fetch.py
.\.venv\Scripts\python.exe transfer_replication.py predict
.\.venv\Scripts\python.exe transfer_replication.py score --fetch-labels
```

结果写入 runtime/transfer/ltst 和 runtime/transfer/replication。已有预测锁时跳过对应 predict，已下载参考后可去掉 --fetch-labels。锁只记录本地流程，不构成第三方预注册。不同数值库或硬件可能引起浮点尾差。

如需重拟合，先按 wave/README.md 准备三库训练和验证样本缓存，并按 calibration/README.md 完成第一小时预测和评分。运行 `python transfer_source.py`、`python transfer_fit.py`。拟合结果写入 runtime/transfer。保留 transfer 下的原件可核查参数，实验代码不会自动替换工作台模型。

## 数据和署名

Jager F, Taddei A, Moody GB, et al. Long-term ST database. Medical & Biological Engineering & Computing, 2003, 41(2), 172–183. [LTSTDB 1.0.0 及原始录音重叠说明](https://physionet.org/content/ltstdb/1.0.0/) · [卢布尔雅那大学原站](https://lbcsi.fri.uni-lj.si/ltstdb/) · [MIT-BIH Long-Term ECG Database 1.0.0](https://physionet.org/content/ltdb/1.0.0/)。感谢 PhysioNet 与原作者。LTAFDB 的 atr 标注由波兰华沙 MEDICALgorithmics Ltd 提供，Michal Tadeusiak 协调。其他来源见 wave、calibration 目录。原始数据遵守各自许可，仓库仅含研究代码、模型和派生的统计表。
