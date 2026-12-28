# 保护分配的最终验证

[主页面](../README.md) · [事先写下的比较方案](plan.md) · [冻结的输入指纹与队列](lock.json) · [逐条结果](records.csv) · [分库统计](results.json)

使用 [Long-Term ST Database 1.0.0](https://physionet.org/content/ltstdb/1.0.0/) 每人首条记录第 750–780 分钟与 [Long-Term AF Database 1.0.0](https://physionet.org/content/ltafdb/1.0.0/) 第 270–300 分钟。引用数据请遵守各来源页面的许可与署名要求。共 82 小时，与先前实验共享受试者。方案为本项目本地冻结，未作第三方预注册。

## 核对公开结果

在仓库根目录按主页面安装并激活 Python 环境。以下命令只读取公开的派生数据与模型，无需下载波形或训练模型。

```powershell
python -m unittest discover -s tests -p test_closing.py
python closing_demo.py
```

打开 ECGInspect-Results.html 浏览 41 批数据。CSV 的 events 为参考错误次数，fixed、bounded、protected 为各队列覆盖次数，后缀 _n 为选中片段数，_invalid 为其中不计分的片段数。记录号按字符串读取，以保留前导零。固定与两种约束分配都复用三个计数网络的双极性平均分数。每个数据库独立按整批配对重抽样一万次，每次用合计覆盖数之差除以合计错误数，取 2.5% 与 97.5% 分位数。报告中的 ci 使用比例单位。

### 逐条核对两个比较

- 对照固定分配。按库筛选 `protected_n < fixed_n` 的记录，再保留 `fixed > 0`。长程 ST 从 46 条缩至 16 条，长程房颤从 48 条缩至 27 条。对照 lock.json 可见，同一记录的短队列均为长队列的前缀。其余记录即使总覆盖没有减少，也不能据此判断保护规则有效。
- 对照普通保底。对房颤库逐条计算 `protected - bounded`，正值合计 13，负值合计 −250。这个事后分解说明净差由谁承担，不能解读为保护分配相对固定分配的损失。

## 从公开信号复算

在全新的源码目录下运行以下步骤。前两条命令准备既有数据索引和信号，后续按字节范围获取新时段。需要联网和支持分段响应的数据源。已有 runtime/closing/lock.json 时脚本拒绝覆盖，请另用干净副本。

```powershell
python ltst_fetch.py
python ltaf_fetch.py
python closing_fetch.py st
python closing_fetch.py af
python closing_input.py st
python closing_input.py af
python closing_study.py predict
python -c "import ltst_fetch,ltaf_fetch;ltst_fetch.files(labels=True,download=True);ltaf_fetch.files(labels=True,download=True)"
python closing_study.py score
```

predict 先封存队列，score 核对输入及队列后才读取参考标记。输出在 runtime/closing/，与本目录的发布快照分开。对比 records.csv 和 results.json 中的 results 字段，时间戳及其关联的文件指纹可能不同。覆盖次数是按参考标记离线计分，无法推断真实复核时长或诊断获益。0.05 是模型分数阈值，不代表风险概率或实际损失上限。
