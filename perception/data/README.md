# 感知模块数据说明

## 重要声明：模拟映射

本项目使用的视觉、振动、听觉数据来自**不同国家、不同结构物**的公开数据集。
`mapping.csv` 将公开样本人为分配给虚拟设施（T1 隧道、B1/B2 桥、E1 高架）与工单，
用于模拟“同一设施的多源同步监测”。**这些数据并非真实同源数据**，演示与报告中须如实说明。

## 数据集

| 模态 | 数据集 | 使用的文件 | 大小 | 来源 | 许可证 |
|---|---|---|---|---|---|
| 视觉 | SDNET2018 | `DATA_Maguire_20180517_ALL.zip` | 528.3 MB | Utah State University，https://digitalcommons.usu.edu/all_datasets/48/ | 以数据集主页为准（待确认） |
| 振动 | KW51 railway bridge monitoring data | `trackedmodes.zip`、`matlab-functions.zip`、`readme.txt` | 12.9 MB | Zenodo 3745914，https://zenodo.org/records/3745914 | CC BY-NC-SA 4.0 |
| 听觉 | DCASE 2020 Task 2 Development Dataset（风机） | `dev_data_fan.zip` | 1354.8 MB | Zenodo 3678171，https://zenodo.org/records/3678171 | CC BY-NC-SA 4.0 |

引用：

- SDNET2018：Maguire, M., Dorafshan, S., Thomas, R. J. SDNET2018: A concrete crack image dataset for machine learning applications. Utah State University, 2018.
- KW51：Maes, K., Lombaert, G. Monitoring railway bridge KW51 before, during, and after retrofitting. ASCE Journal of Bridge Engineering, 2021.
- DCASE 2020 风机数据源自 MIMII：Purohit, H. et al. MIMII Dataset: Sound dataset for malfunctioning industrial machine investigation and inspection. DCASE Workshop, 2019.

## 目录结构

```
data/
├── raw/                      原始数据，不入库（.gitignore）
│   ├── visual/sdnet2018/
│   ├── vibration/kw51/
│   └── audio/dcase2020_fan/
├── processed/                预处理结果，不入库，可由脚本重新生成
│   ├── visual/sdnet2018_index.csv
│   └── vibration/
│       ├── kw51_modes.csv                  逐小时模态频率与温度
│       ├── kw51_residuals.csv              温度修正后的残差、z 分数、偏离指数
│       ├── temperature_model.json          温度模型系数
│       └── kw51_temperature_correction.png
├── mapping.csv               公开样本 → 设施 → 工单 的映射（入库）
├── verify_raw.py
├── prepare_visual.py
└── prepare_vibration.py
```

## 复现步骤

在仓库根目录执行：

1. 按上表下载文件，放入 `raw/` 对应目录（压缩包无需解压）
2. 校验完整性：`python -m perception.data.verify_raw`
3. 视觉预处理：`python -m perception.data.prepare_visual`
4. 振动预处理：`python -m perception.data.prepare_vibration`
5. 振动温度修正：`python -m perception.vibration.correct_temperature`
6. 振动证据打分：`python -m perception.vibration.score`

## 预处理说明

### 视觉（SDNET2018）

- 56,092 张 256×256 子图，切自 230 张原始照片；标签为有裂缝（1）/无裂缝（0），表面分为 deck、wall、pavement 三类
- **按原始照片分组**划分训练 / 验证 / 测试集（70/15/15，随机种子 42，按表面类型分层），避免同一照片的子图同时出现在训练集与测试集
- 划分结果：训练 161 张原图、验证 35 张、测试 34 张
- 设施映射：deck → 桥（B1、B2），wall → 隧道衬砌（T1），pavement → 高架路面（E1）

### 振动（KW51）

- 2018-10-01 至 2020-01-15 逐小时识别的 14 阶模态频率，共 11,328 小时
- 保留缺失率低于 20% 的 5 阶模态：f3（桥面横向）、f5、f6、f13（整体竖向）、f9（扭转）
- 按加固时间（2019-05-15 至 2019-09-27，取自作者提供的 `plot_trackedmodes.m`）标注 `before` / `during` / `after`
- 同时保留钢结构表面温度 `t_steel_c` 与气温 `t_air_c`，供后续温度修正使用
- 本项目将“加固引起的频率偏移”作为“结构状态改变”的示例信号，并非真实损伤

### 振动温度修正（`vibration/correct_temperature.py`）

- 时间划分：拟合期 2018-10-01 至 2019-03-31；留出期 2019-04-01 至 2019-05-14（均在加固前）
- 温度输入：6 小时滑动平均气温（钢结构温度在加固前缺失约 24%，且 2018-11-22 前无数据，故不采用）
- 冰冻期：过去 24 小时最低气温低于 0℃ 的时段，频率明显高于温度趋势（冬季尖峰），标记为 `frost`，不参与建模与评分
- 模型：每阶模态 `f = a + b·T6`，用拟合期非冰冻时段最小二乘拟合；残差除以稳健标准差（1.4826·MAD）得到 z 分数
- 偏离指数：每小时对可用模态的 z 分数取均方根
- 评估结果（非冰冻时段）：

| 指标 | 结果 |
|---|---|
| 留出期平均 RMS 误差（5 阶模态） | 修正前 11.1 mHz → 修正后 8.9 mHz |
| 偏离指数中位数 | 拟合期 0.93，留出期 1.00，加固中 22.2，加固后 8.4 |
| 偏离指数 > 3 的比例 | 拟合期 0.1%，留出期 0.1%，加固中 94%，加固后 100% |
| AUC（留出期 vs 加固中 / 加固后） | 0.9915 / 1.0000 |

- 局限：留出期 f6、f13 的 z 分数均值约 -0.7，存在轻微季节漂移；f3 对温度不敏感，修正后误差略有上升（5.76 → 5.93 mHz）；加固造成的频率变化远大于一般早期损伤，真实场景下的检出难度会更高

### 振动证据打分（`vibration/score.py`）

- 显著性门限：某阶模态 |z| ≥ 3 才视为发生变化，否则变化量记为 0
- 变化幅度：显著模态中温度修正后频率相对变化的最大绝对值（%），24 h 窗口取中位数
- 映射：S 形曲线，0% → 0.05，2.5% → 0.50，5% → 0.95（固有频率与刚度平方根成正比，频率变化 5% 约对应刚度变化 10%，视为严重）。锚点为工程假设，可在报告中说明并调整
- 冰冻时段占窗口一半以上、或有效小时少于 6 个时，返回“无法评估”（工单中该模态记为 `null`）
- 输出：`processed/vibration/vibration_evidence.json`，供融合模块读取
- 逐日评估（排除冰冻主导的日期）：

| 时期 | 天数 | 分数中位数 | ≥ 0.4 的比例 | ≥ 0.7 的比例 |
|---|---|---|---|---|
| 拟合期 | 148 | 0.05 | 0% | 0% |
| 留出期 | 42 | 0.05 | 0% | 0% |
| 加固中 | 135 | 0.88 | 84.4% | 66.7% |
| 加固后 | 95 | 0.38 | 18.9% | 0% |

- 频率上升（如加固后 f6 +2%）同样计为状态变化，备注中保留方向供人工判断

### 听觉（DCASE 2020 风机）

- 待下载完成后补充

## 已知限制

- SDNET2018 仅区分有无裂缝。工单中的 `spalling`、`pothole`、`joint_damage`、`water_leakage` 等类型无法由视觉模型直接识别；
  视觉 `score` 表示“表面裂缝证据强度”，`defect_type` 需要来自巡检工单或组内另行约定（待对齐）
- 公开数据的拍摄条件、结构类型与上海实际设施存在差异
