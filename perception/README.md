# 感知融合模块（perception）

本模块融合视觉、听觉、振动三类异构监测数据，为每条巡检工单输出缺陷严重度、置信度和是否需要人工复核，结果写入 `work_orders.json`，供协调层排程使用。

```
视觉 SDNET2018 裂缝图像 ──────► ResNet18 分类器 ──┐
听觉 DCASE 2020 风机录音 ─────► 频谱偏离检测 ─────┤
     IE2020 混凝土敲击回波 ───► 频带能量分类 ─────┼──► D-S 证据融合 ──► work_orders.json
振动 KW51 桥梁模态频率 ───────► 温度修正 + 偏离 ──┤     （严重度、置信度、复核标记）
     UORED-VAFCLS 风机轴承 ───► 高频振动分类 ─────┘
```

隧道与桥梁的工单至少有两类来源，其中 5 条有三类。听觉和振动各有两种来源，按检测对象使用：风机录音与轴承振动用于风机，敲击回波用于混凝土，模态频率用于桥梁整体。每种来源单独标定可靠度。

> **模拟映射声明**：三类数据来自不同国家、不同结构物的公开数据集。`data/mapping.csv` 把公开样本人为分配给虚拟设施（T1 隧道、B1/B2 桥、E1 高架）和工单，用于模拟同一设施的多源同步监测，**并非真实同源数据**。演示与报告中须如实说明。

## 目录结构

```
perception/
├── README.md               本文件：安装、数据、训练、推理
├── requirements.txt        依赖（版本已固定）
├── setup_env.bat           Windows 一键安装脚本
├── paths.py                路径与随机种子（SEED = 42）
├── serve.py                本机服务：打开前端页面，并为上传功能提供模型推理
├── upload.py               上传文件的检查、打分与融合
├── run.py                  融合入口：生成并校验 work_orders.json
├── data/                   数据准备脚本、mapping.csv、orders.csv，详见 data/README.md
├── visual/                 视觉：数据集、ResNet18 训练与评估
├── audio/                  听觉：v2 频谱模型（默认）与 v1 自编码器，详见 audio/README.md
├── vibration/              振动：温度修正与证据打分
├── fusion/                 D-S 证据理论、融合、可靠度标定、消融与压力测试
├── evidence/               证据图与离线工单查看页
├── schema/                 work_orders.json 的 JSON Schema 与校验脚本
└── checkpoints/            模型权重（不入库，训练后生成）
```

`data/raw/`、`data/processed/`、`checkpoints/` 均被 `.gitignore` 排除，需要按下文下载或生成。

## 1. 环境安装

要求：Windows 10/11，Python 3.12，NVIDIA 显卡（CUDA 12.8，RTX 50 系列需要该版本）。推理和融合可以在 CPU 上运行，视觉模型训练建议使用 GPU。

**方式一：一键脚本（推荐）**

在仓库根目录 `TJagent` 中运行：

```powershell
.\perception\setup_env.bat
```

脚本会在仓库根目录创建 `.venv`，安装固定版本的 PyTorch（CUDA 12.8）及其余依赖，并在多个国内镜像间自动重试。若 `%USERPROFILE%\Downloads` 中已有对应的 PyTorch wheel 文件，会优先使用本地文件。脚本可重复运行，已安装的包会跳过。

**方式二：手动安装**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r perception\requirements.txt
```

安装完成后检查 GPU：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

下文的命令均在仓库根目录执行，`python` 指 `.venv` 中的解释器。可以先激活虚拟环境（`.\.venv\Scripts\Activate.ps1`），也可以把 `python` 替换为 `.\.venv\Scripts\python.exe`。

## 2. 下载数据

| 模态 | 数据集 | 需要的文件 | 大小 | 下载地址 | 放到 |
|---|---|---|---|---|---|
| 视觉 | SDNET2018 | `DATA_Maguire_20180517_ALL.zip` | 528 MB | https://digitalcommons.usu.edu/all_datasets/48/ | `perception/data/raw/visual/sdnet2018/` |
| 振动 | KW51 | `trackedmodes.zip`、`matlab-functions.zip`、`readme.txt` | 13 MB | https://zenodo.org/records/3745914 | `perception/data/raw/vibration/kw51/` |
| 听觉 | DCASE 2020 Task 2 开发集（风机） | `dev_data_fan.zip` | 1.35 GB | https://zenodo.org/records/3678171 | `perception/data/raw/audio/dcase2020_fan/` |

```powershell
python -m perception.data.verify_raw
```

5 个文件全部显示 `OK` 后再继续。许可证与引用格式见 [data/README.md](data/README.md#数据集)。

## 3. 从零复现全部结果

按顺序执行。耗时为 RTX 5060 Laptop、数据已解压时的实测值。

| 步骤 | 命令 | 作用 | 耗时 |
|---|---|---|---|
| 1 | `python -m perception.data.prepare_visual` | 解压 SDNET2018，按原图分组划分训练 / 验证 / 测试集 | 首次需解压约 5.6 万张图片 |
| 2 | `python -m perception.data.prepare_vibration` | 提取 KW51 逐小时模态频率与温度 | 数秒 |
| 3 | `python -m perception.vibration.correct_temperature` | 拟合温度—频率模型，计算残差与 z 分数 | 数秒 |
| 4 | `python -m perception.vibration.score` | 振动证据打分 | 数秒 |
| 5 | `python -m perception.visual.train` | 训练 ResNet18 裂缝分类器（10 轮） | 约 25 分钟 |
| 6 | `python -m perception.visual.score` | 视觉测试集评估与工单证据 | 约 35 秒 |
| 7 | `python -m perception.audio.train` | 拟合 v2 风机频谱模型 | 约 10 秒 |
| 8 | `python -m perception.audio.score` | 听觉测试集评估与工单证据 | 约 5 秒 |
| 8a | `python -m perception.audio.impact_echo` | 敲击回波模型：按试板留一评估，生成工单证据 | 约 5 秒 |
| 8b | `python -m perception.vibration.bearing` | 风机轴承模型：按轴承留一评估，生成工单证据 | 约 10 秒 |
| 9 | `python -m perception.fusion.ablation` | 标定各模态可靠度与融合参数，运行消融实验 | 数秒 |
| 10 | `python -m perception.fusion.stress` | 冲突、缺失与干扰压力测试 | 约 20 秒 |
| 11 | `python -m perception.evidence` | 绘制每条工单的证据图 | 约 10 秒 |
| 12 | `python -m perception.run` | D-S 融合与严重度计算，生成并校验工单，附证据图与离线查看页 | 1 秒内 |

说明：

- 第 5 步耗时较长，请在**独立的 PowerShell 窗口**中运行，避免编辑器或其他进程退出时连带中断训练。只想检查流程是否跑通，可以先运行 `python -m perception.visual.train --smoke`（2,000 张图片、2 轮，权重另存，不影响正式结果）
- 第 9 步生成的 `processed/fusion/reliability.json` 会被第 10、12 步自动读取。更换任一模态的模型后，需要重新运行第 9–12 步
- 听觉默认使用 v2 频谱模型。切换到旧版 v1 自编码器的方法见 [audio/README.md](audio/README.md)
- 同场景严重程度比较：第 12 步之前运行 `python -m perception.fusion.compare`，生成同类分位数参考、样本对检验和隧道对比样例。跳过时第 12 步仍会排序，但所有结论都标为“暂定”（两者都是低风险时除外）
- 第 10、11 步在 CPU 上重新推理所用样本，不重新拟合任何参数。跳过第 11 步时，第 12 步照常生成工单，只是不附证据图

## 4. 推理：只生成工单

已有模型权重（`checkpoints/visual_resnet18.pt`、`checkpoints/audio_spectral_v2.json`）时，不需要重新训练。完成第 1–4 步后，运行第 6、8–12 步（含 8a、8b）即可。推理加载本地权重，不需要联网。

输出写入 `perception/data/processed/fusion/`：

| 文件 | 内容 |
|---|---|
| `work_orders.json` | 交给协调层的工单（已通过 Schema 与复核规则校验） |
| `fusion_report.csv` | 每条工单的融合中间量：冲突系数 K、未知质量、信任度、似然度、校准前后的严重度、加权平均对照 |
| `reliability.json` | 各模态可靠度、分类别可靠度与严重度校准参数 |
| `ablation.csv` | 消融实验结果 |

确认结果无误后，发布到组内共享目录（同时复制证据图并生成 `shared/evidence/index.html`；证据图缺失时拒绝发布，可加 `--no-figures` 跳过）：

```powershell
python -m perception.run --out shared/work_orders.json
```

任一模态仍在使用占位分数时，脚本会拒绝写入 `shared/`；确需发布时加 `--allow-placeholder`。

单独校验某个工单文件：

```powershell
python -m perception.schema.validate shared/work_orders.json
```

### 证据查看页与压力测试

第 10–12 步的附加输出（与 `work_orders.json` 同在 `processed/fusion/` 下）：

| 文件 | 内容 |
|---|---|
| `evidence/index.html` | 离线工单查看页：异常概率、程度、严重度、置信度、复核原因、融合依据，以及每个来源的证据图（双击打开，无需联网） |
| `evidence/<工单>/<模态>.png` | 证据图。视觉：原图、Grad-CAM、暗纹候选区；听觉：波形、对数梅尔声谱、模型频点偏差，附原始 WAV；振动：温度修正后的分阶频移与逐小时变化幅度；敲击回波：波形与各频带能量；轴承：高频波形与试验轴承对比 |
| `robustness.csv` | 20 组压力测试：8 种三源状态组合、8 种来源缺失、4 种信号干扰 |
| `stress_samples.csv` | 压力测试所用样本及其干扰前后的分数 |

压力测试使用视觉、风机录音和桥梁振动三种来源，不含敲击回波与轴承振动。样本只从消融实验的评估半区抽样（视听各正常 64、异常 64 条，振动 136 个日窗口），按与工单相同的规则判定：异常概率 P ≥ 0.5 为检出，复核条件见下节（病害类型一条除外，模拟案例没有巡检描述）。干扰为图像高斯模糊（半径 3 像素）、音频白噪声（信噪比 10 dB）、振动屏蔽前 12 小时。

可选的 MATLAB 报告图（R2025b 验证，无需工具箱），在仓库根目录执行：

```matlab
addpath('perception/fusion'); plot_figures
```

输出 `processed/fusion/figures/` 下的 `01_severity`、`02_conflict`、`03_robustness`（PNG 与矢量 PDF）。

### 同场景严重程度比较

同一设施里的不同病害（例如衬砌裂缝与风机异响）是不同对象，不能互相印证，因此不做 D-S 融合，只在统一的严重度上排序（`fusion/compare.py`）：

| 尺度 | 算法 | 用途 |
|---|---|---|
| `severity` | P × D，D 以满分参考值归一化 | 决定顺序 |
| `severity_percentile` | P × Q，Q 为该程度在同类异常测试样本中的分位数 | 核对顺序是否依赖满分参考值 |

两种尺度顺序一致、严重度相差至少 0.10、双方置信度均不低于 0.60 时，结论为 `clear`，否则为 `tentative` 并给出原因。较严重的一方也低于 0.40 时为 `both_low`。

每组抽取 2,000 对真实测试样本：

| 样本对 | 只看异常概率：排序一致 / 打平 | P × D：排序一致 | 结论为 `clear` |
|---|---|---|---|
| 微小裂缝与明显异响 | 19.2% / 80.8% | 100% | 92.0% |
| 明显裂缝与轻微异响 | 98.1% / 1.9% | 100% | 100% |

“排序一致”指与测得的程度大小一致，概率与严重度按两位小数比较。第二组只有 15 张裂缝图像。公开数据没有“哪种病害更严重”的标注，所以这里检验的是规则是否一致，不是定级准确率。

### 上传文件并更新工单

`python -m perception.serve` 启动本机服务并打开前端页面，说明见 [src/ui/README.md](../src/ui/README.md)。上传的文件使用与 `perception.run` 相同的模型、融合参数和严重度规则，服务只监听 `127.0.0.1`。没有安装依赖或缺少模型时，页面仍可打开，只是不能识别上传的文件。

| 文件 | 要求 | 适用范围 |
|---|---|---|
| 图像 `.jpg` `.png` `.bmp` | 混凝土表面近景；整幅大图缩放后细裂缝可能漏检，会给出提示 | 除风机异响外的工单 |
| 风机录音 `.wav` | 10 秒、16 kHz、单声道，并指定风机编号（00、02、04、06），文件名含 `id_00` 时自动识别 | 隧道风机；W007 沿用风机代替水泵的设定 |
| 桥梁振动 `.csv` | 每小时一行，列为 `timestamp, t_air_c, f3_hz, f5_hz, f6_hz, f9_hz, f13_hz`；对最后 24 小时打分，建议附带前一天的数据用于霜冻判断 | 桥梁与高架 |
| 敲击回波 `.txt` | 两列数字（时间、振幅），200 kHz，2000 行 | 混凝土病害工单 |
| 轴承振动 `.mat` | 10 秒、42 kHz，第一列为加速度 | 隧道风机 |

- 只融合同一对象的证据：图像、敲击回波与桥梁振动合成一张裂缝工单，风机录音与轴承振动合成一张风机工单；写明工单号时，补充或替换该工单的对应来源
- 敲击回波和轴承振动的上传文件用全部样本训练的模型打分；已发布工单使用没见过该试板或轴承的模型，两者的分数可能略有差别
- 没有任何来源报警且异常概率低于 0.50 时，不新建工单
- 模型不能判断上传内容是否属于其识别范围，例如无法发现照片拍的不是混凝土
- 更新后的工单（含证据图和录音）保存在本机的 `runtime/session.json`，不写入 `shared/`，也不入库
- 测试：`python -m unittest perception.test_upload`（需要训练好的模型和原始数据），`python -m unittest perception.test_serve`（不需要模型）

## 5. 工单字段

| 字段 | 含义 |
|---|---|
| `severity` | 严重度 = 异常概率 P × 程度 D，0–1。P：D-S 融合的 Pignistic 概率经 Platt 缩放校准，0.5 为异常与正常的判定点。D：各来源程度量的最大值，满分参考值为暗纹面积占比 5%、听觉偏离 u = 2、频率变化 5%、轴承高频振动比健康中位数高 20 dB（课程演示假设，未经损伤标定）。分级：≥ 0.7 高，0.4–0.7 中，< 0.4 低 |
| `confidence` | `(1 − K) × (1 − 未知质量)`，K 为证据冲突系数。证据互相矛盾或普遍不确定时偏低 |
| `need_review` | 以下任一情况为 `true`：置信度 < 0.6；只有一种模态的证据；有来源报警（分数 ≥ 0.5）而异常概率或严重度 < 0.5；判为异常但程度为 0；巡检病害超出模型直接识别范围（剥落、坑槽、伸缩缝损伤、渗水）。复核原因见 `fusion_report.csv` 与查看页 |
| `evidence` | 各模态的分数（0–1，越高越异常）、说明与证据图路径 `figure`（相对工单文件所在目录）；没有该模态证据时为 `null` |
| `defect_type` | 取自巡检工单（`data/orders.csv`）。视觉模型只识别有无裂缝，不判断缺陷类型 |

## 6. 主要结果

| 模块 | 评估数据 | 主要指标 |
|---|---|---|
| 视觉 | SDNET2018 测试集 8,291 张（按原图划分，无泄漏） | 准确率 0.944，F1 0.783，ROC-AUC 0.938，召回率 0.711 |
| 听觉 v2 | DCASE 2020 风机评估半区 936 段 | 准确率 96.2%，召回率 96.3%，误报率 4.5%，平均 AUC 0.989 |
| 振动 | KW51 加固前后共 271 天 | 日窗口 AUC 0.996，变化检出准确率 0.993 |
| 敲击回波 | IE2020 共 2,016 条，8 块试板留一 | AUC 0.913，缺陷检出率 82.2%，误报率 12.9% |
| 风机轴承 | UORED-VAFCLS 共 60 段，20 个轴承留一 | AUC 0.948，故障检出率 85%，误报率 5%（1 / 20） |
| 融合：视觉 + 风机录音 + 桥梁振动 | 模拟案例 4,000 个（评估半区） | 准确率 0.995，召回率 0.990 |
| 融合：视觉 + 敲击回波 + 桥梁振动 | 同上 | 准确率 0.973，召回率 0.946 |
| 融合：风机录音 + 轴承振动 | 同上 | 准确率 0.967，召回率 0.974 |

融合结果基于模拟的多源案例（假设各模态误差相互独立），不能直接代表现场效果。各项指标的定义、划分方式、消融对比与局限详见 [data/README.md](data/README.md)。

## 7. 复现性

- 随机种子统一为 42（`paths.py`）
- `requirements.txt` 与 `setup_env.bat` 固定了生成报告结果时的库版本（Python 3.12.9）。在该环境下重跑第 1–4、6–9 步，所有结果文件与原结果逐字节一致
- 视觉训练（第 5 步）在 GPU 上不保证逐位可复现。要得到与报告完全相同的视觉指标，需要使用同一份 `visual_resnet18.pt`
- 更换数值库版本可能改变浮点运算的末位

## 8. 常见问题

**`OpenBLAS error: Memory allocation still failed`**
多个数据加载进程同时为多线程 BLAS 申请内存。训练和评估脚本已在开头把 `OPENBLAS_NUM_THREADS` 等变量设为 1；若在自己的脚本中调用，也请在导入 numpy 之前设置。

**训练中途被终止**
从编辑器或助手工具启动的训练，会随它们一起退出。请在独立的 PowerShell 窗口中运行训练命令。

**`git push` 失败，或提示不是 Git 仓库**
确认当前目录是仓库根目录 `TJagent`，而不是 `C:\Windows\system32` 等默认位置。

**`run.py` 拒绝写入 `shared/`**
仍有模态在使用占位分数。先完成对应模态的评估步骤；确需发布时加 `--allow-placeholder`。

**更换模型后工单结果没有变化**
融合参数缓存在 `processed/fusion/reliability.json` 中，需要重新运行 `python -m perception.fusion.ablation`。

## 更多文档

- [data/README.md](data/README.md)：数据集、预处理、各模型方法与指标、可靠度标定、消融实验、已知限制
- [audio/README.md](audio/README.md)：听觉 v1 / v2 对比与版本切换
- [../数据接口对齐说明.md](../数据接口对齐说明.md)：与协调、前端的接口约定与待办
- [CHECKLIST.md](CHECKLIST.md)：感知模块任务清单
