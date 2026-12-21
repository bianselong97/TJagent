# 前端页面

四个页面：智能体对话（排班可切换格子与明细）、工单队列与人工复核、场景与工单、接口数据。不需要安装前端框架，Python 3.10 以上即可打开。

## 启动

双击仓库根目录的 `启动前端.bat`，或在仓库根目录运行：

```powershell
python -m perception.serve
```

浏览器会打开 http://127.0.0.1:8765 。页面必须通过这个服务打开，直接双击 `index.html` 无法读取数据。

没有识别模型的电脑也能使用排班、复核和工单 JSON 导入；上传照片、录音、敲击回波和振动数据需要先按 [perception/README.md](../../perception/README.md) 准备环境和模型。

## 数据来源

| 文件 | 用途 |
|---|---|
| `shared/work_orders.json` | 工单（感知） |
| `shared/facility_ranking.json` | 同一设施内的严重程度比较（感知） |
| `shared/facilities.json` | 设施名称与相邻关系 |
| `shared/evidence/` | 证据图与录音 |
| `shared/plan.json` | 排班（协调，尚未提供） |

**`plan.json` 的采用条件**：字段符合约定，开始日期在今天之后，作业在 00:00–05:00 内，高风险 48 小时内、中风险 7 天内排入，每晚不超过 2 个作业，相邻设施不同夜。任何一条不满足时，页面改用内置排班，并在排班表下方写明原因。用户在页面内加入约束后，由内置排班重新计算，可在“接口数据”页导出 `plan.json`。

页面不改动 `shared/`。约束、复核结论和上传的工单保存在 `runtime/session.json`（不入库），刷新或重启后恢复；`shared/` 中的工单、设施或排班更新后，这些内容会清除。

## 文件

| 文件 | 内容 |
|---|---|
| `web/index.html` `web/style.css` `web/app.js` | 页面 |
| `web/cases.json` | 裂缝与风机异响比较所用的真实测试样本评分 |
| `../../perception/serve.py` | 本机服务，测试：`python -m unittest perception.test_serve` |

## 目前的限制

- 指令由关键词规则识别，尚未接入大模型
- 内置排班是简化程序，最多 16 张工单；降雨、车流和延误为示意值
