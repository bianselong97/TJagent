# 调度与交通影响评估

读取感知模块的工单，结合地图、交通和天气，给出未来 7 晚的排班 `shared/plan.json`。只使用 Python 标准库，不需要安装依赖。

## 使用

在仓库根目录运行：

```powershell
python -m scheduling.plan
```

| 命令 | 作用 |
|---|---|
| `python -m scheduling.plan` | 从今晚开始排 7 晚，写入 `shared/plan.json`；`--start` 指定日期，`--crew` 指定每晚作业数 |
| `python -m scheduling.plan --check` | 逐条检查 `shared/plan.json` 是否符合规则 |
| `python -m scheduling.region` | 列出绕行路线和不能同夜封道的设施，核对 `facilities.json`；`--write` 按地图更新 |
| `python -m scheduling.weather` | 查询上海未来 16 天的降雨预报，写入 `shared/weather.json`；`--clear` 恢复为设定的降雨情景 |
| `python -m scheduling.evaluate` | 与简单排法比较，检查临时变化，并与整数规划核对，约 15 秒 |
| `python -m unittest scheduling.test_scheduling` | 单元测试 |

启动前端后，本机服务在每次打开页面时重新计算排班，起始日期总是当天，不需要手动更新 `plan.json`。

## 流程

1. **地理关系**（`region.py`）：按路网求最短路径，得到设施之间的距离和封道后的绕行路线。相距不超过 1.2 km、互为绕行路线，或绕行同一条过江通道的设施，不能同夜封道。
2. **候选窗口**（`plan.py`）：每天 00:00–05:00；这段时间内最大的小时降雨量超过 2 mm 时，当夜不作业。
3. **交通影响**（`solver.py`）：用 BPR 函数估算封道后每辆车增加的通行时间。
4. **协调**（`solver.py`）：在每晚作业数、同夜冲突和施工次序的约束下，求总代价最小的排班。
5. **输出与校验**（`plan.py`）：写出时间、封道车道数、延误、理由和复核要点，再用单独的程序逐条检查。

### 延误

$$\Delta t = t_0\,\alpha\left[\left(\frac{n}{n-m}x\right)^{\beta} - x^{\beta}\right]$$

$x$ 为流量与通行能力之比，$n$ 为车道数，$m$ 为封闭的车道数，$\alpha=0.15$，$\beta=4$。$x$ 等于设施负荷乘以星期系数，取值在 `shared/traffic.json`。

### 总代价

| 部分 | 计算 |
|---|---|
| 延误 | 上式，单位为分钟 |
| 拖延 | 每推迟一晚加 0.6 × 严重度；48 小时内的高风险作业不计 |
| 超期 | 高风险作业超过 48 小时，每晚加 1000 ×（0.5 + 严重度） |
| 改动 | 重排时，每移动一项作业加 3 |
| 不排入 | 高风险 100,000，中风险和第 2 次施工 10,000，低风险 40 |

一晚最多把严重度降低 0.5，因此严重度达到 0.70 的工单分两次施工，第 2 次在第 1 次之后。

### 求解

分支限界法：按严重度从高到低安排作业，“已有代价 + 剩余作业的下界”不低于当前最好结果时停止。下界用拉格朗日松弛计算；到达过的相同状态只保留代价最小的一条。结果是总代价最小的排班。

找不到满足全部规则的排班时，程序列出不能按期完成的作业，不写入文件；页面会列出办法，由用户选择。

## 检验结果

以 2026-12-24（周四）开始的一周为例，用 `python -m scheduling.evaluate --start 2026-12-24` 复现：

| 项目 | 结果 |
|---|---|
| 排入 | 10 张工单中的 8 张，4 张高风险工单都在 48 小时内开始施工；未排入的 W007、W010 为低风险 |
| 平均延误 | 2.28 分钟 |
| 每晚 3 个作业 | 10 张全部排入 |
| 任意加两条“某设施某晚不能封道” | 378 种中 362 种有解；整体搜索全部找到，按严重度依次排只找到 253 种（70%），另外两种简单排法为 0 |
| 临时变化 | 16 种变化平均移动 3.7 项作业，不计改动代价时为 4.6 项 |
| 与整数规划核对 | 300 个随机案例，总代价全部一致 |

页面 `src/ui/web/index.html` 内有一份规则相同的求解程序，用于对话中的即时重排和没有本机服务的单文件演示页。修改规则或代价时，两处要一起改。

## 数据文件

| 文件 | 字段 |
|---|---|
| `shared/traffic.json` | `load` 各设施的流量与通行能力之比；`weekday_factor` 从周一到周日的系数，按施工当天早晨计；`free_flow_min` 自由流通行时间；`lanes`、`lanes_closed`；`alpha`、`beta` |
| `shared/weather.json` | `limit_mm_h` 降雨上限；`scenario_mm_h` 设定的 7 晚降雨；`forecast` 预报，覆盖全部 7 晚时代替设定值 |
| `shared/facilities.json` | 设施编号、类型、名称和 `neighbors`（不能同夜封道的设施） |
| `shared/plan.json` | 每条为一次施工：`order_id`、`visit`、`start`、`end`、`lanes_closed`、`est_delay_min`、`reasons`、`review_points` |

更换车流数据时只需修改 `traffic.json`，Python 和页面同时生效。
