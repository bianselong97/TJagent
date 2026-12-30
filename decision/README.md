# 沪衡 · 跨设施养护窗口协同决策系统（Decision Module）

面向《异构数据融合》课程项目《沪衡：跨设施养护窗口协同智能体》，本模块独立实现**决策与协调层**完整程序，覆盖上海黄浦江核心段四处基础设施（西藏南路隧道 `T1`、南浦大桥 `B1`、卢浦大桥 `B2`、内环高架 `E1`）的多源工单 7 晚最优养护窗口排班、动态重排、独立规则校验、中文可解释性与 REST API 服务。

核心算法层仅使用 **Python 3.11+ 标准库**（零重型依赖），同时提供完整 **FastAPI** 接口定义（未安装 `fastapi`/`uvicorn` 时自动回退为同路由标准库 HTTP 服务）。

---

## 目录结构

```text
├── shared/                      # 模块间共享数据契约（与 TJagent/shared 完全兼容）
│   ├── facilities.json          # 4 处设施与空间冲突邻接关系
│   ├── work_orders.json         # 感知层输出的 10 条融合工单（W001–W010）
│   ├── traffic.json             # BPR 交通流延误参数与星期系数
│   ├── weather.json             # 降雨上限（2 mm/h）、7 晚情景与预报缓存
│   ├── region_map.json          # 上海黄浦江核心段 OSM 路网 GeoJSON
│   ├── facility_ranking.json    # 同设施内工单优先级比较
│   └── plan.json                # 决策层生成的 7 晚协同排班表
├── decision/                    # 决策与协调核心包
│   ├── models.py                # 领域数据模型与决策偏好权重配置
│   ├── spatial.py               # OSM 路网最短路绕行与跨设施冲突分析
│   ├── traffic.py               # BPR 封道通行延误估算模型
│   ├── weather.py               # 夜间降雨解析与 Open-Meteo 16 天预报接入
│   ├── solver.py                # 精确分支限界（B&B + 拉格朗日对偶下界）多阶段求解器
│   ├── validator.py             # 独立于求解器的硬约束逐条校验器
│   ├── explainer.py             # 排班理由、复核要点、变更对照与因果解释生成
│   ├── engine.py                # 决策会话编排、三类动态重排、无解恢复探测与决策分析
│   ├── io.py                    # 共享 JSON 读写与场景装配
│   ├── api.py                   # FastAPI 接口服务 + 零依赖标准库 HTTP 回退服务
│   └── cli.py                   # 命令行工具与 Poster 四阶段演示脚本
├── tests/
│   └── test_decision.py         # 单元测试、暴力枚举最优性交叉验证与 HTTP 端到端测试
└── requirements.txt             # 可选 Web 依赖（fastapi / uvicorn / pydantic）
```

---

## 决策建模与算法说明

### 1. 空间冲突与绕行规则（`decision/spatial.py`）
基于 `shared/region_map.json` 构建平面投影路网图，对每处设施求封道后的最短绕行路径（Dijkstra）。满足以下任一条件的两处设施不得同夜封道：
1. 沿道路最短距离 $\le 1.2\text{ km}$（如南浦大桥/卢浦大桥与内环高架分别相距 1.1 km、0.9 km）；
2. 一处封道后的绕行路径直接经过另一处（如南浦大桥封道绕行西藏南路隧道，多走 6.5 km）；
3. 两处封道后的绕行路径共用同一条过江通道（如西藏南路隧道与卢浦大桥均绕行打浦路隧道）。

### 2. BPR 交通延误模型（`decision/traffic.py`）
采用标准 BPR 路阻函数，封道 $m$ 条（共 $n$ 条）车道时通行能力缩减为 $(n-m)/n$，单车额外延误为：

$$\Delta t = t_0 \cdot \alpha \left[\left(\frac{n}{n-m} x\right)^{\beta} - x^{\beta}\right], \quad x = \text{load}_f \cdot \text{weekday\_factor}_d$$

默认参数：$t_0 = 12\text{ min}, \alpha = 0.15, \beta = 4, n = 2, m = 1$。

### 3. 多阶段施工与施工反馈续排（`decision/solver.py`）
- 单晚施工最多降低严重度 `0.50`：严重度 $\ge 0.70$ 的高风险工单自动拆分为第 1 次（48 小时内动工）与第 2 次（严格在第 1 次之后、7 天内完成）；
- 支持**任意次数续排（3 次及以上）**：通过 `ConstructionFeedback` 登记某次施工后的实际剩余严重度（如 `W008` 第 1 次后仍为 `0.85`），自动锁定已完成次序、按高风险紧迫度触发第 2 次续排并衍生第 3 次施工；
- 支持**按晚独立作业队上限**（`crew_overrides`），兼容全局增员与局部单晚/双晚精准增员。

### 4. 精确约束优化求解（`decision/solver.py`）
采用**分支限界法（Branch-and-Bound）+ 拉格朗日对偶松弛下界 + 冲突等价类状态记忆化**：
- 按拓扑依赖与紧迫度优先分支，保证任意多阶段链均满足前置约束；
- 对每晚异构作业队容量 `cap[n]` 通过次梯度上升计算非负对偶价格 $\lambda_n \ge 0$，实时裁剪劣于当前最优解的分支；
- 目标函数支持四套决策偏好配置：`balanced`、`delay_first`、`risk_first`、`stability_first`；
- 重排时对变动既有工单计入扰动惩罚 `change_penalty`，最小化对原排班的连锁冲击。

### 5. 无解诊断与自动恢复建议（`decision/engine.py`）
当新增约束、突发高风险工单或施工未修好导致无完全可行解时，自动列出超期/受阻任务，并按“最小作业队干预成本”自动探测并验证恢复方案（单晚增配 1 队 → 双晚增配 1 队 → 解除单条临时禁封 → 全局增配 1 队）。

---

## 快速开始

### 运行测试
```powershell
python -m unittest discover -s tests -v
```

### 命令行使用
```powershell
# 生成 2026-12-24 起 7 晚最优排班并写入 shared/plan.json
python -m decision.cli plan --start 2026-12-24 --write

# 独立校验 shared/plan.json 是否满足全部硬约束
python -m decision.cli check --start 2026-12-24

# 运行 Poster《沪衡》四阶段完整演示（初始排班 → 禁封重排 → W010新数据 → W008施工反馈3次续排）
python -m decision.cli demo

# 加约束重排（周五晚南浦大桥 B1 不封道）
python -m decision.cli replan --start 2026-12-24 --block B1:1

# 施工反馈续排（W008 第1次后仍为 0.85 高风险，自动采纳最优恢复方案）
python -m decision.cli replan --start 2026-12-24 --feedback W008:1:0.85:未修好 --auto-recover

# 查询单条工单证据与排班解释 / 列出全部需复核项
python -m decision.cli explain W004 --start 2026-12-24
python -m decision.cli reviews --start 2026-12-24

# 查看 OSM 路网绕行冲突 / 降雨情景 / 决策偏好对比
python -m decision.cli region
python -m decision.cli weather --start 2026-12-24
python -m decision.cli analyze --start 2026-12-24 --kind preferences
```

### 启动 HTTP / FastAPI 服务
```powershell
# 方式 1：直接启动（若已安装 fastapi+uvicorn 则自动启用 Swagger UI，否则启动零依赖标准库服务）
python -m decision.cli serve --host 127.0.0.1 --port 8000 --start 2026-12-24

# 方式 2：安装可选依赖后使用 uvicorn 启动 FastAPI（含 /docs 交互文档）
pip install -r requirements.txt
uvicorn decision.api:app --host 127.0.0.1 --port 8000 --reload
```

### 主要 REST API 路由
| 方法与路径 | 功能说明 |
|---|---|
| `GET /health`、`GET /state` | 服务健康检查与当前约束会话快照 |
| `GET /plan`、`POST /plan` | 获取或重新计算 7 晚最优排班（含 KPI、校验与解释） |
| `GET /shared/plan.json` | 直接返回与 `shared/plan.json` 格式一致的排班数组（兼容前端） |
| `POST /validate` | 对给定排班数组执行独立规则校验 |
| `POST /replan/constraint` | 场景 1：加/减封道约束、调整作业队、覆盖降雨或切换偏好重排 |
| `POST /replan/work-order` | 场景 2：接入新增或更新后的感知工单数据重排（支持 `auto_recover`） |
| `POST /replan/feedback` | 场景 3：登记施工结果反馈并触发第 3 次及后续续排 |
| `POST /reset` | 重置会话约束至基线状态 |
| `GET /orders/{order_id}/explain` | 解释单条工单的多源证据、复核原因与排班理由 |
| `GET /reviews` | 按优先级列出全部需人工复核工单 |
| `GET /region/conflicts` | 返回 OSM 路网绕行距离与设施冲突矩阵 |
| `GET /analysis/postponement` | 改期代价敏感性分析 |
| `GET /analysis/contingencies` | 突发暴雨与作业队减员应急预案分析 |
| `GET /analysis/preferences` | 四种决策偏好方案横向对比 |
