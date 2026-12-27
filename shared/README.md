# shared/：模块间共享数据

字段含义、复核规则、本次工单与各模块待办，见仓库根目录的 [数据接口对齐说明.md](../数据接口对齐说明.md)。

| 路径 | 提供方 | 内容 |
|---|---|---|
| `work_orders.json` | 感知 | 融合后的工单 |
| `facility_ranking.json` | 感知 | 同一设施内的严重程度比较 |
| `plan.json` | 调度 | 未来 7 晚的排班 |
| `traffic.json` | 调度 | 车流负荷与延误参数 |
| `weather.json` | 调度 | 降雨上限、设定的降雨和天气预报 |
| `facilities.json` | 调度 | 设施名称与不能同夜封道的设施 |
| `region_map.json` | 感知 | 设施、道路、黄浦江和地标的位置（GeoJSON）。数据来自 © OpenStreetMap contributors，采用 ODbL 1.0 许可 |
| `evidence/` | 感知 | 证据图、录音与离线查看页 `evidence/index.html` |

校验：

```powershell
python -m perception.schema.validate shared/work_orders.json
python -m scheduling.plan --check
```
