# shared/：模块间共享数据

字段含义、复核规则、本次工单与各模块待办，见仓库根目录的 [数据接口对齐说明.md](../数据接口对齐说明.md)。

| 路径 | 提供方 | 内容 |
|---|---|---|
| `work_orders.json` | 感知 | 融合后的工单 |
| `evidence/` | 感知 | 证据图、录音与离线查看页 `evidence/index.html` |

校验：

```powershell
python -m perception.schema.validate shared/work_orders.json
```
