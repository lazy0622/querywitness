# QueryWitness：有据可查的问数 Agent

业务人员用自然语言问数，Agent 自己探索数据库、写 SQL、执行验证，再用多次采样的执行结果投票给出答案。每个答案都附带 SQL、执行结果和置信度，置信度不够时自动转人工复核，不把“看起来对”的错误答案直接交给用户。

**[在线演示](https://lazy0622.github.io/querywitness/)** · [实验细节与复现](docs/experiments.md) · [公开结果摘要](docs/results/README.md)

![问数演示台：净销售额问题 5 次采样只有 3 票一致，转人工复核](docs/screenshot.png)

**一分钟核查**：[口径对齐后直接返回](https://lazy0622.github.io/querywitness/#business-1) · [采样分歧转人工](https://lazy0622.github.io/querywitness/#business-2) · [“销售额”歧义，生成前暂停](https://lazy0622.github.io/querywitness/#business-3) · [5 票全一致但答错的反例](https://lazy0622.github.io/querywitness/#59)。中文业务场景用合成电商库演示流程，不报准确率；量化结果只来自 BIRD。

## 效果

BIRD Mini-Dev 500 题（SQLite，challenging 占 460 题），同一本地模型 Qwen3.6-35B-A3B（AWQ，vLLM 部署），执行准确率（EX）：

| 方法 | EX |
| --- | ---: |
| 官方单轮提示基线 | 27.4% |
| 工具调用 Agent（初版） | 38.4% |
| + 结构骨架、步数预算控制 | **45.8%** |
| + 5 次采样执行结果投票 | **51.2%** |

- 步数预算控制让撞上限的题从 127 降到 20；原来撞上限的 127 题里，47 题由错转对、4 题由对转错。单次运行整体 85 题由错转对、48 题由对转错，双侧精确 McNemar p = 0.0017。
- 投票相对同配置单次运行 56 题由错转对、29 题由对转错，p = 0.0045。
- 一致性作为置信度：AUC 0.68。5 票中至少 4 票结果相同才自动放行，41% 的题转人工，自动放行的题准确率 62.7%。
- 放行门槛可调：门槛越高，自动放行越少、放行题越准。下图由 `python scripts/vote_threshold.py` 从 500 题的逐题结果重算。

  ![放行门槛取舍](docs/results/vote_threshold.svg)

  | 放行门槛 | 自动放行 | 放行题准确率 |
  | --- | ---: | ---: |
  | ≥3/5 票一致 | 399 题（79.8%） | 56.9% |
  | ≥4/5 票一致（问数台默认） | 295 题（59.0%） | 62.7% |
  | 5/5 票一致 | 203 题（40.6%） | 66.0% |
- 在线早停在胜出样本和放行决定都确定后才停止。按在线调度回放 Run C 的 500 题，胜者、决定和理由均与跑满五个样本一致，平均用 4.450 个样本，节省 11.00%。

## 设计

```mermaid
flowchart LR
    Q[自然语言问题] --> S[全库结构骨架<br/>表、列、主外键]
    S --> L{工具调用循环<br/>8 步预算}
    L -->|探索| T[list_tables / describe_table<br/>search_values / inspect_columns]
    L -->|试跑| R[run_sql<br/>只读执行 + 扇出守卫]
    T --> L
    R --> L
    L -->|第 8 步只能提交| P[submit_sql]
    P --> V[5 路并行采样<br/>按执行结果分组投票]
    V --> D{一致性 ≥ 0.8<br/>且无风险信号}
    D -->|是| A[自动放行<br/>答案 + SQL + 结果]
    D -->|否| H[转人工复核<br/>附分歧候选]
```

1. **自写工具调用循环。** 6 个工具覆盖查表、看列、搜值、批量查看列的空值和取值分布、试跑 SQL、提交。开局直接给出全库结构骨架（列名、类型、主外键，宽表按编号折叠，最大的库约 1,600 token），把探索步数留给真正需要确认的取值。
2. **步数预算控制。** 第 8 步用 `tool_choice` 只开放 `submit_sql`，模型不能再跑探索查询；提交的 SQL 报错时把错误回传一次让它改；兜底时优先选最近一条成功、非空、无守卫告警的查询，排除 `SELECT *` 和题意没要求的 `LIMIT` 探索查询。
3. **JOIN 扇出守卫。** 根据 SQLite 声明的主外键推断一对多关系，发现父表的 `SUM`、`COUNT(列)` 可能被多侧重复计数时提醒 Agent 自查。在 500 条标准答案 SQL 上误报 3 条（0.6%）。
4. **执行结果投票与置信路由。** 5 个样本并行运行，按完整执行结果（而不是 SQL 文本）分组投票，最大组占比就是一致性。选中样本执行失败、撞上限、结果为空、命中守卫，或在线查询结果过大，都作为风险信号，直接转人工。
5. **只读安全边界。** SQLite authorizer 只允许读操作（写语句、多语句、`ATTACH`、扩展加载都会被拒绝），查询有超时；在线服务每个样本最多读 10,000 行、8 MiB。
6. **交付形态。** FastAPI + SSE 流式返回每一步工具调用和投票过程；静态页面支持离线回放；MCP 服务只开放一个只读工具 `ask_data`，以“待人工复核”标记需要审核的结果。

## 设计取舍

- **为什么用执行一致性做置信度。** 对比过让同一模型自评（logprob，AUC 0.56）和 0.8B 判别模型（AUC 0.57），执行一致性 AUC 更高，而且不需要额外模型。
- **5 倍 token 换准确率。** 投票每题约 5 倍 token；5 路并行，墙钟时延从 15.5 秒变为 19.5 秒。按在线调度回放时，早停每题平均减少 0.550 个样本。
- **一致不等于正确。** 演示里固定放了一个 5 票全一致但答案错误的反例。一致性只用来决定是否需要人看，不当作正确率。
- **检索规模。** 表结构骨架加按需搜值已覆盖生成阶段的 schema 和取值定位。字段与建议索引只有几千条以内，使用内存 BM25 和精确余弦即可，避免额外维护 Milvus 或 Elasticsearch。数据增长后可按库持久化索引，再按查询延迟与内存占用评估独立检索服务。

## 快速开始

```bash
python -m pip install -e ".[demo,test]"
python -m vsa.data                       # 下载 BIRD Mini-Dev 题目和 SQLite 数据库
python -m pytest -q
python -m http.server -d docs            # 离线回放演示
```

完整的评测命令、配置和逐项对照见 [实验细节与复现](docs/experiments.md)。

## 技术栈

Python、OpenAI 兼容工具调用接口、vLLM（本地部署 Qwen3.6-35B-A3B AWQ）、SQLite、sqlglot、FastAPI + SSE、MCP Python SDK；前端为原生 HTML / ES 模块 / SVG，无构建步骤。

## 演示与在线模式

静态页面默认打开「业务场景 · 中文电商」，也可切换到「BIRD 500 · 基准实测」。在线地址：https://lazy0622.github.io/querywitness/

![问数演示台截图](docs/screenshot.png)

本地回放可以直接用静态文件服务，也可以用 FastAPI 通过 SSE 回放同一份数据。命令从仓库根目录执行。

```bash
python -m pip install -e ".[demo,test]"
python -m http.server -d docs --bind 127.0.0.1
# 或在另一个端口运行 FastAPI
python -m uvicorn vsa.demo.app:app --host 127.0.0.1 --port 8081
```

FastAPI 通过 `GET /api/cases` 提供案例和本地数据库列表。`POST /api/ask` 接收 `{"question": "...", "db_id": "..."}`，返回 `step`、`sample_done`、`vote`、`decision` 和 `done` SSE 事件。中文电商库先发送 `metric_context` 事件。默认使用回放，附加 `?online=true` 可单次在线提问。回放按录制工具顺序发送选中样本的轨迹，再按样本编号发送五个结果。

为 FastAPI 进程设置 `VSA_VLLM_BASE_URL`（vLLM 的 OpenAI 兼容地址，以 `/v1` 结尾）后，可切换到在线提问。远程地址需要设置 `VLLM_API_KEY`，无需认证的远程端点可用 `EMPTY`。SQLite 快照默认读取 `data/`，可通过 `VSA_DATA_DIR` 指定其他本地快照。在线查询使用输入的问题和 Run C 的五样本设置。回放展示 BIRD 执行正确性，在线展示执行一致性。两种模式均将达到步数上限、执行失败、空结果或守卫命中的选中样本送审，其余结果需至少四票才能直接返回。在线查询的 SQL 结果最多读取 10,000 行、8 MiB，超限样本以“结果过大”退出投票。

页面在线提问先用 `POST /api/sessions` 创建会话，再向 `POST /api/sessions/{id}/ask` 发送问题和库名。业务口径冲突时，提交上一轮候选的 `metric_id` 可确认对应的冲突项，已确定的其他口径保留。一次最多支持 4 个已确定指标，超限时会在采样前提示拆分。确认占位的租期为 120 秒。租期内重试直接返回 HTTP 409，过期可接管同一冲突轮次。

会话只识别“只换时间”的续问。问题必须包含一个显式时间表达。去掉时间和空白后，只允许使用 `那`、`呢`、`换成`、`改成`、`看看`、`的`、`？`、`同样`、`也`，全半角问号等价。“那 9 月呢”“换成第三季度”“9 月的呢？”都会沿用上一轮选定口径和全部筛选条件，用上一轮的有效条件重算全局规则，Evidence 附上一轮摘要。其他表述均独立匹配口径，不附历史摘要。规则只能覆盖有限的改写句式，将开放改写作为新问题可避免把可能矛盾的旧条件带入 SQL 生成。

转人工且已有候选 SQL 时，`done` 事件带 `review_id`。用 `POST /api/reviews/{id}/approve` 或 `POST /api/reviews/{id}/reject` 处理，重复操作返回 HTTP 409。审批、审计和指标汇总都需要 `X-Reviewer-Token` 请求头，其值由服务端 `VSA_REVIEWER_TOKEN` 环境变量配置。请使用独立的随机 ASCII 令牌，仅发给审核人。未配置或验证失败时返回 HTTP 403，提问仍可使用。`GET /api/cases` 只发布 `reviewer_enabled` 开关，审核人可在页面输入令牌，页面仅在内存中保留。这是演示级的审核人身份，生产环境需要接入真实的身份系统。

采纳后的 SQL 参与同库、同口径版本、同表结构指纹的混合检索。同一检索范围内，问题、指标集合以及有效筛选条件和全局规则的指纹均相同时，保留最近一次采纳的 SQL。指纹规范化空白、全半角和有限的问句前缀，保留实际条件文字。召回同样校验该指纹，再要求双方的已确定口径有交集，或双方都没有口径。混合排序首位的记忆还须超过单文档 BM25 0.80 和余弦相似度 0.55。BM25 的排序仍使用全候选集，验收门槛按该候选自身计算，避免重复词项随记忆增多而压低门槛分。命中时在 Evidence 末尾附一条 SQL，问数照常采样、投票和过守卫。这两个下限是演示中按小规模对照设置的保守初值。以“9 月净销售额”为单条记忆，词项哈希下相似问法“再查 9 月净销售额”约为 2.88 和 0.88，无关问法“今日商品销量”约为 0.29 和 0.10。在线记忆优先用本地缓存的 CPU 模型，未缓存时用确定性词项哈希向量。

`VSA_STATE_DB` 指定会话、审核和问数审计的 SQLite WAL 文件，默认为 `data/state.sqlite`。用 `GET /api/audit?limit=50` 查看近期问数，用 `GET /api/metrics/summary` 查看请求数、决策占比、平均耗时、平均样本数和早停节省量。服务进程以 `VSA_MAX_INFLIGHT` 限制同时运行的采样数，默认 5，其余采样排队。客户端断开后取消排队样本，已运行样本在模型调用边界退出。`VSA_EARLY_STOP=1` 启用早停，默认关闭。系统在胜者锁定后检查四票门槛。达到四票，或即使加上全部未完成样本也达不到四票时，才停止采样。实际票数与守卫提醒次数分别通过 `vote` 和 `done` 事件返回。关闭早停时，决策事件保留包含实际票数、有效样本不足和守卫提醒的详细理由。

重新导出和核对回放需要本地 BIRD 快照及 `runs/steplimit-c/`、`runs/steplimit-b/`、`runs/local-agent-v2-guard/` 和汇总报告。导出器用只读 SQLite 重新执行选中 SQL。

```bash
python scripts/export_demo.py
python scripts/export_demo.py --check
python -m pytest -q
```

发布前在仓库根目录运行公开文件检查。检查通过后，按常规方式暂存回放包 `docs/data/cases.json`，并选用 `docs/` 作为 GitHub Pages 根目录。

```bash
python scripts/check_public.py
```

检查器会扫描待发布文件，并在内存中比对环境变量及本地 `.env` 文件中发现的密钥。若密钥放在其他环境配置文件中，设置 `VSA_SECRET_FILE` 指向该文件。

## 业务口径

运营看支付 GMV 时按支付时间归期，含运费、不扣退款。财务看净销售额时按支付时间统计扣除运费的实付，再按退款时间扣除当期批准的退款。两者都可能叫“销售额”。合成数据演示，不报准确率。

[中文电商口径文件](src/vsa/glossary/cn_ecommerce.json) 随包发布，包含版本、来源、全局规则、指标定义和 SQL 约束。每项指标还定义别名、涉及的表和时间口径。脚本生成的合成数据覆盖 2026 年 7–10 月，金额以整数分入库。

系统先对问题做 Unicode NFKC 规范化、去空白并统一小写，再优先匹配较长的别名。“净销售额”直接命中财务口径，“销售额”会结合“运营”或“财务”等词消歧；已命中别名里的字（如“净销售额”的“净”）不替另一个“销售额”选口径。仍有多个候选时，系统在生成 SQL 前暂停并请用户确认。问题里写明的年月或季度超出口径文件声明的数据覆盖期时，系统同样在生成前暂停，避免把“数据未同步”报成“业绩为零”。未命中时沿用五次采样和一致性阈值。订单和退款默认剔除内部测试账号，显式提到“测试账号”或“压测”时跳过该规则。

确定性词典规则决定口径命中与冲突，可追溯具体命中词和消歧结果。采样共享已匹配或已确认的口径定义。会话接口的确定性匹配未命中时，BM25 至多展示三条可能相关的口径，供用户参考。这些建议保持独立于 Evidence 和冲突判定。

在仓库根目录生成合成 SQLite 库和只含生成前暂停题（口径冲突、超出覆盖期）的回放包。FastAPI 启动后，本地生成的库会进入在线数据库下拉框。两个脚本均支持通过 `VSA_DATA_DIR` 或 `--data-dir` 选择数据目录。

```bash
python scripts/build_cn_ecommerce.py
python scripts/record_business.py --fixture
python scripts/record_business.py --check
```

设置 `VSA_VLLM_BASE_URL` 后，运行 `python scripts/record_business.py` 即可录制全部业务案例。原始事件记录写到 `runs/business-<日期>/`，静态页面使用 `docs/data/business_cases.json`。发布前运行 `python scripts/record_business.py --check` 和 `python scripts/check_public.py`。业务案例待录制时可继续查看 BIRD 回放。

## 字段检索评测

BIRD 字段说明支持 BM25、向量和 RRF 混合召回。CPU 嵌入使用 `BAAI/bge-small-en-v1.5` 的 Qdrant 量化 ONNX 版本，固定修订 `aa8f8b060edb00e03bfdd08813a2949946c8ba55`，运行库为 `fastembed==0.9.1`，首次下载模型约 67 MB。将官方 `minidev.zip` 与 `minidev.zip.sha256` 放入 `data/downloads/` 后运行下面的命令。

```bash
python -m pip install -e ".[demo,test,rag]"
python scripts/build_schema_docs.py
python scripts/eval_retrieval.py
python scripts/eval_retrieval.py --check
```

[字段检索结果](docs/results/retrieval.md)包含两种查询文本下的 Recall@5、Recall@10、Recall@20 和 MRR，以及各库全量列数、排除题数、下载包与题目集指纹。字段召回评测独立运行，Agent 生成仍使用全库结构骨架。

## MCP

启动命令为 `python -m vsa.mcp_server`。安装 `.[demo]` 后，在 Claude Desktop 或 Cursor 的 MCP 配置中加入以下内容，将 `command` 换成本地项目虚拟环境的 Python 绝对路径。

```json
{
  "mcpServers": {
    "querywitness": {
      "command": "/absolute/path/to/querywitness/.venv/bin/python",
      "args": ["-m", "vsa.mcp_server"]
    }
  }
}
```

Windows 的对应路径是 `C:\\path\\to\\querywitness\\.venv\\Scripts\\python.exe`（在 JSON 字符串内使用双反斜杠）。默认回放业务和 BIRD 数据包，可通过资源 `vsa://databases` 查看支持的数据库。`ask_data(question, database)` 接受录制案例的原始问题，业务案例使用中文。设置服务器配置项 `env.VSA_VLLM_BASE_URL` 即切换在线，并按上文设置认证与本地快照。MCP 每次调用独立问数，会话与审核通过 FastAPI 提供。

`ask_data` 返回决策、列名、至多前 20 行、SQL、支持票数与有效样本数、路由理由和轨迹 ID。业务案例还返回 `metric_context`，确定性规则检查口径冲突并以 `[待确认口径]` 列出候选。执行结果需要复核时，文本以 `[待人工复核]` 开头，并给出候选执行结果。找不到数据库或五次在线采样全部超时时，工具返回 `isError`。
