# 实验细节与复现

本页记录全部实验配置、对照表和复现命令。项目概览见[仓库首页](../README.md)。

## 准备数据

需要 Python 3.10+。默认下载方式还需要本机 Docker。以下命令在仓库根目录运行。

```bash
python -m pip install -e ".[test]"
python -m vsa.data
```

下载器从 Hugging Face 的固定修订下载题目和已渲染的 SQLite 提示，并校验 SHA-256。题目包含 `question_id`、`db_id`、`question`、`evidence`、`SQL` 和 `difficulty`。SQLite 文件从官方 `20261009` 镜像的 `/bird/mini_dev/dev_databases` 提取，容器只用于复制文件。题目、提示和 11 个数据库保存在 `data/`，数据库共约 1.5 GB。[BIRD 数据卡（CC BY-SA 4.0）](https://huggingface.co/datasets/birdsql/bird_mini_dev) · [官方 SQLite 镜像](https://hub.docker.com/r/3036197201/bird-mini-dev-sqlite)

服务器上可设置 `HF_ENDPOINT=https://hf-mirror.com`，PowerShell 用 `$env:HF_ENDPOINT = 'https://hf-mirror.com'`。已有相同快照时可用 `python -m vsa.data --database-source /path/to/snapshot`，来源目录应有 `databases/<db_id>/<db_id>.sqlite`。

## 运行评测

默认连接当前机器的 `http://127.0.0.1:8000/v1`，模型名为 `qwen3.6-35b-a3b`。在 vLLM 服务器上从仓库根目录运行以下命令。Agent 需要 vLLM 启用自动工具选择，并配置与模型匹配的工具调用解析器。启用 API 认证时，把密钥写入进程环境变量 `VLLM_API_KEY`。[vLLM 工具调用文档](https://docs.vllm.ai/en/stable/features/tool_calling/)

部署本次实验使用的 Qwen AWQ 模型需要约 33 GiB 可用显存。请按所用环境配置模型路径和 vLLM 启动参数。

服务就绪后，在另一个终端从仓库根目录运行评测。

```bash
python -m vsa.evaluate --method baseline --workers 4 --output runs/qwen-baseline
python -m vsa.evaluate --method agent --guard off --workers 4 --output runs/qwen-agent
python -m vsa.evaluate --method agent --guard on --workers 4 --output runs/qwen-agent-guard
```

可用 `--ids 0,1,2` 或 `--limit 5` 选题。每个目录包含 `run_meta.json`、`predictions.jsonl` 和 `summary.json`。用相同代码、配置和题目重跑同一目录即可续跑。代码版本变化会触发续跑的指纹校验，跨版本运行请使用新的输出目录。延迟统计包含模型与 Agent 工具耗时，最终 EX 评分耗时单独于评测延迟。Agent 的 `run_sql` 超时 10 秒，返回前 20 行和总行数。评分独立执行预测和 gold SQL，合计超时 30 秒。

基线将官方逐题 `prompt` 字段原样作为唯一消息发送一次。在两条路径中，EX 都用完整 SQLite 结果的行元组集合做严格相等比较，忽略行序和重复行，保留列序。执行失败计错，浮点值使用 Python 精确相等。基线精度和 Agent 精度均使用本项目运行结果，数据卡的参考值见下表。[官方固定提示](https://huggingface.co/datasets/birdsql/bird_mini_dev/tree/5b256b5a9c17478f06ed6912612e9a14d17065c8/baseline_inference) · [官方 EX 判定 `calculate_ex`](https://github.com/bird-bench/mini_dev/blob/1c49a375e76c471e218564da3f4617513d33e371/evaluation/evaluation_ex.py) · [官方 SQLite 取数 `execute_sql`](https://github.com/bird-bench/mini_dev/blob/1c49a375e76c471e218564da3f4617513d33e371/evaluation/evaluation_utils.py)

### DeepSeek 与级联

将以下内容保存为 YAML 并通过 `--config /path/to/config.yaml` 传入。要单独使用 DeepSeek，把 `large` 的配置放到顶层 `model` 下，并将 `cascade.enabled` 设为 `false`。在进程环境里设置 `DEEPSEEK_API_KEY`。[DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion)

```yaml
model:
  provider: vllm
  name: qwen3.6-35b-a3b
  base_url: http://127.0.0.1:8000/v1
  api_key_env: VLLM_API_KEY
  prompt_per_million: 0.0
  completion_per_million: 0.0
cascade:
  enabled: true
  threshold: 0.8
  large:
    provider: deepseek
    name: deepseek-flash
    base_url: https://api.deepseek.com
    api_key_env: DEEPSEEK_API_KEY
    prompt_per_million: null
    completion_per_million: null
```

级联默认关闭。小模型的执行报错、空结果、守卫命中或步数到顶会直接升级。其他题使用同一 vLLM 模型做单 token 的 `yes/no` 裁决，以两种输出的 logprobs 估计置信度，缺失时按模型的回答取 0 或 1。可按同一币种填写每百万输入和输出 token 单价。上面的 `0.0` 表示只比较 API 费用时将本地模型按零计价，`null` 表示该价格未知。级联成本计入小模型生成、裁决和实际触发的大模型生成。要得到完整的大模型 EX 和成本，用相同题目独立运行大模型。[vLLM 结构化输出](https://docs.vllm.ai/en/stable/features/structured_outputs/)

## 扇出守卫

```bash
python -m vsa.guard_offline
python -m vsa.guard_offline --runs runs/qwen-agent-guard
python -m pytest
```

守卫以 SQLite 声明的外键与主键或唯一键推断关系。它在同一查询作用域检查经外键等值关联的原始表，提示可能被多侧重复的父表 `SUM`、`COUNT(列)`，包括度量表达式中的父表值。覆盖范围限于可由这些声明和 SQL 别名直接确认的关系。派生表的粒度、`COUNT(*)`、`COUNT(DISTINCT ...)` 与 `AVG` 都在范围之外。守卫给出提醒，是否改写由 Agent 结合题意判断。

500 条官方 gold SQL 中，核查确认守卫误报 3 条（0.60%）。核对现有快照后，#57 的格式和状态条件下每张匹配卡牌只有一条关联记录，#164 在 2012 年筛选后每支匹配球队只有一条记录，#205 的每个账户实际最多一笔贷款。

## 结果

四组实验均使用本地 Qwen3.6-35B-A3B AWQ 和相同的 500 道题，其中 simple 8 道、moderate 32 道、challenging 460 道。

| 方法 | 总体 EX | Simple EX | Moderate EX | Challenging EX | 平均时延（秒） | 平均输入 token | 撞步数上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方固定提示 baseline | 27.40% | 62.50% | 56.25% | 24.78% | 9.16 | 2,738.94 | 0 |
| Agent v1，守卫关 | 23.80% | 62.50% | 46.88% | 21.52% | 30.55 | 23,548.84 | 340 |
| Agent v2，守卫关 | 34.40% | 37.50% | 37.50% | 34.13% | 16.38 | 18,825.02 | 145 |
| Agent v2，守卫开 | 38.40% | 75.00% | 40.63% | 37.61% | 15.84 | 19,371.84 | 127 |

按题目 ID 对齐执行正确性，使用双侧精确 McNemar 检验。

| 配对比较 | 错 → 对 | 对 → 错 | p 值 |
| --- | ---: | ---: | ---: |
| v2 守卫关 → v2 守卫开 | 58 | 38 | 0.05191 |
| 官方固定提示 → v2 守卫关 | 95 | 60 | 0.00613 |

按 0.05 阈值，v2 相对固定提示基线的差异达到显著性。v2 守卫开关的 p 值略高于该阈值。

### 离线级联与判断器比较

回放 v2 守卫开的 500 条 SQLite 预测。两个后端使用相同的问题、预测 SQL 和已保存的执行结果。
规则直接升级 144 题，包括撞步数上限 127、执行错误 10、空结果 3 和守卫命中 4。其余 356 题交给判断器，以原评测的 EX 为真值。

| 判断器（阈值 0.80） | 规则升级 | 判断器升级 | 保留 | 升级比例 | 保留题 EX | 升级题中错题比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen logprob | 144 | 276 | 80 | 84.00% | 44/80 （55.00%） | 272/420 （64.76%） |
| Jev-Style 0.8B v3 | 144 | 132 | 224 | 55.20% | 125/224 （55.80%） | 209/276 （75.72%） |

| 判断器 | ROC AUC | 平均 / P50 / P95（毫秒） | 每次输入 token | 输入 / 输出 token 合计 | 卡 0 峰值占用（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen logprob | 0.55944 | 173.6 / 159.4 / 236.5 | 295.36 | 105,147 / 356 | 44,924 |
| Jev-Style 0.8B v3 | 0.56532 | 195.7 / 178.0 / 303.1 | 333.36 | 118,675 / 0 | 16,670 |

耗时按 4 路并发的逐次请求墙钟时间统计。显存是整张卡的实测峰值，含后台占用。Jev-Style 在 vLLM 停止后，以独立 Python 环境在卡 0 上运行官方 FP32 本地推理。

| 阈值 | Qwen 升级比例 | Qwen 保留题 EX | Jev-Style 升级比例 | Jev-Style 保留题 EX |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 28.80% | 51.97% | 28.80% | 51.97% |
| 0.25 | 53.60% | 56.90% | 32.20% | 52.21% |
| 0.50 | 67.20% | 56.10% | 36.40% | 53.14% |
| 0.70 | 78.60% | 53.27% | 45.40% | 53.11% |
| 0.80 | 84.00% | 55.00% | 55.20% | 55.80% |
| 0.90 | 93.20% | 47.06% | 74.80% | 59.52% |
| 0.95 | 97.60% | 33.33% | 93.20% | 64.71% |
| 1.00 | 100.00% | — | 100.00% | — |

若以 500 题全部调用大模型为参照，阈值 0.80 时只将升级题交给大模型，Qwen 路由最多省 80 次调用（16.00%），Jev-Style 路由最多省 224 次（44.80%）。本次只测量路由和保留题 EX，大模型端到端 EX 未测量。

本次更适合部署 Jev-Style 作为显存受限的独立裁决器。在两者同为 93.20% 升级比例的实测点，Jev-Style 留下的 34 题中答对 22 题，Qwen 留下的 34 题中答对 16 题。两者 AUC 接近，Qwen 的平均时延和输入 token 较低。

[离线级联结果摘要](results/README.md#离线级联与判断器) · [Jev-Style 0.8B v3 固定版本](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3/tree/78fa4dc83eba8e7d14b8f3e937f55e9d8070ca85)

## 执行结果一致性投票

使用本地 Qwen3.6-35B-A3B AWQ，开启守卫，对每题并发运行 5 个独立 Agent 样本。采样采用非思考模式，`temperature=0.7`、`top_p=0.8`、`top_k=20`、`min_p=0.0`、`presence_penalty=1.5`、`repetition_penalty=1.0`。执行报错和达到步数上限的样本不投票，空结果参与投票。平局选最早的样本，全无效时取第 1 个样本。一致性等于最大执行结果组的样本数除以 5。[Qwen 官方采样参数](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices)

以种子 `20261127` 抽取 100 题。贪心 EX 为 45.00%，五个样本的 EX 分别为 38.00%、38.00%、39.00%、33.00%、33.00%，均值为 36.20%。投票 EX 为 49.00%，一致性 AUC 为 0.6723，两项条件均达到全量门槛。全量复用了试跑的 100 题。

| 难度 | 题数 | 贪心 EX | 样本 EX 均值 | 投票 EX |
|---|---:|---:|---:|---:|
| 总体 | 500 | 38.40% | 35.12% | 47.60% |
| simple | 8 | 75.00% | 75.00% | 75.00% |
| moderate | 32 | 40.63% | 47.50% | 56.25% |
| challenging | 460 | 37.61% | 33.57% | 46.52% |

投票比贪心多答对 46 题，79 题由错转对、33 题由对转错，双侧精确 McNemar 检验 p = 0.00001636。2,500 个样本中有 1,682 个参加投票，其中 8 个为空结果。

| 每题平均 | 贪心 | 投票 | 倍数 |
|---|---:|---:|---:|
| 输入 token | 19,371.84 | 96,603.01 | 4.99× |
| 输出 token | 741.34 | 3,716.90 | 5.01× |
| 并发墙钟时延 | 15.84 s | 16.07 s | 1.01× |
| 串行时延估算 | 15.84 s | 69.57 s | 4.39× |

并发墙钟时延从每题开始到五个样本均完成，沿用历史贪心记录的生成与工具计时口径。串行时延估算为并发运行中五个样本各自耗时之和。

| 路由信号 | AUC（有分数题数） | 共同 344 题 AUC | 阈值 0.80 升级比例 | 阈值 0.80 保留题 EX | 升级比例 66.40% 时保留题 EX |
|---|---:|---:|---:|---:|---:|
| 一致性 | 0.6926（500） | 0.6146 | 66.40% | 64.29% | 64.29% |
| 规则 + 一致性 | 0.6298（449） | 0.6146 | 66.40% | 64.29% | 64.29% |
| Qwen logprob | 0.5594（356） | 0.5540 | 84.00% | 55.00% | 55.36% |
| Jev-Style | 0.5653（356） | 0.5681 | 55.20% | 55.80% | 58.33% |

一致性以投票答案的 EX 为标签，两个历史判断器以贪心答案的 EX 为标签。固定升级比例时若边界同分，则按同分组内均匀抽取计算期望保留题 EX。[旧版一致性投票结果摘要](results/README.md#旧版一致性投票)

## 结构骨架与第 8 步提交

| 方法 | 总体 EX | Simple EX | Moderate EX | Challenging EX | 撞步数上限 | 第 8 步强制提交 / 答对 | 回传 / 答对 | 平均步数 | 平均输入 / 输出 token | 平均时延（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A（结构骨架与批量列查看） | 43.60% | 50.00% | 56.25% | 42.61% | 100 | 0 / 0 | 0 / 0 | 7.05 | 24,261.05 / 945.59 | 15.55 |
| B（全部五项） | 45.80% | 75.00% | 68.75% | 43.70% | 20 | 232 / 81 | 4 / 1 | 7.06 | 23,901.87 / 894.34 | 15.47 |
| C（每题 5 个样本投票） | 51.20% | 62.50% | 65.62% | 50.00% | 1 | 223 / 109 | 6 / 3 | 35.40 | 119,223.99 / 4,551.86 | 19.49 |

100 题试跑的 500 个样本中，撞步数上限由 126 变为 29，平均步数由 7.58 变为 7.08，平均输入 token 由 18,546.56 变为 22,659.80，平均输出 token 由 756.70 变为 897.75。本次试跑观测到 0 次工具解析问题和 0 次模型请求错误。

C 表中的步数和 token 按每题 5 个样本合计，时延为并发墙钟时间。提交事件按投票选中的样本计数。2500 个样本中，124 个撞上限，2376 个参加投票。全部样本中强制提交 1212 次，其中 499 次答对。回传 31 次，其中 13 次答对。

| C 离线回放 | EX | 有效样本 | 一致性 AUC |
| --- | ---: | ---: | ---: |
| 5 个采样 | 51.20% | 2376 | 0.6777 |
| B 的贪心结果 + 前 4 个采样 | 52.00% | 2379 | 0.6648 |
| 最早锁定胜者 | 51.20% | 1729 | 0.6765 |

离线早停的 500 题均保留同一个胜者，少用 675 个样本（27.00%）和 26.08% 的输入与输出 token。

C 相比上轮 5 次投票有 59 题由错转对，41 题由对转错，双侧精确 McNemar p = 0.0886261。[新版结果摘要与复核曲线](results/README.md#新版结构骨架与末步强制提交)

## 字段检索与在线早停复核

[字段检索报告](results/retrieval.md)使用官方数据包内的 500 条 SQLite 题目，以标准 SQL 可定位的表字段为标签，分别比较 BM25、CPU 向量、RRF 混合召回以及有无 evidence 的差异。评测独立于上文的 SQL 生成与执行准确率。

在线启用早停后先运行三个样本，再逐个追加，直到胜出样本和放行决定都确定。对同票结果，优先取编号最小的样本。前三组各一票时继续采样，直到胜者也确定。胜者锁定后，支持票达到四票，或支持票加上未完成样本数仍少于四票时，才停止采样。规则风险由选中样本决定。客户端断开时，未开始的采样可取消，已运行的模型调用在返回后检查取消标志。

Run C 的 500 题在两种回放顺序下，胜出样本、放行决定和早停模式的固定理由均与同模式五样本全跑一致。用录制的样本耗时近似全跑完成顺序，平均每题使用 4.524 个样本，节省 238 个样本（9.52%）。按线上先运行三个样本、再逐个追加的调度回放，平均每题使用 4.450 个样本，节省 275 个样本（11.00%）。
