# BIRD Mini-Dev 字段检索评测

使用官方数据包内 SQLite 题目与字段说明。检索范围为每题所属库。
共 500 题，纳入 500 题，排除 0 题（SQL 解析或限定失败 0 题、无可定位的字段 0 题）。
题目文件含 2 条重复记录，按原始记录逐条计入。
SQLGlot 解析与限定标准 SQL，相关标签为可定位到物理表的去重字段。Recall 按题计算召回标签比例后取平均，MRR 使用全排序中首个相关字段的倒数。

- 构建命令：`python scripts/build_schema_docs.py`
- 评测命令：`python scripts/eval_retrieval.py`
- 嵌入模型：`BAAI/bge-small-en-v1.5 (Qdrant/bge-small-en-v1.5-onnx-Q@aa8f8b060edb00e03bfdd08813a2949946c8ba55, FastEmbed 0.9.1)`
- SQLGlot：`30.35.0`
- 数据包 SHA-256：`cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f`
- 题目集 SHA-256：`4ba5fa8de55856222f484d380d2ba872b380bf79d825de70478e2120cb0fc43b`
- 字段文档 SHA-256：`21a4058eb2df7c8224df879832378f6926c93daceb939a54aa989e65f1bd44e3`

| 查询文本 | 方法 | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| 问题 + evidence | bm25 | 0.4884 | 0.6522 | 0.7790 | 0.8555 |
| 问题 + evidence | dense | 0.4614 | 0.6102 | 0.7318 | 0.8832 |
| 问题 + evidence | hybrid | 0.5132 | 0.6586 | 0.7929 | 0.9019 |
| 只用问题 | bm25 | 0.4055 | 0.5307 | 0.6595 | 0.7414 |
| 只用问题 | dense | 0.3975 | 0.5431 | 0.6764 | 0.7607 |
| 只用问题 | hybrid | 0.4248 | 0.5840 | 0.7385 | 0.8115 |

## 全库列数基线

| 数据库 | 列数 |
| --- | ---: |
| california_schools | 89 |
| card_games | 115 |
| codebase_community | 71 |
| debit_card_specializing | 21 |
| european_football_2 | 199 |
| financial | 55 |
| formula_1 | 94 |
| student_club | 48 |
| superhero | 31 |
| thrombosis_prediction | 64 |
| toxicology | 11 |

基线给出返回全库需要的字段数。以标准 SQL 可定位列为标签时，全库召回率为 1。
