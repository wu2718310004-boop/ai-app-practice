# RAG 实践项目（从基线到语义检索 + Qdrant 向量库）

> 目标：在**不碰公司代码**的前提下，从关键词 RAG 基线开始，逐步加 TF-IDF 向量、真实中文 Embedding、混合检索、引用/拒答、真实大模型生成、Qdrant 本地向量库；每一步保留真实评测与边界。Rerank 尚未做。

## 为什么先做这个
- G1 的知识问答就是「FAQ 匹配 + 2/3-gram 关键词检索 + Top-3 + Prompt 调 DeepSeek」。
- 先把这条链路用自己写的、可运行的代码复现并评测，再比较内存检索与 Qdrant 本地持久化，便于解释从练习到工程化的演进。
- 基线脚本只用 Python 标准库 + numpy；阶段5起依赖 `fastembed/onnxruntime`（已装）和本地 `bge-small-zh-v1.5` 模型（`models/`）；阶段7依赖 `qdrant-client`（已装，本地模式）。

## 目录结构
```
rag_practice/
  README.md            本说明
  corpus.py            G1 同类合成知识库（公开/虚构，不含公司真实资料）
  rag.py               核心：切分 / 检索 / 回答（可运行、可修改）
  eval.py              评测：命中率、Top-K 命中、耗时、阈值实验
  vector_rag.py        阶段2：TF-IDF向量+余弦相似度+混合检索
  eval_vector.py       三方案对比评测（关键词/向量/混合）
  grounded_answer.py   阶段3：带引用+拒答的问答与评测（混合排序+词面门槛）
  llm_rag.py           阶段4：接入真实大模型生成（带引用、无依据先拒答不调用模型）
  test_llm_rag.py      LLMRAG 单测（mock 网络）
  llm_rag_report.json  2 个真实问答 + 1 个无答案拒答的实测报告
  semantic_rag.py      阶段5：BAAI/bge-small-zh-v1.5 真实中文语义检索 + 混合检索
  eval_semantic.py     语义检索/混合检索对比评测（生成 semantic_report.json）
  llm_semantic_report.json 语义模式接真实 LLM 的 3 题实测报告
  doc_loader.py        阶段8：txt/md/docx/pdf 文档导入（pypdf/python-docx）
  test_doc_loader.py   文档导入 5 项测试
  ingest_docs.py       文档目录 → 切分 → bge 向量 → Qdrant 端到端入库/查询
  test_ingest_docs.py  端到端入库 1 项测试
  corpus_ext.py        扩展合成语料：12 篇文档
  questions_ext.json   扩展评测集：35 可答 + 6 无答案 = 41 题
  eval_semantic_ext.py 扩展评测对比（生成 semantic_ext_report.json）
  vector_store.py      阶段6：SQLite 持久化向量存储（自研最小实现，非 ANN 专用向量库）
  test_vector_store.py 持久化/重载检索/模型不一致测试
  vector_store_report.json 持久化索引重建+重载查询实测
  qdrant_store.py      阶段7：Qdrant 本地模式向量库（真正用专用向量库，collection/payload/COSINE）
  test_qdrant_store.py Qdrant 持久化、重开复用、SemanticRetriever 后端测试
  qdrant_report.json   Qdrant 后端 14 题评测（与 numpy 结果一致）+ 样本查询
   qdrant_store/        Qdrant 本地持久化数据目录（本地生成，未随仓库提交）
   models/              bge-small-zh-v1.5 本地模型缓存（本地下载，未随仓库提交）
  questions.json       测试问题集（正常问 / 同义问 / 无答案问）
  run_demo.py          命令行问答演示
```

## 怎么跑（在 rag_practice 目录）
```
python run_demo.py "公司的年假政策是什么？"
python eval.py           # 基线评测 + 阈值实验
python eval_vector.py    # 关键词/向量/混合三方案对比
python grounded_answer.py # 带引用/拒答的配置对比评测（生成 grounded_report.json）
python -m pytest -q test_llm_rag.py
python llm_rag.py "展厅几点开放？"   # 需配置模型 Key（真实 LLM 生成，词面/TF-IDF 检索）
python llm_rag.py --semantic "展厅是用来干什么的？"  # 语义模式（bge + 混合检索 + 真实 LLM 生成）
python eval_semantic.py  # 真实语义检索（bge-small-zh-v1.5）+ 混合检索对比
python eval_semantic_ext.py  # 12 篇 / 35 可答 + 6 无答案扩展评测
python doc_loader.py "某个文档目录"   # 看提取出的标题/正文长度
python ingest_docs.py "某个文档目录" --qdrant qdrant_docs --query "展厅几点开放？"
python -m pytest -q test_vector_store.py  # SQLite 持久化向量存储测试
python -m pytest -q test_qdrant_store.py  # Qdrant 本地向量库与 SemanticRetriever 后端测试
python -m pytest -q test_doc_loader.py test_ingest_docs.py
```

## 每一步在做什么（面试能讲清楚）
1. 文档解析：本项目用纯文本/Markdown；企业级要用 PDF/Word 解析（PyMuPDF、python-docx）。
2. 切分（chunk）：按段落切，保留标题；企业级要考虑 chunk_size、overlap、按语义切。
3. 检索：字符 2/3-gram 的词集合重叠打分，取 Top-K；企业级用 Embedding 向量 + 混合检索。
4. 生成：把检索到的片段拼进 Prompt 交给 LLM；这里用「抽取式回答」模拟，便于离线评测。
5. 评测：命中证据、回答正确率、耗时——这是 G1 缺失但企业面试必问的部分。

## 实测结果（G1 同类语料 14 题，2026-12-20 复跑确认真实数字）
- 关键词基线：Top-1 10/14 = 71.4%，Top-3 12/14 = 85.7%，平均检索约 0.068ms。
- **无答案问题拒答率 0/2**（不设阈值时）——关键词检索会强行匹配，这是关键缺陷。
- 阈值实验（关键词）：阈值 0.00/0.10 → 有效命中 12/12、拒答 0/2；阈值 0.15/0.20 → 命中 11/12、拒答 1/2；阈值 0.25 → 命中 11/12、拒答 2/2。
- 教学结论：阈值能改善拒答，但抬高阈值会误伤正常问题（同义问）；这解释了为什么企业级 RAG 需要 Embedding 语义检索 + 混合召回 + 重排 + 评测，而非只用关键词或单一阈值。

### 阶段2：TF-IDF 向量 + 混合检索（2026-12-18 实测）
- `python eval_vector.py`：G1 同类片段 8、词表 317；关键词 Top1/Top3 为 10/12、12/12；TF-IDF Top1/Top3 为 9/12、12/12；混合检索 Top1/Top3 为 11/12、12/12；无答案题当前阈值 0.25 时拒答 2/2。
- **重要边界**：TF-IDF 仍是字面权重，不是语义 Embedding；它单独用 Top1 只有 9/12，反而低于关键词基线 10/12，但和关键词混合后升到 11/12——这正说明"混合检索取长补短"的价值。同义问仍共享字面 2-gram，拒答仍靠阈值；本项目后续已经加入 bge-small-zh 语义检索，结果见阶段 5。
- 面试正确说法：G1 现有是关键词检索；我理解了向量检索（TF-IDF/Embedding→向量→余弦相似度→TopK）和混合检索的原理，并在练习项目里对比过，但**没有在 G1 原项目里接入向量库，Qdrant 属于独立练习项目**。

### 阶段3：带引用 + 拒答的问答评测（2026-12-20 实测）
`python grounded_answer.py` 对比了 5 组配置（可答题 12 题 / 无答案题 2 题）：
| 配置 | 可答题正确作答 | 无答案拒答 |
|---|---|---|
| hybrid 阈值 0.00 | 12/12 | 0/2 |
| hybrid 阈值 0.15 | 12/12 | 1/2 |
| hybrid 阈值 0.25 | 9/12 | 1/2 |
| **lexical 阈值 0.25（默认）** | **11/12** | **2/2** |
| lexical 阈值 0.20 | 11/12 | 1/2 |
- 默认采用 `lexical 0.25 + 混合排序`（实测最优折中）：11/12 可答题命中、2/2 无答案拒答；`GroundedRAG.answer()` 返回 answer + citations（chunk_id/标题/片段/分数）或拒答。
- **关键发现**：无答案题"机器人能不能自己开车？"的混合分高达 0.283，高于 3 个正常题的 Top 分——**用混合分做单一阈值无法兼顾**；改用词面门槛做拒答判断后 2/2 才过关，但代价是 1 个同义问（"展厅是用来干什么的？"）被误杀。
- 面试正确说法：我自己实现并评测了引用+拒答策略，发现阈值是取舍、单一信号不够，所以企业需要 Embedding/重排/更好拒答与评测集；**这不代表我在 G1 或生产中做过这些**。

### 阶段4：RAG 回答接入真实大模型（2026-12-20 实测）
- 新增 `llm_rag.py`：检索阶段复用 grounded_answer（混合检索+词面门槛）；拒答时不调用模型；命中则把带编号的资料片段拼进 Prompt 调 `deepseek-chat`，要求只用资料、带 `[编号]` 引用、资料不足明确说不知道。`max_tokens` 默认 300。
- 单测 `test_llm_rag.py`：4 passed（拒答不调用、答案/引用/usage 正确、Key 不进 Prompt、无 Key 报错）。
- 真实调用 3 个问题（仅 2 次付费调用，共 **446 tokens**；第 3 题拒答 0 调用）：
  - “展厅几点开放？”→ 回答带 `[1]` 引用，引用 D01-C0；187+14=201 tokens，609ms。
  - “机器人支持哪些动作？”→ 回答带 `[1]` 引用，引用 D03-C0；222+23=245 tokens，543ms。
  - “公司食堂在哪里？”→ 检索阶段拒答，`used_llm=false`，0 tokens。
- 报告：llm_rag_report.json。TF-IDF 模式是关键词+TF-IDF 基线，semantic 模式使用 bge-small-zh、关键词混合排序和 Qdrant 本地持久化。项目是练习项目，不代表生产效果。

### 阶段5：真实中文语义 Embedding 检索（2026-12-20 实测）
- 依赖：`fastembed 0.10.0` + `onnxruntime 1.32.0` + `tokenizers 0.23.3`；模型 `BAAI/bge-small-zh-v1.5`（512 维，约 92MB，下载到 `models/` 后离线可用，HF_HUB_OFFLINE=1 加载 0.14 秒）。
- 做法：片段 `标题+正文` 编码 → 归一化 → 余弦相似度；查询加 BGE 中文检索前缀；`hybrid` = 0.25 关键词分 + 0.75 语义分。
- `python eval_semantic.py` 实测（14 题：12 可答 + 2 无答案，合成小语料）：

| 方案 | Top1 | Top3 | 平均检索 | 无答案题最高分 |
|---|---|---|---|---|
| 关键词基线 | 10/12 | 12/12 | 0.12ms | 0.143 / 0.200 |
| 语义（原始） | 11/12 | 11/12 | 1.95ms | 0.425 / 0.568 |
| 语义（加检索前缀） | 11/12 | 12/12 | 2.88ms | 0.380 / 0.526 |
| **混合（w_kw=0.25）** | **12/12** | **12/12** | 3.04ms | 0.535 / 0.644 |

- 结论：真实语义检索把可答 Top1 从 10/12 提到 11/12，与关键词混合后本测试集 12/12；但**无答案题相似度也高（0.535/0.644）**——语义相似 ≠ 有答案，拒答必须另设阈值/校验/评测。
- 边界：只有 6 篇合成文档/8 片段、12 道可答题，结果是小样本。Qdrant 本地模式已经接入，numpy 矩阵作为回退后端。
- 安装提示：`fastembed==0.10.0` 建议搭配 `tokenizers<1.0`；按仓库根目录 `requirements.txt` 安装，语义模型首次运行自动下载约 92MB。

#### 语义检索已接入 LLM 问答（2026-12-20 实测）
- `llm_rag.py` 增加 `retrieval_mode="semantic"`，`python llm_rag.py --semantic "问题"`；`semantic_rag.retrieve_for_rag` 用低词面门槛 0.10（只拦截与问题几乎无字面交集的 query；避免误拒同义问）→ 语义+关键词混合排序 Top3 → LLM 按提示生成。
- LLM 输出后处理：若回答包含“知识库中没有找到可靠依据 / 无法回答这个问题 / 资料不足以回答…”等拒答标记，则 `refused=True` 且 `citations=[]`（仍记录该次 token，因为模型确实被调用了）。
- 真实 3 题实测（合计 726 tokens，全部 `deepseek-chat`，semantic 检索）：
  - “展厅是用来干什么的？”（同义问）→ “展厅用于介绍企业发展、技术能力和典型应用场景[1]。” refused=False，250 tokens
  - “公司食堂在哪里？”→ “知识库中没有找到可靠依据，无法回答这个问题。” refused=True，citations=[]，243 tokens
  - “机器人能不能自己开车？”→ 同上拒答，233 tokens
- 报告：`llm_semantic_report.json`（语义模式 3 题）、`llm_rag_report.json`（TF-IDF 模式 3 题）。TF-IDF 模式是关键词+TF-IDF 基线，semantic 模式使用 bge-small-zh、关键词混合排序和 Qdrant 本地持久化。项目是练习项目，不代表生产效果。
- 边界：小测试集，不能推广；语义检索会花搜索 embed 时间（约几十到几百 ms）；LLM 拒答靠提示词与输出检测，不是强保证。

### 阶段6：SQLite 持久化向量存储（2026-12-20 实测）
- 新增 `vector_store.py`（`SQLiteVectorStore`）：`chunks` 表存 chunk_id/doc_id/title/text/embedding(float32 blob)，`meta` 表存模型名；`reindex()` 全量重建，`search()` 余弦 Top-K；重启/新连接仍可查询。
- 实测：`vector_store_report.json` — 8 chunks 写入 `vector_store.db`，新连接重载后查询“展厅几点开放？”Top1 为 D01（score 0.689）。
- 测试：`test_vector_store.py` **2 passed**（持久化检索、模型不一致报错）。

### 阶段7：Qdrant 本地模式向量数据库（2026-12-20 深夜实测）
- 依赖：`qdrant-client 1.20.1`（阿里源 no-deps 安装 + 手动补 `grpcio 1.86.1`、`portalocker 4.5.0`、`h2 4.4.1`）；用 `QdrantClient(path="qdrant_store")` 本地持久化，非服务端集群。
- `qdrant_store.py`：`QdrantVectorStore` 建 collection `g1_chunks`（512维、Distance.COSINE），写 point payload（chunk_id/doc_id/title/text），支持 reindex/search、模型不一致拒绝、重开复用落盘数据。
- `semantic_rag.py`：`SemanticRetriever(backend="qdrant", qdrant_path=...)` 可选使用 Qdrant；`llm_rag.py` 的 semantic 模式默认走 Qdrant。实测 14 题（Qdrant 后端）与 numpy 结果一致：`semantic_raw` Top1 11/12、Top3 11/12；`semantic_prefix` 11/12、12/12；`hybrid(kw=0.25)` 12/12、12/12；8 chunks，查询“展厅几点开放？”Top1 D01（0.689）。报告：`qdrant_report.json`。
- 测试：`test_qdrant_store.py` **3 passed**（持久化查询、模型不一致、SemanticRetriever Qdrant 后端重开复用）。
- 边界：数据量仅 8 片段，**没有做 ANN 性能压测、集群/高可用/大规模 benchmark**；不能说“用了 Qdrant 生产集群”。SQLite 自研存储保留为对照实现；chromadb 两次 pip 解析卡死已放弃。

### 阶段8：文档导入 + 扩展评测（2026-12-21 实测）
- 文档导入 `doc_loader.py`：支持 `.txt/.md/.docx/.pdf`（Markdown 取 `# 标题`；docx 段落+表格行；pdf 用 `pypdf` 逐页 `extract_text`）；空文本 PDF（扫描件）明确抛错，不做 OCR；输出 `[{id,title,text,source_path,source_type}]` 可直接喂 `rag.build_index` / `SemanticRetriever(documents=...)`。
- 端到端 `ingest_docs.py`：目录 → 切分 → bge-small-zh 向量 → `QdrantVectorStore` 本地库；测试用 2 篇 md/txt 入库后重新加载查询“展厅几点开放？”命中含“9点”的片段。实际数据见：`test_doc_loader.py` **5 passed**、`test_ingest_docs.py` **1 passed**（测试用报告在内存，不污染工作区）。
- 扩展评测 `eval_semantic_ext.py`（12 篇合成文档 / 17 片段 / 35 可答 + 6 无答案 = 41 题）：

| 方案 | Top1 | Top3 | 平均 | 无答案题最高分 |
|---|---|---|---|---|
| 关键词 | 32/35 | 34/35 | 0.17ms | 0.333 |
| 语义（原始） | 30/35 | 35/35 | 1.91ms | 0.539 |
| 语义（检索前缀） | 32/35 | 35/35 | 2.62ms | 0.498 |
| **混合(kw=0.25)** | **33/35** | **35/35** | 3.08ms | **0.624** |

- 真实结论：小 14 题集上混合 12/12 的结果**不能外推**；扩展到 41 题后混合 Top1 是 33/35（miss 的两题都与人⼯讲解 D10 相关，Top3 仍覆盖）；语义/混合对无答案题仍高分（最高 0.624），所以检索相似度 ≠ 有答案，拒答仍要门槛+模型校验+更大评测。报告：`semantic_ext_report.json`。
- 边界：全部是合成语料，非真实企业文档；PDF 不支持扫描/OCR/复杂表格；规模小；未做 Rerank。

## 动手练习（请亲自做一遍）
1. 把 `rag.py` 里 ngrams 的 n 从 2 改成 3，重跑 eval.py，观察命中率变化。
2. 在 `answer()` 里加最低分阈值（参考阈值实验），让无答案问题返回"没有找到相关内容"。
3. 往 corpus.py 加一篇你自己的文档，加 2 个测试问题，看系统能否召回。

## 明确边界（不要写进简历）
- 这是**练习项目**，不是 G1 的真实源码，也不是已上线的产品。
- 已使用本地 Embedding（bge-small-zh-v1.5）和 **Qdrant 本地模式**；Rerank 尚未实现，不能宣称使用过。SQLite 自研向量存储作为对照。
- 默认离线 `grounded_answer.answer()` 是抽取式拼答案；`llm_rag.py` 可选调用真实 DeepSeek 生成（已小样本实测 3 题/2 题），但**没有做全量评测**，不要宣称生产效果。
- Agent 工具调用在另一练习项目 `../agent_practice/`。`RulePlanner` 是规则规划器；`LLMPlanner` 已用 `deepseek-chat` 完成一次真实工具调用验证（1 任务/2 步/1785 tokens），不是全面评测。
