# Supermemory RAG

[supermemory](https://supermemory.ai) 可以作为 DB-GPT 知识库背后的向量存储。它会对 DB-GPT 保存的分块进行切分、向量化和索引，并负责检索，因此无需部署向量数据库，该存储也不会使用 DB-GPT 的 Embedding 模型。

### 安装依赖

```bash
uv sync --all-packages \
--extra "base" \
--extra "proxy_openai" \
--extra "rag" \
--extra "storage_supermemory" \
--extra "dbgpts"
```

### 获取 API Key

在 [console.supermemory.ai/keys](https://console.supermemory.ai/keys) 创建 API key，并将其设置为环境变量：

```bash
export SUPERMEMORY_API_KEY=your_api_key
```

如需使用自托管的 supermemory 服务而不是托管 API，请把服务地址设置为 `SUPERMEMORY_BASE_URL`，或在下面的配置中设置 `base_url`，例如 `http://localhost:6767`。该存储使用的 supermemory Python SDK 需要 supermemory-server v0.0.9 或更高版本。

### 配置

在 `configs/dbgpt-proxy-openai.toml` 中设置向量存储：

```toml
[rag.storage]
[rag.storage.vector]
type = "supermemory"
# api_key = "your_api_key"
# base_url = "http://localhost:6767"
# rerank = false
# rewrite_query = false
# timeout = 20.0
```

`rerank` 会让每次检索增加约 100 毫秒，`rewrite_query` 也会增加耗时。两者每次检索都可能多计费一次 supermemory 操作。

然后启动 webserver：

```bash
uv run python packages/dbgpt-app/src/dbgpt_app/dbgpt_server.py --config configs/dbgpt-proxy-openai.toml
```

### DB-GPT 的数据如何对应到 supermemory

- 每个索引（例如一个知识库，或一个数据库的表结构摘要）使用单独的 supermemory 命名空间：`dbgpt_` 加上索引名称；如果 supermemory 无法使用该名称，则使用其哈希值。
- 每个分块保存为一个文档，supermemory 只对其切分和向量化，不会从中提取记忆。文档 id 保留了分块 id，因此可以按 id 删除。
- 每次检索中，每个分块只返回一次且内容完整，并带有保存时的元数据，因此元数据过滤和 DB-GPT 的表结构检索与其他存储一样可用。除 `exists` 外，所有元数据过滤运算符都受支持；比较运算符只支持数字。
- 删除知识库会删除其命名空间，这需要组织管理员（admin）或所有者（owner）的 API key。如果 API key 可以写入该命名空间，但不属于管理员或所有者，存储会改为删除该命名空间中的所有文档。
- 上传后立即删除时，会最多等待 15 秒，让 supermemory 处理完这些文档。

### 哪些数据会发送到 supermemory

DB-GPT 存入向量存储的所有内容都会发送到 supermemory：每个向量知识库的分块、数据库表结构摘要、Wiki 页面、Graph RAG 社区摘要，以及智能体内置的长期记忆。使用 supermemory 作为向量存储时，智能体对话和知识库问答都需要能访问 supermemory，这与任何托管的向量存储相同。对于不能离开你所在网络的数据，请自行部署 supermemory 并设置 `base_url`。免费的自托管服务对存储的文档数量有限制，而该存储为每个分块保存一个文档，因此在为大型知识库建立索引前，请先查看[相关限制](https://supermemory.ai/docs/self-hosting/local-vs-enterprise)。

## 参见

- [知识库索引原理](/docs/design/kb_index_principles)
- [RAG 模块参考](/docs/modules/rag)
