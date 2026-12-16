# Supermemory RAG

[supermemory](https://supermemory.ai) can be the vector store behind DB-GPT's knowledge
spaces. It chunks, embeds and indexes the chunks DB-GPT saves and searches them, so
there is no vector database to run, and the store doesn't use DB-GPT's embedding model.

### Install Dependencies

```bash
uv sync --all-packages \
--extra "base" \
--extra "proxy_openai" \
--extra "rag" \
--extra "storage_supermemory" \
--extra "dbgpts"
```

### Get An API Key

Create an API key at [console.supermemory.ai/keys](https://console.supermemory.ai/keys)
and set it as an environment variable:

```bash
export SUPERMEMORY_API_KEY=your_api_key
```

To use a self-hosted supermemory server instead of the hosted API, set its URL as
`SUPERMEMORY_BASE_URL` or as `base_url` below, for example `http://localhost:6767`. The
supermemory Python SDK the store uses needs supermemory-server v0.0.9 or later.

### Configuration

Set the vector store in `configs/dbgpt-proxy-openai.toml`:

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

`rerank` adds about 100 ms to each search and `rewrite_query` also adds latency. Each
can bill one extra supermemory operation per search.

Then start the webserver:

```bash
uv run python packages/dbgpt-app/src/dbgpt_app/dbgpt_server.py --config configs/dbgpt-proxy-openai.toml
```

### How DB-GPT's Data Maps To supermemory

- Each index, such as a knowledge space or a database's schema summary, gets its own
  supermemory namespace: `dbgpt_` plus the index name, hashed if supermemory can't take
  the name.
- Each chunk is saved as one document that supermemory chunks and embeds without
  extracting memories from it. Its id keeps the chunk id, so deletes by id work.
- A search returns each chunk once and whole, with the metadata it was saved with, so
  metadata filters and DB-GPT's schema retrieval work as with other stores. Every
  metadata filter operator except `exists` is supported, and comparisons take numbers
  only.
- Deleting a knowledge space deletes its namespace, which needs an organization admin's
  or owner's API key. With a key that can write to the namespace but isn't an admin's
  or owner's, the store deletes every document in the namespace instead.
- A delete right after an upload waits up to 15 seconds for supermemory to finish
  processing the documents.

### What Is Sent To supermemory

Everything DB-GPT keeps in its vector store goes to supermemory: the chunks of every
vector knowledge space, database schema summaries, wiki pages, Graph RAG community summaries
and the agents' built-in long-term memory. With supermemory as the vector store, agent
chats and knowledge questions need supermemory to be reachable, as with any hosted
vector store. For data that can't leave your network, run supermemory yourself and set
`base_url`. The free self-hosted server has a limit on stored documents, and the store
saves one per chunk, so check
[its limits](https://supermemory.ai/docs/self-hosting/local-vs-enterprise) before you
index a large knowledge base.

## See also

- [Knowledge Base Indexing Principles](/docs/design/kb_index_principles)
- [RAG module reference](/docs/modules/rag)
