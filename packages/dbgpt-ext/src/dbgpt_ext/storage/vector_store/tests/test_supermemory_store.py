"""Offline tests for SupermemoryStore.

The supermemory client is a mock autospecced from the SDK, so every call is checked
against the SDK's real signatures and no test needs a network or an API key.
"""

import functools
import json
import logging
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import call, create_autospec

import httpx
import pytest

supermemory = pytest.importorskip("supermemory", minversion="5.0.1")

from supermemory import Supermemory  # noqa: E402
from supermemory.documents.client import DocumentsClient  # noqa: E402
from supermemory.namespaces.client import NamespacesClient  # noqa: E402

from dbgpt.core import Chunk  # noqa: E402
from dbgpt.storage.vector_store.base import VectorStoreConfig  # noqa: E402
from dbgpt.storage.vector_store.filters import (  # noqa: E402
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from dbgpt.util.configure.manager import ConfigurationManager  # noqa: E402
from dbgpt_ext.storage import _select_rag_storage  # noqa: E402
from dbgpt_ext.storage.vector_store import supermemory_store as module  # noqa: E402
from dbgpt_ext.storage.vector_store.supermemory_store import (  # noqa: E402
    SupermemoryStore,
    SupermemoryVectorConfig,
)

NO_RETRIES = {"max_retries": 0}

Q3 = "Q3 targets: 2M in EMEA"
# The first 16 hex characters of the SHA-256 of Q3, with whitespace collapsed.
Q3_HASH = "823cea567d4888c3"
REVENUE = "Revenue grew 12%"
REVENUE_HASH = "8537414191be9a2c"
# The hash of "Churn fell to 2% in Q3".
CHURN_HASH = "c74c71cf60688ba0"


def _added(*statuses: Any) -> Any:
    return SimpleNamespace(
        results=[
            SimpleNamespace(id=i, status=s, error=None, details="Unsupported")
            for i, s in statuses
        ]
    )


def _found(chunk_id: str, text: str, score: float, saved_hash: str, **metadata) -> Any:
    """Return a search result for a passage of a chunk the store saved."""
    saved = {**metadata, "dbgpt_chunk_id": chunk_id, "dbgpt_chunk_hash": saved_hash}
    document = SimpleNamespace(id=f"dbgpt_sales.{chunk_id}", metadata=saved)
    return SimpleNamespace(
        id=f"{chunk_id}_{score}",
        chunk=text,
        memory=None,
        similarity=score,
        metadata={},
        included=SimpleNamespace(document=document),
    )


def _listed(*documents: Any) -> Any:
    return SimpleNamespace(
        documents=[
            SimpleNamespace(
                id=f"dbgpt_sales.{i}", content=c, metadata={"dbgpt_chunk_id": i}
            )
            for i, c in documents
        ],
        pagination=SimpleNamespace(total_pages=1),
    )


def _deleted(*errors: Any) -> Any:
    return SimpleNamespace(
        count=0, errors=[SimpleNamespace(id=i, error=e) for i, e in errors]
    )


def _error(cls: Any, status_code: int) -> Exception:
    return cls("error", response=None, body=None, status_code=status_code)


@pytest.fixture
def sdk(monkeypatch) -> Any:
    """Replace the SDK's client class, so every store gets the same mock client."""
    sdk = create_autospec(Supermemory)
    client = sdk.return_value
    client.documents = create_autospec(DocumentsClient, instance=True)
    client.namespaces = create_autospec(NamespacesClient, instance=True)
    client.documents.batch_add.side_effect = lambda ns, *, documents, **_: _added(
        *((d["id"], "queued") for d in documents)
    )
    client.search.return_value = SimpleNamespace(results=[])
    client.list.return_value = _listed()
    client.documents.delete.return_value = _deleted()
    monkeypatch.setattr(supermemory, "Supermemory", sdk)
    monkeypatch.setenv("SUPERMEMORY_API_KEY", "sm_test")
    return sdk


@pytest.fixture
def client(sdk) -> Any:
    return sdk.return_value


@pytest.fixture
def slept(monkeypatch) -> List[float]:
    """Record the store's waits, on a clock that only moves when it waits."""
    slept: List[float] = []
    clock = SimpleNamespace(monotonic=lambda: sum(slept), sleep=slept.append)
    monkeypatch.setattr(module, "time", clock)
    return slept


def _store(name: str = "sales", **config: Any) -> SupermemoryStore:
    return SupermemoryVectorConfig(**config).create_store(name=name)


def test_type_supermemory_in_toml_picks_this_store(sdk):
    manager = ConfigurationManager({"vector": {"type": "supermemory", "rerank": True}})
    config = manager.parse_config(VectorStoreConfig, "vector")

    config.create_store(name="sales")

    assert isinstance(config, SupermemoryVectorConfig) and config.rerank is True
    assert _select_rag_storage("Supermemory") == (
        SupermemoryStore,
        SupermemoryVectorConfig,
    )
    sdk.assert_called_once_with(api_key="sm_test", base_url=None, timeout=20.0)


def test_needs_an_api_key(monkeypatch):
    monkeypatch.delenv("SUPERMEMORY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        _store()


def test_load_document_saves_each_chunk_as_one_superrag_document(client, caplog):
    client.documents.batch_add.side_effect = [
        _added(*((f"dbgpt_sales.c{i}", "queued") for i in range(600))),
        _added(("dbgpt_sales.c600", "done"), ("dbgpt_sales.c601", "failed")),
    ]
    chunks = [Chunk(content=f"Chunk {i}", chunk_id=f"c{i}") for i in range(602)]
    chunks[600] = Chunk(
        content="Q3 targets:\n  2M in EMEA",
        chunk_id="c600",
        metadata={
            "source": "wiki.md",
            "page": 3,
            "tags": ["q3", "emea"],
            # supermemory takes flat values under plain keys only.
            "nested": {"a": 1},
            "bad key": "x",
            "empty": None,
        },
    )
    chunks.append(Chunk(content="  ", chunk_id="blank"))

    with caplog.at_level(logging.WARNING):
        loaded = _store().load_document(chunks)

    # supermemory takes up to 600 documents in one request.
    first, second = client.documents.batch_add.call_args_list
    assert first.args == ("dbgpt_sales",) and len(first.kwargs["documents"]) == 600
    assert second.kwargs["task_type"] == "superrag"
    assert second.kwargs["documents"][0] == {
        "content": "Q3 targets:\n  2M in EMEA",
        "id": "dbgpt_sales.c600",
        "metadata": {
            "source": "wiki.md",
            "page": 3,
            "tags": ["q3", "emea"],
            "dbgpt_chunk_id": "c600",
            "dbgpt_chunk_hash": Q3_HASH,
        },
    }
    # A chunk supermemory rejects isn't reported as loaded, so DB-GPT skips it.
    assert loaded == [f"c{i}" for i in range(601)]
    assert "could not save chunk 'c601'" in caplog.text


def test_names_that_do_not_fit_supermemory_are_hashed(client):
    _store("销售知识库").load_document([Chunk(content="a", chunk_id="wiki/page 1")])

    namespace = "dbgpt_caf95e4b30f926582385eb3ff93bbb76ae995c8953b3e8ffaeff65eb0038151a"
    batch = client.documents.batch_add.call_args
    assert batch.args == (namespace,)
    assert batch.kwargs["documents"][0]["id"] == (
        f"{namespace}.a13004d411004f11aedfe6cf33194f0830693074a8f99cb510d43f7d4c8b9cb0"
    )


def test_search_returns_each_chunk_once_and_whole(client):
    client.search.return_value = SimpleNamespace(
        results=[
            # supermemory may split a long chunk and find several parts of it.
            _found("c1", "Q3 targets:", 0.9, Q3_HASH, source="wiki.md", page=3),
            _found("c2", REVENUE, 0.8, REVENUE_HASH, source="report.md"),
            _found("c1", "2M in EMEA", 0.7, Q3_HASH, source="wiki.md", page=3),
            _found("c3", "Churn fell", 0.6, CHURN_HASH),
            _found("c4", "Not in the top 3", 0.5, CHURN_HASH),
        ]
    )
    # c3's document was deleted after the search.
    client.list.return_value = _listed(("c1", Q3))
    store = _store(rerank=True, rewrite_query=True)

    chunks = store.similar_search_with_scores("Q3 targets", 3, 0.5)

    client.search.assert_called_once_with(
        "dbgpt_sales",
        query="Q3 targets",
        search_mode="chunks",
        limit=6,
        threshold=0.5,
        include={"documents": True},
        rerank="order",
        rewrite_query=True,
    )
    # One request fetches the saved text of every chunk that came back in parts.
    client.list.assert_called_once_with(
        "dbgpt_sales",
        "documents",
        limit=2,
        filter={
            "operator": "or",
            "operands": [
                _eq("dbgpt_chunk_id", "c1"),
                _eq("dbgpt_chunk_id", "c3"),
            ],
        },
        include={"content": True},
    )
    # The metadata is what DB-GPT saved, so it can filter on it again.
    assert [(c.chunk_id, c.content, c.score, c.metadata) for c in chunks] == [
        ("c1", Q3, 0.9, {"source": "wiki.md", "page": 3}),
        ("c2", REVENUE, 0.8, {"source": "report.md"}),
        ("c3", "Churn fell", 0.6, {}),
    ]
    assert store.similar_search("   ", 4) == []


def test_search_keeps_the_passage_found_when_the_saved_text_is_unavailable(client):
    passage = _found("c1", "Q3 targets:", 0.9, Q3_HASH)
    # Results may carry the document's metadata themselves.
    passage.metadata, passage.included = passage.included.document.metadata, None
    client.search.return_value = SimpleNamespace(results=[passage])
    client.list.side_effect = _error(supermemory.InternalServerError, 503)
    store = _store()

    assert [c.content for c in store.similar_search("Q3", 1)] == ["Q3 targets:"]
    # DB-GPT may pass no threshold.
    store.similar_search_with_scores("Q3", 1, None)

    for search in client.search.call_args_list:
        assert search.kwargs["threshold"] == 0.0


def _eq(key: str, value: Any, operator: str = "eq") -> Any:
    return {"field": key, "operator": operator, "value": value, "case_sensitive": True}


@pytest.mark.parametrize(
    "filters, expression",
    [
        (
            MetadataFilters(
                filters=[
                    MetadataFilter(key="page", operator=FilterOperator.GTE, value=3),
                    MetadataFilter(key="page", operator=FilterOperator.NE, value=7),
                    MetadataFilter(
                        key="lang", operator=FilterOperator.NIN, value=["de", "fr"]
                    ),
                ]
            ),
            {
                "operator": "and",
                "operands": [
                    {"field": "page", "operator": "gte", "value": 3},
                    {"field": "page", "operator": "neq", "value": 7},
                    {
                        "operator": "and",
                        "operands": [
                            _eq("lang", "de", "neq"),
                            _eq("lang", "fr", "neq"),
                        ],
                    },
                ],
            },
        ),
        (
            MetadataFilters(
                condition=FilterCondition.OR,
                filters=[
                    MetadataFilter(
                        key="lang", operator=FilterOperator.IN, value=["en", "de"]
                    ),
                    MetadataFilter(key="page", operator=FilterOperator.LT, value=2),
                ],
            ),
            {
                "operator": "or",
                "operands": [
                    {
                        "operator": "or",
                        "operands": [_eq("lang", "en"), _eq("lang", "de")],
                    },
                    {"field": "page", "operator": "lt", "value": 2},
                ],
            },
        ),
    ],
)
def test_filters_become_supermemory_filters(client, filters, expression):
    _store().similar_search("q", 4, filters)

    assert client.search.call_args.kwargs["filter"] == expression


@pytest.mark.parametrize(
    "f",
    [
        MetadataFilter(key="source", operator=FilterOperator.EXISTS, value="x"),
        MetadataFilter(key="source", operator=FilterOperator.GT, value="a"),
        MetadataFilter(key="lang", operator=FilterOperator.IN, value=[]),
    ],
)
def test_rejects_filters_supermemory_cannot_run(client, f):
    with pytest.raises(ValueError):
        _store().similar_search("q", 4, MetadataFilters(filters=[f]))


def test_delete_by_ids_waits_while_supermemory_processes_a_document(client, slept):
    never_saved = [f"c{i}" for i in range(10, 150)]
    client.documents.delete.side_effect = [
        _deleted(
            ("dbgpt_sales.c3", "Document is still processing"),
            *((f"dbgpt_sales.{i}", "Document not found") for i in never_saved[:90]),
        ),
        _deleted(
            *((f"dbgpt_sales.{i}", "Document not found") for i in never_saved[90:])
        ),
        _deleted(),
    ]
    ids = [f"c{i}" for i in range(150)]

    assert _store().delete_by_ids(",".join(ids)) == ids

    # supermemory deletes up to 100 documents in one request.
    assert client.documents.delete.call_args_list == [
        call(
            "dbgpt_sales",
            ids=[f"dbgpt_sales.c{i}" for i in range(100)],
            request_options=NO_RETRIES,
        ),
        call(
            "dbgpt_sales",
            ids=[f"dbgpt_sales.c{i}" for i in range(100, 150)],
            request_options=NO_RETRIES,
        ),
        call("dbgpt_sales", ids=["dbgpt_sales.c3"], request_options=NO_RETRIES),
    ]
    assert slept == [1.0]
    # Chunks that were never saved, as on a first wiki sync, count as deleted.
    # They're looked up 100 to a request, not one request each.
    assert client.list.call_args_list == [
        call(
            "dbgpt_sales",
            "documents",
            limit=len(batch),
            filter={
                "operator": "or",
                "operands": [_eq("dbgpt_chunk_id", i) for i in batch],
            },
            include={"memory_count": False},
            request_options=NO_RETRIES,
        )
        for batch in (never_saved[:100], never_saved[100:])
    ]


@pytest.mark.parametrize(
    "count, deletes, message",
    [
        (1, [_deleted(("dbgpt_sales.c0", "Document is still processing"))] * 5, "c0: "),
        # A later batch can't hide an earlier batch's error.
        (
            150,
            [
                _deleted(("dbgpt_sales.c1", "Delete failed")),
                _error(supermemory.NotFoundError, 404),
            ],
            "c1: Delete failed",
        ),
    ],
)
def test_delete_by_ids_raises_for_a_document_it_could_not_delete(
    client, slept, count, deletes, message
):
    client.documents.delete.side_effect = deletes
    client.list.return_value = _listed(("c1", ""))

    with pytest.raises(RuntimeError, match=message):
        _store().delete_by_ids(",".join(f"c{i}" for i in range(count)))

    # It waits up to 15 seconds for a document to finish processing.
    assert sum(slept) <= 15


def test_vector_name_exists_asks_briefly_and_keeps_a_yes(client):
    client.list.side_effect = [
        _error(supermemory.NotFoundError, 404),
        _listed(),
        _listed(("c1", Q3)),
    ]
    store = _store()

    assert [store.vector_name_exists() for _ in range(4)] == [False, False, True, True]
    # What DB-GPT does after a False: supermemory needs nothing created.
    store.create_collection("sales")

    # DB-GPT asks on every agent chat, so one try with a 5-second timeout.
    assert client.list.call_count == 3
    assert client.list.call_args == call(
        "dbgpt_sales",
        "documents",
        limit=1,
        include={"memory_count": False},
        request_options={"max_retries": 0, "timeout": 5.0},
    )
    client.list.side_effect = _error(supermemory.InternalServerError, 503)
    with pytest.raises(supermemory.InternalServerError):
        _store().vector_name_exists()


@pytest.mark.parametrize(
    "answers, waits",
    [
        # supermemory answers 409 while it processes the namespace.
        ([_error(supermemory.ConflictError, 409), None], [1.0]),
        ([_error(supermemory.NotFoundError, 404)], []),
    ],
)
def test_delete_vector_name_deletes_the_namespace(client, slept, answers, waits):
    client.namespaces.delete.side_effect = answers
    client.list.side_effect = [_listed(("c1", Q3)), _listed()]
    store = _store()
    assert store.vector_name_exists() is True

    assert store.delete_vector_name("sales") is True

    client.namespaces.delete.assert_called_with(
        "dbgpt_sales", request_options=NO_RETRIES
    )
    assert slept == waits
    client.documents.delete.assert_not_called()
    # The store asks again instead of answering from before the delete.
    assert store.vector_name_exists() is False


def test_delete_vector_name_gives_up_on_a_namespace_that_stays_busy(client, slept):
    client.namespaces.delete.side_effect = _error(supermemory.ConflictError, 409)

    with pytest.raises(RuntimeError, match="still busy"):
        _store().delete_vector_name("sales")
    assert sum(slept) <= 15


def test_truncate_deletes_every_page(client):
    pages = [
        _listed(*((f"c{i}", "") for i in range(100))),
        _listed(("c100", "")),
    ]
    for page in pages:
        page.pagination.total_pages = 2
    # A document saved without a chunk id is still deleted.
    pages[1].documents[0].metadata = {}
    client.list.side_effect = [_listed(("c1", Q3)), *pages, _listed()]
    store = _store()
    assert store.vector_name_exists() is True

    deleted = store.truncate()

    assert deleted == [f"c{i}" for i in range(100)] + ["dbgpt_sales.c100"]
    assert store.vector_name_exists() is False
    _, first, second, _ = client.list.call_args_list
    assert (first.kwargs["page"], second.kwargs["page"]) == (1, 2)
    assert second.kwargs["limit"] == 100 and second.kwargs["order"] == "asc"
    assert [len(c.kwargs["ids"]) for c in client.documents.delete.call_args_list] == [
        100,
        1,
    ]


def test_requests_and_answers_match_supermemorys_api(monkeypatch):
    """One run through the real SDK, with supermemory's answers faked over HTTP."""
    system = {"createdAt": "2026-12-17T00:00:00Z", "updatedAt": "2026-12-17T00:00:00Z"}
    saved = {"id": "dbgpt_sales.c1", "metadata": {"page": 3, "dbgpt_chunk_id": "c1"}}
    saved["system"] = system
    passage = {"id": "p1", "chunk": Q3, "similarity": 0.9, "metadata": {}}
    passage.update(isLatest=True, isInference=False, system=system)
    passage["included"] = {"document": saved}
    pages = {"currentPage": 1, "limit": 100, "totalItems": 1, "totalPages": 1}
    answers = {
        "POST /ns/dbgpt_sales/document/batch": {
            "results": [{"id": "dbgpt_sales.c1", "status": "queued"}]
        },
        "POST /ns/dbgpt_sales/search": {"results": [passage], "searchTime": 12},
        # A member's key can't delete a namespace.
        "DELETE /ns/dbgpt_sales": {"error": "Write access required"},
        "POST /ns/dbgpt_sales/list/documents": {
            "documents": [saved],
            "chunks": [],
            "memories": [],
            "pagination": pages,
        },
        "DELETE /ns/dbgpt_sales/document": {"count": 1, "errors": []},
    }
    sent: List[Any] = []

    def answer(request: httpx.Request) -> httpx.Response:
        route = f"{request.method} {request.url.path}"
        sent.append((route, json.loads(request.content or "null")))
        return httpx.Response(
            403 if "error" in answers[route] else 200, json=answers[route]
        )

    http = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(
        supermemory, "Supermemory", functools.partial(Supermemory, http_client=http)
    )
    monkeypatch.setenv("SUPERMEMORY_API_KEY", "sm_test")
    store = _store()
    wiki = MetadataFilters(filters=[MetadataFilter(key="source", value="wiki.md")])

    assert store.load_document([Chunk(content=Q3, chunk_id="c1")]) == ["c1"]
    [chunk] = store.similar_search_with_scores("Q3 targets", 1, 0.5, wiki)
    assert store.delete_vector_name("sales") is True

    assert (chunk.chunk_id, chunk.content, chunk.metadata) == ("c1", Q3, {"page": 3})
    routes, bodies = zip(*sent)
    assert routes == tuple(answers)
    assert bodies[0]["taskType"] == "superrag"
    assert bodies[1] == {
        "query": "Q3 targets",
        "searchMode": "chunks",
        "limit": 2,
        "threshold": 0.5,
        "include": {"documents": True},
        "filter": {
            "field": "source",
            "operator": "eq",
            "value": "wiki.md",
            "caseSensitive": True,
        },
    }
    # The key can't delete the namespace, so its documents are deleted instead.
    assert bodies[4] == {"ids": ["dbgpt_sales.c1"]}
