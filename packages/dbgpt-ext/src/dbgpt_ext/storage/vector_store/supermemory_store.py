"""Vector store backed by supermemory.

supermemory (https://supermemory.ai) chunks, embeds and indexes the text it is
given, and searches it. Set ``type = "supermemory"`` under ``[rag.storage.vector]``
and DB-GPT keeps the chunks of its knowledge spaces in supermemory. supermemory
embeds them itself, so the store doesn't use DB-GPT's embedding model.
"""

import hashlib
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

from dbgpt.core import Chunk, Embeddings
from dbgpt.core.awel.flow import Parameter, ResourceCategory, register_resource
from dbgpt.storage.vector_store.base import (
    _VECTOR_STORE_COMMON_PARAMETERS,
    VectorStoreBase,
    VectorStoreConfig,
)
from dbgpt.storage.vector_store.filters import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from dbgpt.util.i18n_utils import _

if TYPE_CHECKING:
    from supermemory import Supermemory
    from supermemory.core.request_options import RequestOptions

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Every namespace the store uses starts with this. The supermemory agent memory
# (#3511) refuses user ids that start with it, so deleting a knowledge space never
# deletes a user's memory.
_NAMESPACE_PREFIX = "dbgpt_"
# supermemory's namespace format.
_NAMESPACE_PATTERN = re.compile(r"[a-zA-Z0-9_:-]{1,100}")
# Document ids are kept to characters that are safe in URL paths.
_DOCUMENT_ID_PATTERN = re.compile(r"[a-zA-Z0-9_.:-]{1,255}")
# The characters supermemory allows in a metadata key.
_METADATA_KEY_PATTERN = re.compile(r"[a-zA-Z0-9_.-]+")
# supermemory's limits for one request.
_MAX_BATCH_ADD = 600
_MAX_SEARCH_RESULTS = 100
_MAX_DELETE = 100
_MAX_LIST = 100
# How long a delete waits for documents supermemory is still processing. DB-GPT
# runs some deletes on its event loop, so the wait stays short.
_DELETE_WAIT = 15.0
# Deletes don't use the SDK's retries: they would retry a 409 for up to a minute.
_NO_RETRIES: "RequestOptions" = {"max_retries": 0}
# DB-GPT checks vector_name_exists on every agent chat, so the check is short.
_EXISTS_CHECK: "RequestOptions" = {"max_retries": 0, "timeout": 5.0}
# Bookkeeping keys the store adds to each document's metadata and removes from
# every chunk it returns.
_CHUNK_ID_KEY = "dbgpt_chunk_id"
_CHUNK_HASH_KEY = "dbgpt_chunk_hash"
_FAILED_STATUSES = ("failed", "error")
_COMPARISONS = {
    FilterOperator.GT: "gt",
    FilterOperator.GTE: "gte",
    FilterOperator.LT: "lt",
    FilterOperator.LTE: "lte",
}


@register_resource(
    _("Supermemory Config"),
    "supermemory_vector_config",
    category=ResourceCategory.VECTOR_STORE,
    description=_("supermemory vector store config."),
    parameters=[
        Parameter.build_from(
            _("API Key"),
            "api_key",
            str,
            description=_(
                "The supermemory API key. Defaults to the SUPERMEMORY_API_KEY "
                "environment variable."
            ),
            optional=True,
            default=None,
        ),
        Parameter.build_from(
            _("Base URL"),
            "base_url",
            str,
            description=_(
                "The URL of a self-hosted supermemory server. Defaults to the "
                "SUPERMEMORY_BASE_URL environment variable, then supermemory's "
                "hosted API."
            ),
            optional=True,
            default=None,
        ),
        Parameter.build_from(
            _("Rerank"),
            "rerank",
            bool,
            description=_(
                "Rerank search results for better ordering. Adds about 100 ms to "
                "each search, and can bill one extra operation."
            ),
            optional=True,
            default=False,
        ),
        Parameter.build_from(
            _("Rewrite Query"),
            "rewrite_query",
            bool,
            description=_(
                "Search several rewrites of the query and merge the results. Adds "
                "latency to each search, and can bill one extra operation."
            ),
            optional=True,
            default=False,
        ),
        Parameter.build_from(
            _("Timeout"),
            "timeout",
            float,
            description=_("Seconds to wait for each supermemory request."),
            optional=True,
            default=20.0,
        ),
    ],
)
@dataclass
class SupermemoryVectorConfig(VectorStoreConfig):
    """supermemory vector store config."""

    __type__ = "supermemory"

    api_key: Optional[str] = field(
        default=None,
        metadata={
            "help": _(
                "The supermemory API key. Defaults to the SUPERMEMORY_API_KEY "
                "environment variable."
            ),
            "tags": "privacy",
        },
    )
    base_url: Optional[str] = field(
        default=None,
        metadata={
            "help": _(
                "The URL of a self-hosted supermemory server, for example "
                "http://localhost:6767. Defaults to the SUPERMEMORY_BASE_URL "
                "environment variable, then supermemory's hosted API."
            ),
        },
    )
    rerank: bool = field(
        default=False,
        metadata={
            "help": _(
                "Rerank search results for better ordering. Adds about 100 ms to "
                "each search, and can bill one extra operation."
            ),
        },
    )
    rewrite_query: bool = field(
        default=False,
        metadata={
            "help": _(
                "Search several rewrites of the query and merge the results. Adds "
                "latency to each search, and can bill one extra operation."
            ),
        },
    )
    timeout: float = field(
        default=20.0,
        metadata={"help": _("Seconds to wait for each supermemory request.")},
    )

    def create_store(self, **kwargs) -> "SupermemoryStore":
        """Create a supermemory store."""
        return SupermemoryStore(vector_store_config=self, **kwargs)


@register_resource(
    _("Supermemory Vector Store"),
    "supermemory_vector_store",
    category=ResourceCategory.VECTOR_STORE,
    description=_("supermemory vector store."),
    parameters=[
        Parameter.build_from(
            _("Supermemory Config"),
            "vector_store_config",
            SupermemoryVectorConfig,
            description=_("the supermemory config of vector store."),
            optional=True,
            default=None,
        ),
        *_VECTOR_STORE_COMMON_PARAMETERS,
    ],
)
class SupermemoryStore(VectorStoreBase):
    """Vector store that keeps each index's chunks in a supermemory namespace."""

    def __init__(
        self,
        vector_store_config: SupermemoryVectorConfig,
        name: Optional[str] = None,
        embedding_fn: Optional[Embeddings] = None,
        max_chunks_once_load: Optional[int] = None,
        max_threads: Optional[int] = None,
    ) -> None:
        """Create a supermemory store.

        Args:
            vector_store_config(SupermemoryVectorConfig): The store's config.
            name(Optional[str]): The index name, such as a knowledge space name.
            embedding_fn(Optional[Embeddings]): Not used: supermemory embeds the
                chunks itself.
            max_chunks_once_load(Optional[int]): How many chunks are saved in one
                request.
            max_threads(Optional[int]): How many requests run at once.

        Raises:
            ValueError: If no API key is given or set.
            ImportError: If the ``supermemory`` package is not installed.
        """
        config = vector_store_config
        super().__init__(
            max_chunks_once_load=max_chunks_once_load or config.max_chunks_once_load,
            max_threads=max_threads or config.max_threads,
        )
        supermemory = _import_supermemory()
        api_key = config.api_key or os.getenv("SUPERMEMORY_API_KEY")
        if not api_key:
            raise ValueError(
                "SupermemoryStore needs an API key: set api_key under "
                "[rag.storage.vector] or the SUPERMEMORY_API_KEY environment variable."
            )
        self._config = config
        self._client: "Supermemory" = supermemory.Supermemory(
            api_key=api_key, base_url=config.base_url, timeout=config.timeout
        )
        self._namespace = _namespace(name or "dbgpt_collection")
        self._exists = False

    def get_config(self) -> SupermemoryVectorConfig:
        """Return the store's config."""
        return self._config

    def load_document(self, chunks: List[Chunk]) -> List[str]:
        """Save each chunk as one supermemory document.

        supermemory only chunks and embeds them (its ``superrag`` task), so no
        memories are extracted. Saving a chunk id that is already saved adds the
        new text to its document instead of replacing it, so delete a chunk
        before saving a changed version of it, as DB-GPT's wiki sync does.

        Returns:
            List[str]: The ids of the chunks supermemory accepted. A chunk it
                rejects is logged and left out, so DB-GPT doesn't record it.
        """
        loaded: List[str] = []
        for batch in _batches([c for c in chunks if c.content.strip()], _MAX_BATCH_ADD):
            result = self._client.documents.batch_add(
                self._namespace,
                documents=[self._document(chunk) for chunk in batch],
                task_type="superrag",
            )
            failed = {
                item.id: item.details or item.error or item.status
                for item in result.results
                if item.status in _FAILED_STATUSES
            }
            for chunk in batch:
                error = failed.get(self._document_id(chunk.chunk_id))
                if error is None:
                    loaded.append(chunk.chunk_id)
                else:
                    logger.warning(
                        "supermemory could not save chunk %r in namespace %r: %s",
                        chunk.chunk_id,
                        self._namespace,
                        error,
                    )
        return loaded

    def similar_search(
        self, text: str, topk: int, filters: Optional[MetadataFilters] = None
    ) -> List[Chunk]:
        """Return the chunks that best match the text, with no score threshold."""
        return self._search(text, topk, 0.0, filters)

    def similar_search_with_scores(
        self,
        text: str,
        topk: int,
        score_threshold: Optional[float],
        filters: Optional[MetadataFilters] = None,
    ) -> List[Chunk]:
        """Return the chunks that match the text with at least the given score.

        Scores are supermemory's relevance scores, from 0 to 1, and a threshold of
        None means no threshold. Each chunk comes back once, whole and with the
        metadata it was saved with.
        """
        return self._search(text, topk, score_threshold or 0.0, filters)

    def vector_name_exists(self) -> bool:
        """Return whether the store's namespace has any documents.

        The check has a 5-second timeout and isn't retried, and a True answer is
        kept until the namespace is deleted or truncated.

        Raises:
            supermemory.SupermemoryError: If supermemory can't answer, so a
                caller never skips a delete or a load because of a wrong answer.
        """
        if self._exists:
            return True
        supermemory = _import_supermemory()
        try:
            response = self._client.list(
                self._namespace,
                "documents",
                limit=1,
                include={"memory_count": False},
                request_options=_EXISTS_CHECK,
            )
        except supermemory.NotFoundError:
            return False
        self._exists = bool(response.documents)
        return self._exists

    def create_collection(self, collection_name: str, **kwargs) -> None:
        """Do nothing: supermemory creates a namespace with its first document."""

    def delete_by_ids(self, ids: str) -> List[str]:
        """Delete chunks by their ids, given as one comma-separated string.

        supermemory forgets the documents and everything derived from them. A
        document it is still processing is deleted once it is done, waiting up to
        15 seconds. A chunk that was never saved counts as deleted.

        Raises:
            RuntimeError: If a document could not be deleted.
        """
        chunk_ids = [
            chunk_id.strip() for chunk_id in ids.split(",") if chunk_id.strip()
        ]
        self._delete_documents(
            {self._document_id(chunk_id): chunk_id for chunk_id in chunk_ids}
        )
        return chunk_ids

    def delete_vector_name(self, vector_name: str) -> bool:
        """Delete the store's namespace and everything in it.

        A namespace supermemory is still processing documents in is deleted once
        it is done, waiting up to 15 seconds. Deleting a namespace needs an
        organization admin's or owner's API key: with a key that can write to the
        namespace but isn't an admin's or owner's, the store deletes every
        document in the namespace instead.

        Raises:
            RuntimeError: If the namespace or a document could not be deleted.
            supermemory.PermissionDeniedError: If the key can't delete the
                documents either.
        """
        supermemory = _import_supermemory()
        deadline = time.monotonic() + _DELETE_WAIT
        delay = 1.0
        while True:
            try:
                self._client.namespaces.delete(
                    self._namespace, request_options=_NO_RETRIES
                )
            except supermemory.NotFoundError:
                # Nothing was ever saved in the namespace.
                pass
            except supermemory.PermissionDeniedError:
                logger.info(
                    "The API key can't delete namespace %r, so its documents are "
                    "deleted instead",
                    self._namespace,
                )
                self.truncate()
            except supermemory.ConflictError:
                # supermemory answers 409 while it processes the namespace.
                if time.monotonic() + delay > deadline:
                    raise RuntimeError(
                        f"supermemory namespace {self._namespace!r} is still busy, "
                        "so it was not deleted"
                    ) from None
                time.sleep(delay)
                delay *= 2
                continue
            self._exists = False
            return True

    def truncate(self) -> List[str]:
        """Delete every document in the namespace.

        Returns:
            List[str]: The ids of the deleted chunks.

        Raises:
            RuntimeError: If a document could not be deleted.
        """
        supermemory = _import_supermemory()
        documents: List[Any] = []
        page, pages = 1, 1
        while page <= pages:
            try:
                # Oldest first, so documents added meanwhile don't shift pages.
                response = self._client.list(
                    self._namespace,
                    "documents",
                    page=page,
                    limit=_MAX_LIST,
                    order="asc",
                    include={"memory_count": False},
                )
            except supermemory.NotFoundError:
                break
            documents.extend(response.documents)
            pages = int(response.pagination.total_pages)
            page += 1
        self._delete_documents(
            {
                document.id: document.metadata.get(_CHUNK_ID_KEY)
                for document in documents
            }
        )
        self._exists = False
        return [
            str(document.metadata.get(_CHUNK_ID_KEY) or document.id)
            for document in documents
        ]

    def convert_metadata_filters(self, filters: MetadataFilters) -> Dict[str, Any]:
        """Turn DB-GPT metadata filters into a supermemory filter expression.

        Raises:
            ValueError: For a filter supermemory has no match for, such as
                ``exists``.
        """
        operands = [_predicate(f) for f in filters.filters]
        if len(operands) == 1:
            return operands[0]
        operator = "or" if filters.condition == FilterCondition.OR else "and"
        return {"operator": operator, "operands": operands}

    def _search(
        self,
        text: str,
        topk: int,
        threshold: float,
        filters: Optional[MetadataFilters],
    ) -> List[Chunk]:
        query = text.strip()
        if not query or topk < 1:
            return []
        options: Dict[str, Any] = {}
        if filters and filters.filters:
            options["filter"] = self.convert_metadata_filters(filters)
        if self._config.rerank:
            options["rerank"] = "order"
        if self._config.rewrite_query:
            options["rewrite_query"] = True
        # Ask for more than topk, since one chunk can come back in several parts.
        response = self._client.search(
            self._namespace,
            query=query,
            search_mode="chunks",
            limit=min(topk * 2, _MAX_SEARCH_RESULTS),
            threshold=min(max(threshold, 0.0), 1.0),
            include={"documents": True},
            **options,
        )
        found: Dict[str, Tuple[Chunk, bool]] = {}
        for result in response.results:
            if not result.chunk:
                continue
            document = result.included.document if result.included else None
            metadata = dict(document.metadata if document else result.metadata)
            chunk_id = str(
                metadata.pop(_CHUNK_ID_KEY, None)
                or (document.id if document else result.id)
            )
            saved_hash = metadata.pop(_CHUNK_HASH_KEY, None)
            whole = saved_hash is None or _text_hash(result.chunk) == saved_hash
            if chunk_id not in found:
                chunk = Chunk(
                    content=result.chunk,
                    metadata=metadata,
                    score=result.similarity,
                    chunk_id=chunk_id,
                )
                found[chunk_id] = (chunk, whole)
                continue
            chunk, was_whole = found[chunk_id]
            chunk.score = max(chunk.score, result.similarity)
            if whole and not was_whole:
                chunk.content = result.chunk
                found[chunk_id] = (chunk, True)
        best = list(found.values())[:topk]
        parts = [chunk for chunk, whole in best if not whole]
        if parts:
            self._fill_saved_text(parts)
        return [chunk for chunk, _ in best]

    def _fill_saved_text(self, chunks: List[Chunk]) -> None:
        """Give each chunk found only in part its saved text, in one request."""
        supermemory = _import_supermemory()
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        try:
            response = self._client.list(
                self._namespace,
                "documents",
                limit=len(chunk_ids),
                filter=_any_of(_CHUNK_ID_KEY, chunk_ids),
                include={"content": True},
            )
        except supermemory.SupermemoryError:
            logger.warning(
                "supermemory could not return the saved text of %d chunk(s) in "
                "namespace %r, so the passages search found are used",
                len(chunk_ids),
                self._namespace,
                exc_info=True,
            )
            return
        saved = {
            str(document.metadata.get(_CHUNK_ID_KEY)): document.content
            for document in response.documents
            if document.content
        }
        for chunk in chunks:
            chunk.content = saved.get(chunk.chunk_id, chunk.content)

    def _delete_documents(self, chunk_ids: Dict[str, Any]) -> None:
        """Delete documents, given as their ids mapped to the chunk ids they hold."""
        supermemory = _import_supermemory()
        errors: Dict[str, str] = {}
        pending = list(chunk_ids)
        deadline = time.monotonic() + _DELETE_WAIT
        delay = 1.0
        while pending:
            processing: List[str] = []
            failed: Dict[str, str] = {}
            for batch in _batches(pending, _MAX_DELETE):
                try:
                    result = self._client.documents.delete(
                        self._namespace, ids=batch, request_options=_NO_RETRIES
                    )
                except supermemory.NotFoundError:
                    # Nothing was ever saved in the namespace.
                    continue
                for error in result.errors:
                    if "processing" in error.error.lower():
                        processing.append(error.id)
                    else:
                        failed[error.id] = error.error
            # Deleting a chunk that was never saved fails too, so only the
            # documents that are still saved count as errors.
            if failed:
                errors.update(self._still_saved(failed, chunk_ids))
            pending = processing
            if pending and time.monotonic() + delay > deadline:
                errors.update(dict.fromkeys(pending, "Document is still processing"))
                break
            if pending:
                time.sleep(delay)
                delay *= 2
        if errors:
            raise RuntimeError(
                f"supermemory could not delete {len(errors)} document(s) in namespace "
                f"{self._namespace!r}: "
                + "; ".join(f"{i}: {e}" for i, e in list(errors.items())[:5])
            )

    def _still_saved(
        self, failed: Dict[str, str], chunk_ids: Dict[str, Any]
    ) -> Dict[str, str]:
        """Return the failed deletes whose documents are still saved.

        The documents are found by their chunk ids, 100 to a request, so a delete
        of many chunks that were never saved stays quick. A document without a
        chunk id can't be found that way, so its error stands.
        """
        supermemory = _import_supermemory()
        by_chunk = {str(chunk_ids[i]): i for i in failed if chunk_ids.get(i)}
        saved = {i: error for i, error in failed.items() if not chunk_ids.get(i)}
        for batch in _batches(list(by_chunk), _MAX_LIST):
            try:
                response = self._client.list(
                    self._namespace,
                    "documents",
                    limit=len(batch),
                    filter=_any_of(_CHUNK_ID_KEY, batch),
                    include={"memory_count": False},
                    request_options=_NO_RETRIES,
                )
            except supermemory.NotFoundError:
                # Nothing is saved in the namespace any more.
                return {}
            for document in response.documents:
                document_id = by_chunk.get(str(document.metadata.get(_CHUNK_ID_KEY)))
                if document_id is not None:
                    saved[document_id] = failed[document_id]
        return saved

    def _document(self, chunk: Chunk) -> Dict[str, Any]:
        return {
            "content": chunk.content,
            "id": self._document_id(chunk.chunk_id),
            "metadata": {
                **_supported_metadata(chunk.metadata),
                _CHUNK_ID_KEY: chunk.chunk_id,
                _CHUNK_HASH_KEY: _text_hash(chunk.content),
            },
        }

    def _document_id(self, chunk_id: str) -> str:
        """Return the id of a chunk's document, which starts with the namespace."""
        document_id = f"{self._namespace}.{chunk_id}"
        if _DOCUMENT_ID_PATTERN.fullmatch(document_id):
            return document_id
        digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()
        return f"{self._namespace}.{digest}"


def _import_supermemory() -> Any:
    try:
        import supermemory
    except ImportError as e:
        raise ImportError(
            "Please install supermemory to use SupermemoryStore: "
            'pip install "supermemory>=5.0.1"'
        ) from e
    return supermemory


def _namespace(name: str) -> str:
    """Return the namespace for an index name, hashing names it can't take."""
    namespace = _NAMESPACE_PREFIX + name
    if _NAMESPACE_PATTERN.fullmatch(namespace):
        return namespace
    return _NAMESPACE_PREFIX + hashlib.sha256(name.encode("utf-8")).hexdigest()


def _predicate(f: MetadataFilter) -> Dict[str, Any]:
    if f.operator in (FilterOperator.EQ, FilterOperator.NE):
        return _equals(
            f.key, f.value, "eq" if f.operator == FilterOperator.EQ else "neq"
        )
    if f.operator in _COMPARISONS:
        if isinstance(f.value, bool) or not isinstance(f.value, (int, float)):
            raise ValueError(
                f"supermemory can only compare numbers, got {f.value!r} for {f.key!r}."
            )
        return {"field": f.key, "operator": _COMPARISONS[f.operator], "value": f.value}
    if f.operator in (FilterOperator.IN, FilterOperator.NIN):
        values = f.value if isinstance(f.value, list) else [f.value]
        if not values:
            raise ValueError(f"The filter on {f.key!r} needs at least one value.")
        is_in = f.operator == FilterOperator.IN
        operands = [_equals(f.key, value, "eq" if is_in else "neq") for value in values]
        if len(operands) == 1:
            return operands[0]
        return {"operator": "or" if is_in else "and", "operands": operands}
    raise ValueError(f"supermemory has no metadata filter for {f.operator.value!r}.")


def _equals(key: str, value: Any, operator: str) -> Dict[str, Any]:
    """Return an exact match: strings compare case-sensitively, like other stores."""
    if isinstance(value, list):
        raise ValueError(f"The filter on {key!r} compares one value, got a list.")
    if isinstance(value, str):
        return {
            "field": key,
            "operator": operator,
            "value": value,
            "case_sensitive": True,
        }
    return {"field": key, "operator": operator, "value": value}


def _any_of(key: str, values: Sequence[Any]) -> Any:
    """Return a filter that matches documents whose key equals any of the values."""
    operands = [_equals(key, value, "eq") for value in values]
    if len(operands) == 1:
        return operands[0]
    return {"operator": "or", "operands": operands}


def _text_hash(text: str) -> str:
    """Return a short hash of the text, with whitespace collapsed."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()[:16]


def _supported_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the metadata supermemory accepts: flat values under plain keys."""
    supported: Dict[str, Any] = {}
    for key, value in metadata.items():
        if not (isinstance(key, str) and _METADATA_KEY_PATTERN.fullmatch(key)):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        if isinstance(value, (str, bool, int, float)):
            supported[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(item, str) for item in value
        ):
            supported[key] = list(value)
    return supported


def _batches(items: List[_T], size: int) -> Iterator[List[_T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
