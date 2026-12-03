"""AI-owned PostgreSQL access. All values are bound; no access to public business tables."""

import json
import logging
from uuid import UUID

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.schemas.rag import BATCH_SIZE, Chunk, IndexCommand, IndexProfile, PrepareIndexRequest
from app.services.rag_errors import RagError


class SafePoolLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        """Do not let connection errors include DSNs, usernames or SDK messages."""
        record.msg, record.args, record.exc_info = "rag_pool_connection_unavailable", (), None
        return True


class VectorRepository:
    def __init__(self, dsn: str) -> None:
        logging.getLogger("psycopg.pool").addFilter(SafePoolLog())
        self.pool = AsyncConnectionPool(dsn, min_size=0, max_size=4, max_waiting=8,
            timeout=3, open=False, reconnect_timeout=5,
            kwargs={"row_factory": dict_row, "connect_timeout": 3,
                    "options": "-c statement_timeout=5000 -c lock_timeout=2000 -c search_path=rag,public"})

    async def open(self) -> None:
        """Open the pool without running migrations or requiring Gemini connectivity."""
        await self.pool.open(wait=False)

    async def close(self) -> None:
        await self.pool.close(timeout=5)

    async def ready(self) -> bool:
        """Require the core schema, nullable chapter, and persisted retry ceiling."""
        async with self.pool.connection() as db:
            row = await (await db.execute("""SELECT
                (SELECT count(*) FROM rag.schema_migrations WHERE version IN (1,2,5))=3
                AND EXISTS (SELECT 1 FROM information_schema.columns
                    WHERE table_schema='rag' AND table_name='document_indexes'
                    AND column_name='chapter_id' AND is_nullable='YES')
                AND EXISTS (SELECT 1 FROM information_schema.columns
                    WHERE table_schema='rag' AND table_name='document_indexes'
                    AND column_name='attempt_ceiling' AND data_type='integer'
                    AND is_nullable='NO' AND column_default IS NOT NULL) AS ready""")).fetchone()
            return bool(row and row["ready"])

    @staticmethod
    def scope_values(command: IndexCommand) -> tuple:
        s = command.scope
        return (command.index_id, command.profile_id, s.owner_id, s.topic_id, s.chapter_id, s.document_id, s.version_id)

    async def _scoped(self, db, command: IndexCommand, *, lock=False) -> dict:
        sql = """SELECT * FROM rag.document_indexes WHERE id=%s AND profile_id=%s
          AND owner_id=%s AND topic_id=%s AND chapter_id IS NOT DISTINCT FROM %s AND document_id=%s AND version_id=%s"""
        if lock:
            sql += " FOR UPDATE"
        row = await (await db.execute(sql, self.scope_values(command))).fetchone()
        if row is None or row["status"] == "REVOKED":
            raise RagError("RAG_SCOPE_UNAVAILABLE", 404)
        return row

    async def prepare(self, request: PrepareIndexRequest, profile: IndexProfile,
                      chunks: list[Chunk], fingerprint: str) -> dict:
        """Create plan/chunks once, or replay the exact pinned request."""
        async with self.pool.connection() as db:
            await db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (str(request.index_id),))
            revoked = await (await db.execute("SELECT 1 FROM rag.revoked_indexes WHERE index_id=%s", (request.index_id,))).fetchone()
            if revoked:
                raise RagError("RAG_SCOPE_UNAVAILABLE", 404)
            old = await (await db.execute("SELECT request_hash FROM rag.document_indexes WHERE id=%s", (request.index_id,))).fetchone()
            if old:
                if old["request_hash"] != fingerprint:
                    raise RagError("RAG_INDEX_CONFLICT", 409)
                return await self._scoped(db, request)
            await db.execute("INSERT INTO rag.index_profiles(id,config) VALUES(%s,%s::jsonb) ON CONFLICT DO NOTHING",
                             (profile.profile_id, json.dumps(profile.config)))
            s = request.scope
            await db.execute("""INSERT INTO rag.document_indexes
                (id,profile_id,owner_id,topic_id,chapter_id,document_id,version_id,source_sha256,request_hash,status,chunk_count)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,'BUILDING',%s)""",
                (request.index_id, profile.profile_id, s.owner_id, s.topic_id, s.chapter_id,
                 s.document_id, s.version_id, request.extraction.source_sha256, fingerprint, len(chunks)))
            async with db.cursor() as cursor:
                await cursor.executemany("""INSERT INTO rag.chunks
                    (id,index_id,ordinal,kind,position,start_offset,end_offset,text,text_sha256)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [(c.chunk_id, request.index_id, c.ordinal, c.kind, c.position,
                      c.start_offset, c.end_offset, c.text, c.text_sha256) for c in chunks])
            return await self._scoped(db, request)

    async def claim(self, command: IndexCommand, token: UUID, *, attempt_batch_size: int = BATCH_SIZE) -> tuple[dict, list[dict]]:
        """Reserve one invocation conservatively; refund only token-fenced proven-unsent work."""
        async with self.pool.connection() as db:
            row = await self._scoped(db, command, lock=True)
            if row["status"] == "READY":
                return row, []
            # A lease is an ownership fence, not a guarantee of exactly-once billing.
            busy = await (await db.execute("SELECT 1 FROM rag.document_indexes WHERE id=%s AND lease_expires_at>clock_timestamp()", (command.index_id,))).fetchone()
            if busy:
                raise RagError("RAG_INDEX_BUSY", 503, True)
            # Freeze the highest budget seen so faster replicas cannot strand partial work.
            configured_ceiling = 3 * ((row["chunk_count"] + attempt_batch_size - 1) // attempt_batch_size)
            ceiling = max(row["attempt_ceiling"], configured_ceiling)
            if row["attempt_count"] >= ceiling:
                raise RagError("RAG_RETRY_EXHAUSTED", 409)
            await db.execute("""UPDATE rag.document_indexes SET lease_token=%s,
                lease_expires_at=clock_timestamp()+interval '50 seconds',attempt_count=attempt_count+1,
                attempt_ceiling=%s WHERE id=%s""", (token, ceiling, command.index_id))
            chunks = await (await db.execute("""SELECT id,text FROM rag.chunks WHERE index_id=%s
                AND embedding IS NULL ORDER BY ordinal LIMIT %s""", (command.index_id, BATCH_SIZE))).fetchall()
            return row, chunks

    async def save(
        self, command: IndexCommand, token: UUID, vectors: list[tuple[UUID, list[float]]], *,
        refund_attempt: bool = False, keep_lease: bool = False,
    ) -> dict:
        """Commit checked vectors under the current lease; only final saves publish READY."""
        async with self.pool.connection() as db:
            await self._scoped(db, command, lock=True)
            lease = await (await db.execute("""SELECT 1 FROM rag.document_indexes WHERE id=%s
                AND lease_token=%s AND lease_expires_at>clock_timestamp()""", (command.index_id, token))).fetchone()
            if not lease:
                raise RagError("RAG_LEASE_LOST", 409)
            async with db.cursor() as cursor:
                await cursor.executemany("UPDATE rag.chunks SET embedding=%s::public.vector WHERE id=%s AND index_id=%s AND embedding IS NULL",
                    [(json.dumps(vector, allow_nan=False), chunk_id, command.index_id) for chunk_id,vector in vectors])
            count = await (await db.execute("SELECT count(*) AS n FROM rag.chunks WHERE index_id=%s AND embedding IS NOT NULL", (command.index_id,))).fetchone()
            if keep_lease:
                await db.execute("""UPDATE rag.document_indexes SET completed_chunks=%s,
                    updated_at=clock_timestamp() WHERE id=%s AND lease_token=%s""",
                    (count["n"], command.index_id, token))
            else:
                await db.execute("""UPDATE rag.document_indexes SET completed_chunks=%s,
                    status=CASE WHEN chunk_count=%s THEN 'READY' ELSE 'BUILDING' END,
                    attempt_count=attempt_count-%s,
                    lease_token=NULL,lease_expires_at=NULL,updated_at=clock_timestamp() WHERE id=%s AND lease_token=%s""",
                    (count["n"], count["n"], int(refund_attempt), command.index_id, token))
            return await self._scoped(db, command)

    async def release(self, index_id: UUID, token: UUID, *, refund_attempt: bool = False) -> None:
        """Release once; a stale/repeated token can never refund an invocation reservation."""
        async with self.pool.connection() as db:
            await db.execute("""UPDATE rag.document_indexes SET lease_token=NULL,lease_expires_at=NULL,
                attempt_count=attempt_count-%s WHERE id=%s AND lease_token=%s""",
                (int(refund_attempt), index_id, token))

    async def validate_scope(self, owner: UUID, profile: str, indexes: list[UUID]) -> None:
        async with self.pool.connection() as db:
            rows = await (await db.execute("""SELECT id FROM rag.document_indexes
                WHERE id=ANY(%s) AND owner_id=%s AND profile_id=%s AND status='READY'""", (indexes, owner, profile))).fetchall()
            if {row["id"] for row in rows} != set(indexes):
                raise RagError("RAG_SCOPE_UNAVAILABLE", 404)

    async def search(self, owner: UUID, profile: str, indexes: list[UUID], vector: list[float], source_units: list[dict] | None = None) -> list[dict]:
        """Exact cosine search with authorization filters applied inside SQL."""
        async with self.pool.connection() as db:
            return await (await db.execute("""SELECT c.id AS chunk_id,c.ordinal,c.kind,c.position,
                c.start_offset,c.end_offset,c.text,c.text_sha256,i.id AS index_id,i.document_id,
                i.version_id,i.source_sha256,1-(c.embedding <=> %s::public.vector) AS similarity
                FROM rag.chunks c JOIN rag.document_indexes i ON i.id=c.index_id
                WHERE i.id=ANY(%s) AND i.owner_id=%s AND i.profile_id=%s AND i.status='READY'
                AND c.embedding IS NOT NULL
                AND (%s::jsonb IS NULL OR EXISTS (SELECT 1 FROM jsonb_to_recordset(%s::jsonb) AS u(index_id uuid,kind text,position integer)
                  WHERE u.index_id=c.index_id AND u.kind=c.kind AND u.position=c.position))
                ORDER BY c.embedding <=> %s::public.vector,c.id LIMIT 40""",
                (json.dumps(vector), indexes, owner, profile,
                 json.dumps(source_units) if source_units is not None else None,
                 json.dumps(source_units) if source_units is not None else None, json.dumps(vector)))).fetchall()

    async def cache_get_many(self, keys: list[str], ttl_days: int) -> dict[str, list[float]]:
        """Return unexpired cached query vectors by sha256 key; callers treat any error as a miss."""
        async with self.pool.connection() as db:
            rows = await (await db.execute(
                """SELECT cache_key, embedding::text AS embedding FROM rag.embedding_cache
                   WHERE cache_key = ANY(%s) AND created_at > now() - make_interval(days => %s)""",
                (keys, ttl_days))).fetchall()
        return {row["cache_key"]: json.loads(row["embedding"]) for row in rows}

    async def cache_put_many(self, items: dict[str, list[float]]) -> None:
        async with self.pool.connection() as db:
            async with db.cursor() as cursor:
                await cursor.executemany(
                    """INSERT INTO rag.embedding_cache(cache_key, embedding) VALUES (%s, %s::public.vector)
                       ON CONFLICT (cache_key) DO UPDATE SET embedding = EXCLUDED.embedding, created_at = now()""",
                    [(key, json.dumps(vector, allow_nan=False)) for key, vector in items.items()])

    async def cache_prune(self, ttl_days: int) -> int:
        """Delete expired cache rows and return how many were removed."""
        async with self.pool.connection() as db:
            cursor = await db.execute(
                "DELETE FROM rag.embedding_cache WHERE created_at <= now() - make_interval(days => %s)", (ttl_days,))
            return cursor.rowcount
    async def ocr_cache_get_many(self, keys: list[str], ttl_days: int) -> dict[str, str]:
        """Return unexpired OCR transcripts by sha256 key; callers treat any error as a miss."""
        async with self.pool.connection() as db:
            rows = await (await db.execute(
                """SELECT cache_key, transcript FROM rag.ocr_page_cache
                   WHERE cache_key = ANY(%s) AND created_at > now() - make_interval(days => %s)""",
                (keys, ttl_days))).fetchall()
        return {row["cache_key"]: row["transcript"] for row in rows}

    async def ocr_cache_put_many(self, items: dict[str, str]) -> None:
        async with self.pool.connection() as db:
            async with db.cursor() as cursor:
                await cursor.executemany(
                    """INSERT INTO rag.ocr_page_cache(cache_key, transcript) VALUES (%s, %s)
                       ON CONFLICT (cache_key) DO UPDATE SET transcript = EXCLUDED.transcript, created_at = now()""",
                    list(items.items()))

    async def outline_chunks(self, owner: UUID, profile: str, index_id: UUID) -> list[dict]:
        """Read the full authorized chunk manifest, not an eight-chunk retrieval sample."""
        await self.validate_scope(owner, profile, [index_id])
        async with self.pool.connection() as db:
            return await (await db.execute("""SELECT c.kind,c.position,c.start_offset,c.end_offset,c.text,
                i.document_id,i.version_id,i.source_sha256 FROM rag.chunks c
                JOIN rag.document_indexes i ON i.id=c.index_id
                WHERE i.id=%s AND i.owner_id=%s AND i.profile_id=%s AND i.status='READY'
                ORDER BY c.ordinal LIMIT 5001""", (index_id, owner, profile))).fetchall()

    async def revoke(self, command: IndexCommand) -> None:
        """Keep a tombstone so a late prepare cannot resurrect a revoked index."""
        async with self.pool.connection() as db:
            await db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (str(command.index_id),))
            existing = await (await db.execute("""SELECT profile_id,owner_id,topic_id,chapter_id,document_id,version_id
                FROM rag.document_indexes WHERE id=%s""", (command.index_id,))).fetchone()
            if existing and (existing["profile_id"] != command.profile_id or any(
                existing[field] != value for field, value in command.scope.model_dump().items()
            )):
                raise RagError("RAG_SCOPE_UNAVAILABLE", 404)
            await db.execute("INSERT INTO rag.revoked_indexes(index_id,owner_id,profile_id) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                (command.index_id, command.scope.owner_id, command.profile_id))
            await db.execute("UPDATE rag.document_indexes SET status='REVOKED',lease_token=NULL,lease_expires_at=NULL WHERE id=%s AND owner_id=%s",
                (command.index_id, command.scope.owner_id))
