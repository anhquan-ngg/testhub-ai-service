"""Adapter that gives the provider a TTL-bound view of the repository's durable query-vector cache."""

from typing import Protocol


class EmbeddingCacheRepository(Protocol):
    """Cache operations shared by direct and selector-loop repository adapters."""

    async def cache_get_many(self, keys: list[str], ttl_days: int) -> dict[str, list[float]]: ...
    async def cache_put_many(self, items: dict[str, list[float]]) -> None: ...


class RepositoryEmbeddingCache:
    def __init__(self, repository: EmbeddingCacheRepository, ttl_days: int) -> None:
        self.repository = repository
        self.ttl_days = ttl_days

    async def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        return await self.repository.cache_get_many(keys, self.ttl_days)

    async def put_many(self, items: dict[str, list[float]]) -> None:
        await self.repository.cache_put_many(items)
