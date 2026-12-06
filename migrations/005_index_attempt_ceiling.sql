-- Apply as the dedicated testhub_ai role after migrations 001 and 002.
-- 003 and 004 are optional caches and are not prerequisites.
-- Zero means no ceiling has been recorded yet. Historical batch widths were not stored.
-- Down (after rolling back the service): ALTER TABLE rag.document_indexes DROP COLUMN attempt_ceiling;
-- DELETE FROM rag.schema_migrations WHERE version = 5;
BEGIN;
ALTER TABLE rag.document_indexes
  ADD COLUMN IF NOT EXISTS attempt_ceiling integer NOT NULL DEFAULT 0 CHECK (attempt_ceiling >= 0);
INSERT INTO rag.schema_migrations(version) VALUES (5) ON CONFLICT DO NOTHING;
COMMIT;
