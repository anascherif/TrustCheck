-- TrustCheck Supabase schema
-- Run in the Supabase SQL editor. Safe to re-run (idempotent).
--
-- Access model: the API server connects with the service-role key, which
-- bypasses Row Level Security. RLS is enabled on every table with NO policies
-- for the anon/authenticated roles, so the public anon key (and any browser)
-- can neither read nor write analysis data. Never ship the service-role key
-- to a frontend.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ─── analyses ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.analyses (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_hash     TEXT NOT NULL,
    filename      TEXT NOT NULL DEFAULT 'unknown',
    analysis_type TEXT NOT NULL,
    results       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Constraints (added separately so existing tables are upgraded too).
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'analyses_file_hash_sha256') THEN
        ALTER TABLE public.analyses
            ADD CONSTRAINT analyses_file_hash_sha256 CHECK (file_hash ~ '^[0-9a-f]{64}$') NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'analyses_filename_len') THEN
        ALTER TABLE public.analyses
            ADD CONSTRAINT analyses_filename_len CHECK (char_length(filename) <= 255) NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'analyses_type_check') THEN
        ALTER TABLE public.analyses
            ADD CONSTRAINT analyses_type_check
            CHECK (analysis_type IN ('image', 'video', 'batch', 'audio')) NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'analyses_results_size') THEN
        -- Results larger than ~2 MB indicate a bug (e.g. unstripped base64 images).
        ALTER TABLE public.analyses
            ADD CONSTRAINT analyses_results_size CHECK (pg_column_size(results) <= 2097152) NOT VALID;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_analyses_hash_created ON public.analyses (file_hash, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at   ON public.analyses (created_at DESC);

-- ─── reports ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.reports (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_hash   TEXT NOT NULL,
    filename    TEXT NOT NULL DEFAULT 'unknown',
    report_path TEXT NOT NULL DEFAULT '',
    report_url  TEXT DEFAULT '',            -- legacy column, no longer written
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE public.reports ADD COLUMN IF NOT EXISTS report_path TEXT NOT NULL DEFAULT '';

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'reports_file_hash_sha256') THEN
        ALTER TABLE public.reports
            ADD CONSTRAINT reports_file_hash_sha256 CHECK (file_hash ~ '^[0-9a-f]{64}$') NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'reports_filename_len') THEN
        ALTER TABLE public.reports
            ADD CONSTRAINT reports_filename_len CHECK (char_length(filename) <= 255) NOT VALID;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_reports_file_hash ON public.reports (file_hash);

-- ─── Row Level Security ────────────────────────────────────
ALTER TABLE public.analyses ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reports  ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analyses FORCE ROW LEVEL SECURITY;
ALTER TABLE public.reports  FORCE ROW LEVEL SECURITY;

-- Remove the permissive policies created by earlier versions of this file:
-- "USING (true)" applied to every role, including anon.
DROP POLICY IF EXISTS "service_role_all_analyses" ON public.analyses;
DROP POLICY IF EXISTS "service_role_all_reports"  ON public.reports;

-- Defence in depth: no table privileges for client roles.
REVOKE ALL ON public.analyses FROM anon, authenticated;
REVOKE ALL ON public.reports  FROM anon, authenticated;

-- ─── Storage ───────────────────────────────────────────────
-- Private bucket for PDF certificates; the API hands out signed URLs.
INSERT INTO storage.buckets (id, name, public)
VALUES ('reports', 'reports', false)
ON CONFLICT (id) DO UPDATE SET public = false;
