-- ==============================================================================
-- SatyaDrishti -- Migration 001: Create Analysis Feedback Table
-- Version: 1.2.0 (Hardened Least-Privilege & Service-Role Enforced)
-- Target Database: Supabase PostgreSQL


-- Description:
--   Creates the public.analysis_feedback table, associated performance indexes,
--   explicit least-privilege table grants, and strict Row Level Security (RLS) policies.
--
-- INSTRUCTIONS TO APPLY IN SUPABASE:
--   1. Open your Supabase Dashboard: https://supabase.com/dashboard/project/<your-project-id>
--   2. In the left navigation, click "SQL Editor".
--   3. Click "New Query", paste the entire contents of this file, and click "Run".
--   4. Verify in "Table Editor" that public.analysis_feedback appears with RLS enabled.
-- ==============================================================================

-- 1. Create table if it doesn't already exist
CREATE TABLE IF NOT EXISTS public.analysis_feedback (
    id VARCHAR(255) PRIMARY KEY,
    analysis_id VARCHAR(255) REFERENCES public.analysis_history(id) ON DELETE CASCADE,
    user_id VARCHAR(255), -- Supports Supabase Auth UUID, legacy integer IDs, or NULL for guests
    feedback_type VARCHAR(50) NOT NULL, -- 'CORRECT', 'INCORRECT', 'REPORT_ISSUE'
    user_correction VARCHAR(50), -- 'REAL', 'FAKE', or 'UNVERIFIED'
    user_comment TEXT,
    issue_category VARCHAR(100),
    original_prediction VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION,
    confidence_level VARCHAR(50),
    media_reference VARCHAR(500),
    analysis_version VARCHAR(50) DEFAULT '2.4.0',
    model_version JSONB DEFAULT '{}'::jsonb,
    forensic_findings JSONB DEFAULT '{}'::jsonb,
    agent_disagreements JSONB DEFAULT '{}'::jsonb,
    status VARCHAR(50) DEFAULT 'PENDING', -- 'PENDING', 'VERIFIED', 'REJECTED', 'USED_FOR_TRAINING'
    verification_status VARCHAR(50) DEFAULT 'PENDING', -- Backwards-compatibility alias
    verified_label VARCHAR(50), -- 'REAL', 'FAKE', or 'UNVERIFIED'
    verifier_notes TEXT,
    verified_by VARCHAR(255),
    verified_at TIMESTAMP WITH TIME ZONE,
    eligible_for_training BOOLEAN DEFAULT FALSE,
    dataset_version VARCHAR(50),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Idempotent column additions for existing schema upgrades
ALTER TABLE public.analysis_feedback ADD COLUMN IF NOT EXISTS user_correction VARCHAR(50);
ALTER TABLE public.analysis_feedback ADD COLUMN IF NOT EXISTS media_reference VARCHAR(500);
ALTER TABLE public.analysis_feedback ADD COLUMN IF NOT EXISTS status VARCHAR(50) DEFAULT 'PENDING';
ALTER TABLE public.analysis_feedback ADD COLUMN IF NOT EXISTS verified_label VARCHAR(50);
ALTER TABLE public.analysis_feedback ADD COLUMN IF NOT EXISTS dataset_version VARCHAR(50);

-- 3. Dedicated indexes for high-throughput queries, queue filtering, and deduplication
CREATE INDEX IF NOT EXISTS idx_analysis_feedback_analysis_id ON public.analysis_feedback(analysis_id);
CREATE INDEX IF NOT EXISTS idx_analysis_feedback_user_id ON public.analysis_feedback(user_id);
CREATE INDEX IF NOT EXISTS idx_analysis_feedback_status ON public.analysis_feedback(status);
CREATE INDEX IF NOT EXISTS idx_analysis_feedback_eligible ON public.analysis_feedback(eligible_for_training);
CREATE INDEX IF NOT EXISTS idx_analysis_feedback_created_at ON public.analysis_feedback(created_at DESC);

-- 4. Enable Row Level Security (RLS)
ALTER TABLE public.analysis_feedback ENABLE ROW LEVEL SECURITY;

-- 5. Explicit Least-Privilege Table Grants (Strict Target Isolation)
REVOKE ALL ON TABLE public.analysis_feedback FROM PUBLIC;
REVOKE ALL ON TABLE public.analysis_feedback FROM anon;
REVOKE ALL ON TABLE public.analysis_feedback FROM authenticated;

-- Grant authenticated users ONLY SELECT and INSERT (UPDATE and DELETE strictly withheld)
GRANT SELECT, INSERT ON TABLE public.analysis_feedback TO authenticated;

-- Grant service_role full management access (required for backend operations and reviewer workflows)
GRANT ALL ON TABLE public.analysis_feedback TO service_role;

-- 6. Clean up both Legacy schema.sql and Modern policy names to prevent 'OR' bypass
DROP POLICY IF EXISTS "Users can view analysis feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Users can insert own analysis feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Reviewers can update verification status" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Service role full access analysis_feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Users can view own feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Users can insert own feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Reviewers can update feedback" ON public.analysis_feedback;
DROP POLICY IF EXISTS "Service role can update feedback" ON public.analysis_feedback;

-- 7. Hardened Least-Privilege RLS Policies
-- Policy A: Full access for backend services using SUPABASE_SERVICE_ROLE_KEY
CREATE POLICY "Service role full access analysis_feedback"
    ON public.analysis_feedback FOR ALL
    USING (auth.role() = 'service_role')
    WITH CHECK (auth.role() = 'service_role');

-- Policy B: Authenticated users can view ONLY their own feedback submissions
CREATE POLICY "Users can view own feedback"
    ON public.analysis_feedback FOR SELECT
    USING (
        auth.role() = 'service_role' OR 
        (auth.uid() IS NOT NULL AND auth.uid()::text = user_id)
    );

-- Policy C: Authenticated users can insert feedback bound to their own verified identity
-- (Anonymous direct inserts are blocked; guest submissions flow via backend service_role)
CREATE POLICY "Users can insert own feedback"
    ON public.analysis_feedback FOR INSERT
    WITH CHECK (
        auth.role() = 'service_role' OR 
        (auth.uid() IS NOT NULL AND auth.uid()::text = user_id)
    );

-- Policy D: Only trusted backend service_role can update feedback (review determination & status)
-- (Ordinary authenticated users and direct PostgREST calls cannot update feedback fields)
CREATE POLICY "Service role can update feedback"
    ON public.analysis_feedback FOR UPDATE
    USING (auth.role() = 'service_role')
    WITH CHECK (auth.role() = 'service_role');
