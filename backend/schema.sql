-- PostgreSQL Schema for SatyaDrishti
-- To be executed in your Supabase SQL Editor

-- 1. Users Table
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Analysis History Table
CREATE TABLE IF NOT EXISTS analysis_history (
    id VARCHAR(255) PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    user_name VARCHAR(255) DEFAULT 'Guest',
    file_name VARCHAR(255) NOT NULL,
    media_type VARCHAR(50) NOT NULL,
    prediction VARCHAR(50) DEFAULT 'PROCESSING',
    confidence DOUBLE PRECISION DEFAULT 0.0,
    report_path VARCHAR(500),
    file_path VARCHAR(500),
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Agent Timeline Logs Table
CREATE TABLE IF NOT EXISTS agent_logs (
    id SERIAL PRIMARY KEY,
    analysis_id VARCHAR(255) REFERENCES analysis_history(id) ON DELETE CASCADE,
    agent_name VARCHAR(255) NOT NULL,
    status VARCHAR(50) NOT NULL,
    duration DOUBLE PRECISION NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Reports Table
CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    analysis_id VARCHAR(255) UNIQUE REFERENCES analysis_history(id) ON DELETE CASCADE,
    report_url VARCHAR(500) NOT NULL,
    report_path VARCHAR(500),
    file_size INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Real-Time Monitoring Sessions Table
CREATE TABLE IF NOT EXISTS monitoring_sessions (
    id VARCHAR(255) PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    user_name VARCHAR(255) DEFAULT 'Guest',
    started_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP WITH TIME ZONE,
    status VARCHAR(50) DEFAULT 'active',
    frames_received INTEGER DEFAULT 0,
    frames_analyzed INTEGER DEFAULT 0,
    frames_skipped INTEGER DEFAULT 0,
    deepfake_detections INTEGER DEFAULT 0,
    average_confidence DOUBLE PRECISION DEFAULT 0.0,
    average_latency_ms DOUBLE PRECISION DEFAULT 0.0,
    final_verdict VARCHAR(50) DEFAULT 'REAL',
    final_risk VARCHAR(50) DEFAULT 'LOW'
);

-- 6. Real-Time Monitoring Events Table
CREATE TABLE IF NOT EXISTS monitoring_events (
    id VARCHAR(255) PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES monitoring_sessions(id) ON DELETE CASCADE,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    verdict VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    risk_level VARCHAR(50) NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    trigger_reason TEXT
);

-- Enable RLS for Security
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE monitoring_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE monitoring_events ENABLE ROW LEVEL SECURITY;

-- ====================================================================
-- Row Level Security (RLS) Policies for Multi-Tenant Data Isolation
-- ====================================================================

-- 1. Users Table Policies
-- Users can view and update only their own profile
CREATE POLICY "Users can view own profile"
    ON users FOR SELECT
    USING (auth.uid()::text = id::text);

CREATE POLICY "Users can update own profile"
    ON users FOR UPDATE
    USING (auth.uid()::text = id::text);

-- 2. Analysis History Policies
-- Users can only view their own forensic analyses
CREATE POLICY "Users can view own analysis history"
    ON analysis_history FOR SELECT
    USING (auth.uid()::text = user_id::text);

-- Users can insert their own analyses
CREATE POLICY "Users can insert own analysis history"
    ON analysis_history FOR INSERT
    WITH CHECK (auth.uid()::text = user_id::text);

-- Users can delete their own analyses
CREATE POLICY "Users can delete own analysis history"
    ON analysis_history FOR DELETE
    USING (auth.uid()::text = user_id::text);

-- 3. Agent Logs Policies
-- Users can view agent logs associated with their own analyses
CREATE POLICY "Users can view agent logs for own analysis"
    ON agent_logs FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM analysis_history
            WHERE analysis_history.id = agent_logs.analysis_id
            AND analysis_history.user_id::text = auth.uid()::text
        )
    );

-- 4. Reports Policies
-- Users can view reports associated with their own analyses
CREATE POLICY "Users can view own reports"
    ON reports FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM analysis_history
            WHERE analysis_history.id = reports.analysis_id
            AND analysis_history.user_id::text = auth.uid()::text
        )
    );

-- 5. Real-Time Monitoring Sessions Policies
-- Users can view, insert, and update their own monitoring sessions
CREATE POLICY "Users can view own monitoring sessions"
    ON monitoring_sessions FOR SELECT
    USING (auth.uid()::text = user_id::text);

CREATE POLICY "Users can insert own monitoring sessions"
    ON monitoring_sessions FOR INSERT
    WITH CHECK (auth.uid()::text = user_id::text);

CREATE POLICY "Users can update own monitoring sessions"
    ON monitoring_sessions FOR UPDATE
    USING (auth.uid()::text = user_id::text);

-- 6. Real-Time Monitoring Events Policies
-- Users can view events from their own monitoring sessions
CREATE POLICY "Users can view own monitoring events"
    ON monitoring_events FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM monitoring_sessions
            WHERE monitoring_sessions.id = monitoring_events.session_id
            AND monitoring_sessions.user_id::text = auth.uid()::text
        )
    );

-- 7. User Analysis Feedback & Continuous Learning Queue Table
CREATE TABLE IF NOT EXISTS analysis_feedback (
    id VARCHAR(255) PRIMARY KEY,
    analysis_id VARCHAR(255) REFERENCES analysis_history(id) ON DELETE CASCADE,
    user_id VARCHAR(255), -- Supports Supabase Auth UUID, legacy integer IDs, or NULL for guests
    feedback_type VARCHAR(50) NOT NULL, -- 'CORRECT', 'INCORRECT', 'REPORT_ISSUE'
    user_correction VARCHAR(50), -- User-selected correction: 'REAL', 'FAKE', or 'UNVERIFIED'
    user_comment TEXT,
    issue_category VARCHAR(100),
    original_prediction VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION,
    confidence_level VARCHAR(50),
    media_reference VARCHAR(500), -- File path or storage URL to analysed media
    analysis_version VARCHAR(50) DEFAULT '2.4.0',
    model_version JSONB DEFAULT '{}'::jsonb,
    forensic_findings JSONB DEFAULT '{}'::jsonb,
    agent_disagreements JSONB DEFAULT '{}'::jsonb,
    status VARCHAR(50) DEFAULT 'PENDING', -- 'PENDING', 'VERIFIED', 'REJECTED', 'USED_FOR_TRAINING'
    verification_status VARCHAR(50) DEFAULT 'PENDING', -- Backwards compatibility alias
    verified_label VARCHAR(50), -- Official determination: 'REAL', 'FAKE', or 'UNVERIFIED'
    verifier_notes TEXT,
    verified_by VARCHAR(255),
    verified_at TIMESTAMP WITH TIME ZONE,
    eligible_for_training BOOLEAN DEFAULT FALSE,
    dataset_version VARCHAR(50),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Graceful schema migrations if table already exists
ALTER TABLE analysis_feedback ADD COLUMN IF NOT EXISTS user_correction VARCHAR(50);
ALTER TABLE analysis_feedback ADD COLUMN IF NOT EXISTS media_reference VARCHAR(500);
ALTER TABLE analysis_feedback ADD COLUMN IF NOT EXISTS status VARCHAR(50) DEFAULT 'PENDING';
ALTER TABLE analysis_feedback ADD COLUMN IF NOT EXISTS verified_label VARCHAR(50);
ALTER TABLE analysis_feedback ADD COLUMN IF NOT EXISTS dataset_version VARCHAR(50);

ALTER TABLE analysis_feedback ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Users can insert own analysis feedback"
    ON analysis_feedback FOR INSERT
    WITH CHECK (auth.role() = 'service_role' OR (auth.uid() IS NOT NULL AND auth.uid()::text = user_id) OR user_id IS NULL);

CREATE POLICY "Users can view analysis feedback"
    ON analysis_feedback FOR SELECT
    USING (auth.role() = 'service_role' OR (auth.uid() IS NOT NULL AND auth.uid()::text = user_id));

CREATE POLICY "Reviewers can update verification status"
    ON analysis_feedback FOR UPDATE
    USING (auth.role() = 'service_role' OR (auth.jwt()->>'role' IN ('admin', 'forensic_reviewer', 'reviewer')));

-- 8. Service Role Bypass Policies (Full access for backend services using SUPABASE_SERVICE_ROLE_KEY)
CREATE POLICY "Service role full access users" ON users FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access analysis_history" ON analysis_history FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access agent_logs" ON agent_logs FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access reports" ON reports FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access monitoring_sessions" ON monitoring_sessions FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access monitoring_events" ON monitoring_events FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access analysis_feedback" ON analysis_feedback FOR ALL USING (auth.role() = 'service_role');
