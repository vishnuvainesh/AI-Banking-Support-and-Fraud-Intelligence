-- Banking Intelligence Database Schema
-- Academic demonstration prototype

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS chat_sessions (

            session_id TEXT PRIMARY KEY NOT NULL,

            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            updated_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            session_status TEXT NOT NULL
                DEFAULT 'Active'
                CHECK (
                    session_status IN ('Active', 'Closed')
                )
        );

CREATE TABLE IF NOT EXISTS chat_interactions (

            interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id TEXT NOT NULL,

            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            query TEXT NOT NULL
                CHECK (length(trim(query)) > 0),

            response TEXT NOT NULL
                CHECK (length(trim(response)) > 0),

            predicted_intent TEXT NOT NULL,

            knowledge_route TEXT NOT NULL,

            emotion TEXT NOT NULL,

            emotion_score REAL
                CHECK (
                    emotion_score BETWEEN 0 AND 1
                ),

            risk_level TEXT NOT NULL
                CHECK (
                    risk_level IN ('Low', 'Medium', 'High')
                ),

            urgency TEXT NOT NULL,

            escalation TEXT,

            risk_reason TEXT,

            response_type TEXT NOT NULL,

            response_time_seconds REAL NOT NULL
                CHECK (response_time_seconds >= 0),

            fallback_used INTEGER NOT NULL DEFAULT 0
                CHECK (fallback_used IN (0, 1)),

            fallback_reason TEXT,

            validation_passed INTEGER
                CHECK (validation_passed IN (0, 1)),

            requires_review INTEGER NOT NULL DEFAULT 1
                CHECK (requires_review IN (0, 1)),

            automatic_action INTEGER NOT NULL DEFAULT 0
                CHECK (automatic_action = 0),

            FOREIGN KEY (session_id)
                REFERENCES chat_sessions(session_id)
                ON DELETE CASCADE
        );

CREATE TABLE IF NOT EXISTS fraud_assessments (

            assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,

            interaction_id INTEGER NOT NULL UNIQUE,

            amount_inr REAL NOT NULL
                CHECK (amount_inr > 0),

            hour_of_day INTEGER NOT NULL
                CHECK (hour_of_day BETWEEN 0 AND 23),

            day_of_week TEXT NOT NULL
                CHECK (
                    day_of_week IN (
                        'Monday',
                        'Tuesday',
                        'Wednesday',
                        'Thursday',
                        'Friday',
                        'Saturday',
                        'Sunday'
                    )
                ),

            fraud_score REAL NOT NULL
                CHECK (fraud_score BETWEEN 0 AND 1),

            classification_threshold REAL NOT NULL
                CHECK (
                    classification_threshold BETWEEN 0 AND 1
                ),

            fraud_prediction INTEGER NOT NULL
                CHECK (fraud_prediction IN (0, 1)),

            prediction_label TEXT NOT NULL,

            amount_rule_prediction INTEGER NOT NULL
                CHECK (amount_rule_prediction IN (0, 1)),

            model_rule_agreement INTEGER NOT NULL
                CHECK (model_rule_agreement IN (0, 1)),

            model_name TEXT,

            inference_time_ms REAL
                CHECK (inference_time_ms >= 0),

            score_calibrated INTEGER NOT NULL DEFAULT 0
                CHECK (score_calibrated IN (0, 1)),

            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (interaction_id)
                REFERENCES chat_interactions(interaction_id)
                ON DELETE CASCADE
        );

CREATE TABLE IF NOT EXISTS recommended_actions (

            action_id INTEGER PRIMARY KEY AUTOINCREMENT,

            interaction_id INTEGER NOT NULL,

            action_type TEXT NOT NULL
                CHECK (
                    action_type IN ('Customer', 'Staff')
                ),

            action_text TEXT NOT NULL,

            action_order INTEGER NOT NULL
                CHECK (action_order >= 1),

            action_status TEXT NOT NULL
                DEFAULT 'Recommendation only'
                CHECK (
                    action_status = 'Recommendation only'
                ),

            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            UNIQUE (
                interaction_id,
                action_type,
                action_order
            ),

            FOREIGN KEY (interaction_id)
                REFERENCES chat_interactions(interaction_id)
                ON DELETE CASCADE
        );

CREATE TABLE IF NOT EXISTS retrieved_sources (

            source_id INTEGER PRIMARY KEY AUTOINCREMENT,

            interaction_id INTEGER NOT NULL,

            chunk_id TEXT NOT NULL,

            source_file TEXT NOT NULL,

            section TEXT,

            similarity_score REAL
                CHECK (
                    similarity_score BETWEEN -1.000001
                    AND 1.000001
                ),

            retrieval_rank INTEGER NOT NULL
                CHECK (retrieval_rank >= 1),

            cited INTEGER NOT NULL DEFAULT 0
                CHECK (cited IN (0, 1)),

            UNIQUE (interaction_id, chunk_id),

            FOREIGN KEY (interaction_id)
                REFERENCES chat_interactions(interaction_id)
                ON DELETE CASCADE
        );

CREATE TABLE IF NOT EXISTS feedback (

            feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,

            interaction_id INTEGER NOT NULL,

            rating INTEGER NOT NULL
                CHECK (rating BETWEEN 1 AND 5),

            comments TEXT,

            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (interaction_id)
                REFERENCES chat_interactions(interaction_id)
                ON DELETE CASCADE
        );
