-- Banking Intelligence Database Indexes

CREATE INDEX IF NOT EXISTS
            idx_interactions_session_created

        ON chat_interactions (
            session_id,
            created_at
        );

CREATE INDEX IF NOT EXISTS
            idx_interactions_risk

        ON chat_interactions (
            risk_level
        );

CREATE INDEX IF NOT EXISTS
            idx_interactions_intent

        ON chat_interactions (
            predicted_intent
        );

CREATE INDEX IF NOT EXISTS
            idx_interactions_created

        ON chat_interactions (
            created_at
        );

CREATE INDEX IF NOT EXISTS
            idx_fraud_prediction

        ON fraud_assessments (
            fraud_prediction
        );

CREATE INDEX IF NOT EXISTS
            idx_actions_interaction

        ON recommended_actions (
            interaction_id
        );

CREATE INDEX IF NOT EXISTS
            idx_sources_chunk

        ON retrieved_sources (
            chunk_id
        );

CREATE INDEX IF NOT EXISTS
            idx_feedback_interaction

        ON feedback (
            interaction_id
        );
