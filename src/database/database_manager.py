"""
Reusable SQLite database utilities for the
AI-Powered Banking Support and Fraud Intelligence System.

Supports session management, chatbot interaction storage,
transaction assessments, recommendations, policy citations,
feedback management and dashboard analytics.

Local demonstration prototype. Fictional data only.
"""

import sqlite3
import uuid
import math
import json

from pathlib import Path
from contextlib import contextmanager


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATABASE_DIR = PROJECT_DIR / "database"

DATABASE_PATH = DATABASE_DIR / "banking_intelligence.db"

test_tables = (
    "chat_sessions",
    "chat_interactions",
    "fraud_assessments",
    "recommended_actions",
    "retrieved_sources",
    "feedback"
)

@contextmanager
def get_database_connection(database_path=None):
    """Provide a managed SQLite database connection."""

    if database_path is None:
        database_path = DATABASE_PATH

    database_path = Path(database_path)

    if not database_path.is_file():
        raise FileNotFoundError(database_path)

    connection = sqlite3.connect(
        database_path,
        timeout=30
    )

    try:

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA busy_timeout = 5000"
        )

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


def create_chat_session(session_id=None):
    """Create a new chatbot conversation session."""

    if session_id is None:

        session_id = str(uuid.uuid4())

    if not isinstance(session_id, str):

        raise TypeError(
            "Session ID must be a string."
        )

    session_id = session_id.strip()

    if not session_id:

        raise ValueError(
            "Session ID cannot be empty."
        )

    with get_database_connection() as connection:

        connection.execute(

            """
            INSERT INTO chat_sessions (
                session_id,
                session_status
            )
            VALUES (?, ?)
            """,

            (session_id, "Active")
        )

    return session_id


def get_chat_session(session_id):
    """Retrieve a conversation session by its ID."""

    with get_database_connection() as connection:

        row = connection.execute(

            """
            SELECT *
            FROM chat_sessions
            WHERE session_id = ?
            """,

            (session_id,)

        ).fetchone()

    return dict(row) if row is not None else None


def list_chat_sessions(status=None, limit=100, offset=0):
    """Retrieve conversation sessions with pagination."""

    if status not in (None, "Active", "Closed"):

        raise ValueError(
            "Status must be Active, Closed or None."
        )

    if type(limit) is not int or not 1 <= limit <= 1000:

        raise ValueError(
            "Limit must be an integer from 1 to 1000."
        )

    if type(offset) is not int or offset < 0:

        raise ValueError(
            "Offset must be a non-negative integer."
        )

    with get_database_connection() as connection:

        if status is None:

            rows = connection.execute(

                """
                SELECT *
                FROM chat_sessions
                ORDER BY created_at DESC, session_id DESC
                LIMIT ? OFFSET ?
                """,

                (limit, offset)

            ).fetchall()

        else:

            rows = connection.execute(

                """
                SELECT *
                FROM chat_sessions
                WHERE session_status = ?
                ORDER BY created_at DESC, session_id DESC
                LIMIT ? OFFSET ?
                """,

                (status, limit, offset)

            ).fetchall()

    return [dict(row) for row in rows]


def update_chat_session_status(session_id, status):
    """Update the status of an existing session."""

    if status not in ("Active", "Closed"):

        raise ValueError(
            "Status must be Active or Closed."
        )

    with get_database_connection() as connection:

        cursor = connection.execute(

            """
            UPDATE chat_sessions

            SET session_status = ?,
                updated_at = CURRENT_TIMESTAMP

            WHERE session_id = ?
            """,

            (status, session_id)
        )

        updated = cursor.rowcount == 1

    return updated


def delete_chat_session(session_id, confirm=False):
    """Delete a session and its dependent records."""

    if confirm is not True:

        raise ValueError(
            "Session deletion requires explicit confirmation."
        )

    with get_database_connection() as connection:

        cursor = connection.execute(

            """
            DELETE FROM chat_sessions
            WHERE session_id = ?
            """,

            (session_id,)
        )

        deleted = cursor.rowcount == 1

    return deleted


def count_chat_sessions():
    """Return the total number of conversation sessions."""

    with get_database_connection() as connection:

        count = connection.execute(

            """
            SELECT COUNT(*)
            FROM chat_sessions
            """

        ).fetchone()[0]

    return int(count)


def validate_chatbot_result(result):
    """Validate required integrated chatbot output fields."""

    if not isinstance(result, dict):
        raise TypeError(
            "Chatbot result must be a dictionary."
        )

    required_fields = [

        "query",
        "response",
        "predicted_intent",
        "knowledge_route",
        "emotion",
        "risk_level",
        "urgency",
        "response_type",
        "total_response_time_seconds"
    ]

    missing_fields = [

        field for field in required_fields

        if field not in result
    ]

    if missing_fields:

        raise ValueError(
            f"Missing chatbot fields: {missing_fields}"
        )

    for field in required_fields:

        if field == "total_response_time_seconds":
            continue

        if (

            not isinstance(result[field], str)

            or not result[field].strip()
        ):

            raise ValueError(
                f"Invalid chatbot field: {field}"
            )

    if result["risk_level"] not in (
        "Low", "Medium", "High"
    ):

        raise ValueError("Invalid risk level.")

    response_time = result[
        "total_response_time_seconds"
    ]

    if (

        isinstance(response_time, bool)

        or not isinstance(response_time, (int, float))

        or not math.isfinite(response_time)

        or response_time < 0
    ):

        raise ValueError("Invalid response time.")

    if result.get("automatic_action", False) is not False:

        raise ValueError(
            "Automatic banking actions are not supported."
        )

    return True


def save_chat_interaction(session_id, result):
    """Store a complete chatbot result atomically."""

    validate_chatbot_result(result)

    if not isinstance(session_id, str):

        raise TypeError("Session ID must be a string.")

    if not session_id.strip():

        raise ValueError("Session ID cannot be empty.")

    with get_database_connection() as connection:

        # Begin an atomic write transaction.

        connection.execute("BEGIN IMMEDIATE")

        # ----------------------------------------------------
        # VERIFY SESSION
        # ----------------------------------------------------

        session = connection.execute(

            """
            SELECT session_status
            FROM chat_sessions
            WHERE session_id = ?
            """,

            (session_id,)

        ).fetchone()

        if session is None:

            raise ValueError("Session does not exist.")

        if session["session_status"] != "Active":

            raise ValueError(
                "Cannot store interactions in a closed session."
            )

        # ----------------------------------------------------
        # STORE MAIN CHATBOT INTERACTION
        # ----------------------------------------------------

        validation_passed = result.get(
            "validation_passed"
        )

        if validation_passed is not None:

            validation_passed = int(
                bool(validation_passed)
            )

        cursor = connection.execute(

            """
            INSERT INTO chat_interactions (

                session_id,
                query,
                response,
                predicted_intent,
                knowledge_route,
                emotion,
                emotion_score,
                risk_level,
                urgency,
                escalation,
                risk_reason,
                response_type,
                response_time_seconds,
                fallback_used,
                fallback_reason,
                validation_passed,
                requires_review,
                automatic_action

            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,

            (

                session_id,

                result["query"],

                result["response"],

                result["predicted_intent"],

                result["knowledge_route"],

                result["emotion"],

                result.get("emotion_score"),

                result["risk_level"],

                result["urgency"],

                result.get("escalation"),

                result.get("risk_reason"),

                result["response_type"],

                result["total_response_time_seconds"],

                int(bool(
                    result.get("fallback_used", False)
                )),

                result.get("fallback_reason"),

                validation_passed,

                1,

                0
            )
        )

        interaction_id = cursor.lastrowid

        # ----------------------------------------------------
        # STORE TRANSACTION FRAUD ASSESSMENT
        # ----------------------------------------------------

        transaction = result.get(
            "transaction_analysis"
        )

        fraud_assessment_saved = False

        if transaction is not None:

            features = transaction[
                "transaction_features"
            ]

            connection.execute(

                """
                INSERT INTO fraud_assessments (

                    interaction_id,
                    amount_inr,
                    hour_of_day,
                    day_of_week,
                    fraud_score,
                    classification_threshold,
                    fraud_prediction,
                    prediction_label,
                    amount_rule_prediction,
                    model_rule_agreement,
                    model_name,
                    inference_time_ms,
                    score_calibrated

                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,

                (

                    interaction_id,

                    features["amount_inr"],

                    features["hour_of_day"],

                    features["day_of_week"],

                    transaction["fraud_score"],

                    transaction[
                        "classification_threshold"
                    ],

                    transaction["fraud_prediction"],

                    transaction["prediction_label"],

                    transaction[
                        "amount_rule_prediction"
                    ],

                    int(transaction[
                        "model_rule_agreement"
                    ]),

                    transaction.get("model_name"),

                    transaction.get("inference_time_ms"),

                    int(transaction.get(
                        "score_calibrated", False
                    ))
                )
            )

            fraud_assessment_saved = True

        # ----------------------------------------------------
        # STORE CUSTOMER AND STAFF RECOMMENDATIONS
        # ----------------------------------------------------

        action_count = 0

        action_groups = {

            "Customer": result.get(
                "customer_actions", []
            ),

            "Staff": result.get(
                "staff_actions", []
            )
        }

        for action_type, actions in action_groups.items():

            if not isinstance(actions, (list, tuple)):

                raise TypeError(
                    f"{action_type} actions must be a list."
                )

            for action_order, action_text in enumerate(
                actions, start=1
            ):

                if (

                    not isinstance(action_text, str)

                    or not action_text.strip()
                ):

                    raise ValueError(
                        "Invalid recommended action."
                    )

                connection.execute(

                    """
                    INSERT INTO recommended_actions (

                        interaction_id,
                        action_type,
                        action_text,
                        action_order,
                        action_status

                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,

                    (

                        interaction_id,

                        action_type,

                        action_text,

                        action_order,

                        "Recommendation only"
                    )
                )

                action_count += 1

        # ----------------------------------------------------
        # STORE RETRIEVED POLICY SOURCES
        # ----------------------------------------------------

        cited_chunk_ids = {

            source["chunk_id"]

            for source in result.get(
                "cited_sources", []
            )
        }

        source_count = 0

        saved_chunk_ids = set()

        for source in result.get(
            "retrieved_sources", []
        ):

            chunk_id = source["chunk_id"]

            if chunk_id in saved_chunk_ids:

                continue

            connection.execute(

                """
                INSERT INTO retrieved_sources (

                    interaction_id,
                    chunk_id,
                    source_file,
                    section,
                    similarity_score,
                    retrieval_rank,
                    cited

                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,

                (

                    interaction_id,

                    chunk_id,

                    source["source"],

                    source.get("section"),

                    source.get("similarity_score"),

                    source_count + 1,

                    int(chunk_id in cited_chunk_ids)
                )
            )

            saved_chunk_ids.add(chunk_id)

            source_count += 1

        if not cited_chunk_ids.issubset(saved_chunk_ids):

            raise ValueError(
                "Cited sources must exist in retrieved sources."
            )

        # ----------------------------------------------------
        # UPDATE SESSION TIMESTAMP
        # ----------------------------------------------------

        connection.execute(

            """
            UPDATE chat_sessions

            SET updated_at = CURRENT_TIMESTAMP

            WHERE session_id = ?
            """,

            (session_id,)
        )

    # All records committed by connection utility.

    return {

        "interaction_id": interaction_id,

        "session_id": session_id,

        "interaction_saved": True,

        "fraud_assessment_saved":
            fraud_assessment_saved,

        "recommended_actions_saved": action_count,

        "retrieved_sources_saved": source_count,

        "cited_sources_saved": len(cited_chunk_ids)
    }


def validate_pagination(limit, offset):
    """Validate database pagination parameters."""

    if type(limit) is not int or not 1 <= limit <= 1000:

        raise ValueError(
            "Limit must be an integer from 1 to 1000."
        )

    if type(offset) is not int or offset < 0:

        raise ValueError(
            "Offset must be a non-negative integer."
        )


def get_chat_interaction(interaction_id):
    """Retrieve an interaction and its associated records."""

    with get_database_connection() as connection:

        connection.execute("BEGIN")

        interaction = connection.execute(

            """
            SELECT *
            FROM chat_interactions
            WHERE interaction_id = ?
            """,

            (interaction_id,)

        ).fetchone()

        if interaction is None:

            return None

        fraud_assessment = connection.execute(

            """
            SELECT *
            FROM fraud_assessments
            WHERE interaction_id = ?
            """,

            (interaction_id,)

        ).fetchone()

        actions = connection.execute(

            """
            SELECT *
            FROM recommended_actions
            WHERE interaction_id = ?
            ORDER BY action_type, action_order
            """,

            (interaction_id,)

        ).fetchall()

        sources = connection.execute(

            """
            SELECT *
            FROM retrieved_sources
            WHERE interaction_id = ?
            ORDER BY retrieval_rank
            """,

            (interaction_id,)

        ).fetchall()

        feedback_records = connection.execute(

            """
            SELECT *
            FROM feedback
            WHERE interaction_id = ?
            ORDER BY feedback_id
            """,

            (interaction_id,)

        ).fetchall()

    result = dict(interaction)

    result["transaction_analysis"] = (

        dict(fraud_assessment)

        if fraud_assessment is not None

        else None
    )

    result["customer_actions"] = [

        row["action_text"]

        for row in actions

        if row["action_type"] == "Customer"
    ]

    result["staff_actions"] = [

        row["action_text"]

        for row in actions

        if row["action_type"] == "Staff"
    ]

    result["retrieved_sources"] = [

        dict(row)

        for row in sources
    ]

    result["cited_sources"] = [

        dict(row)

        for row in sources

        if row["cited"] == 1
    ]

    result["feedback"] = [

        dict(row)

        for row in feedback_records
    ]

    return result


def get_session_history(session_id, limit=100, offset=0):
    """Retrieve conversation history in chronological order."""

    validate_pagination(limit, offset)

    with get_database_connection() as connection:

        rows = connection.execute(

            """
            SELECT *
            FROM chat_interactions
            WHERE session_id = ?
            ORDER BY interaction_id ASC
            LIMIT ? OFFSET ?
            """,

            (session_id, limit, offset)

        ).fetchall()

    return [dict(row) for row in rows]


def list_chat_interactions(
    intent=None,
    risk_level=None,
    session_id=None,
    limit=100,
    offset=0
):
    """Retrieve filtered chatbot interaction records."""

    validate_pagination(limit, offset)

    if risk_level not in (
        None, "Low", "Medium", "High"
    ):

        raise ValueError("Invalid risk level.")

    conditions = []

    parameters = []

    if intent is not None:

        conditions.append(
            "predicted_intent = ?"
        )

        parameters.append(intent)

    if risk_level is not None:

        conditions.append(
            "risk_level = ?"
        )

        parameters.append(risk_level)

    if session_id is not None:

        conditions.append(
            "session_id = ?"
        )

        parameters.append(session_id)

    query = """
        SELECT *
        FROM chat_interactions
    """

    if conditions:

        query += (

            " WHERE "

            + " AND ".join(conditions)
        )

    query += """

        ORDER BY interaction_id DESC

        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with get_database_connection() as connection:

        rows = connection.execute(

            query,

            parameters

        ).fetchall()

    return [dict(row) for row in rows]


def list_fraud_assessments(
    prediction=None,
    limit=100,
    offset=0
):
    """Retrieve transaction assessments with optional filtering."""

    validate_pagination(limit, offset)

    if prediction is not None:

        if (

            type(prediction) is not int

            or prediction not in (0, 1)
        ):

            raise ValueError(
                "Prediction must be 0, 1 or None."
            )

    query = """

        SELECT

            f.*,

            i.session_id,

            i.query,

            i.risk_level,

            i.urgency

        FROM fraud_assessments AS f

        INNER JOIN chat_interactions AS i

            ON f.interaction_id = i.interaction_id
    """

    parameters = []

    if prediction is not None:

        query += " WHERE f.fraud_prediction = ?"

        parameters.append(prediction)

    query += """

        ORDER BY f.assessment_id DESC

        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with get_database_connection() as connection:

        rows = connection.execute(

            query,

            parameters

        ).fetchall()

    return [dict(row) for row in rows]


def get_dashboard_statistics():
    """Calculate database-wide dashboard statistics."""

    with get_database_connection() as connection:

        # Consistent snapshot for all statistics.

        connection.execute("BEGIN")

        session_stats = connection.execute(

            """
            SELECT

                COUNT(*) AS total_sessions,

                COALESCE(
                    SUM(session_status = 'Active'), 0
                ) AS active_sessions,

                COALESCE(
                    SUM(session_status = 'Closed'), 0
                ) AS closed_sessions

            FROM chat_sessions
            """

        ).fetchone()

        interaction_stats = connection.execute(

            """
            SELECT

                COUNT(*) AS total_interactions,

                COALESCE(
                    SUM(risk_level = 'High'), 0
                ) AS high_risk_interactions,

                COALESCE(
                    SUM(risk_level = 'Medium'), 0
                ) AS medium_risk_interactions,

                COALESCE(
                    SUM(risk_level = 'Low'), 0
                ) AS low_risk_interactions,

                COALESCE(
                    SUM(fallback_used), 0
                ) AS fallback_interactions,

                AVG(response_time_seconds)
                    AS average_response_time_seconds

            FROM chat_interactions
            """

        ).fetchone()

        fraud_stats = connection.execute(

            """
            SELECT

                COUNT(*) AS total_transactions_assessed,

                COALESCE(
                    SUM(fraud_prediction = 1), 0
                ) AS flagged_transactions,

                COALESCE(
                    SUM(fraud_prediction = 0), 0
                ) AS not_flagged_transactions,

                COALESCE(
                    SUM(model_rule_agreement = 0), 0
                ) AS model_rule_disagreements

            FROM fraud_assessments
            """

        ).fetchone()

        feedback_stats = connection.execute(

            """
            SELECT

                COUNT(*) AS total_feedback,

                AVG(rating) AS average_rating

            FROM feedback
            """

        ).fetchone()

        intent_distribution = connection.execute(

            """
            SELECT

                predicted_intent AS category,

                COUNT(*) AS count

            FROM chat_interactions

            GROUP BY predicted_intent

            ORDER BY count DESC, category
            """

        ).fetchall()

        risk_distribution = connection.execute(

            """
            SELECT

                risk_level AS category,

                COUNT(*) AS count

            FROM chat_interactions

            GROUP BY risk_level
            """

        ).fetchall()

        emotion_distribution = connection.execute(

            """
            SELECT

                emotion AS category,

                COUNT(*) AS count

            FROM chat_interactions

            GROUP BY emotion

            ORDER BY count DESC, category
            """

        ).fetchall()

        response_type_distribution = connection.execute(

            """
            SELECT

                response_type AS category,

                COUNT(*) AS count

            FROM chat_interactions

            GROUP BY response_type

            ORDER BY count DESC, category
            """

        ).fetchall()

        daily_interactions = connection.execute(

            """
            SELECT

                DATE(created_at) AS date,

                COUNT(*) AS count

            FROM chat_interactions

            GROUP BY DATE(created_at)

            ORDER BY date DESC

            LIMIT 30
            """

        ).fetchall()

    statistics = {

        **dict(session_stats),

        **dict(interaction_stats),

        **dict(fraud_stats),

        **dict(feedback_stats)
    }

    total_interactions = statistics[
        "total_interactions"
    ]

    total_transactions = statistics[
        "total_transactions_assessed"
    ]

    statistics["fallback_rate_percent"] = (

        round(

            statistics["fallback_interactions"]

            / total_interactions * 100,

            2
        )

        if total_interactions > 0

        else None
    )

    statistics["transaction_flag_rate_percent"] = (

        round(

            statistics["flagged_transactions"]

            / total_transactions * 100,

            2
        )

        if total_transactions > 0

        else None
    )

    for field in (

        "average_response_time_seconds",

        "average_rating"
    ):

        if statistics[field] is not None:

            statistics[field] = round(

                statistics[field],

                4
            )

    statistics["intent_distribution"] = [

        dict(row)

        for row in intent_distribution
    ]

    statistics["risk_distribution"] = [

        dict(row)

        for row in risk_distribution
    ]

    statistics["emotion_distribution"] = [

        dict(row)

        for row in emotion_distribution
    ]

    statistics["response_type_distribution"] = [

        dict(row)

        for row in response_type_distribution
    ]

    statistics["daily_interactions"] = [

        dict(row)

        for row in reversed(daily_interactions)
    ]

    return statistics


def validate_feedback_input(rating, comments=None):

    if type(rating) is not int or not 1 <= rating <= 5:
        raise ValueError("Rating must be an integer from 1 to 5.")

    if comments is not None:
        if not isinstance(comments, str):
            raise TypeError("Comments must be a string.")

        if len(comments) > 2000:
            raise ValueError("Comments cannot exceed 2000 characters.")

        comments = comments.strip() or None

    return rating, comments


def add_feedback(interaction_id, rating, comments=None):

    rating, comments = validate_feedback_input(rating, comments)

    with get_database_connection() as conn:

        conn.execute("BEGIN IMMEDIATE")

        exists = conn.execute(
            """
            SELECT 1 FROM chat_interactions
            WHERE interaction_id = ?
            """,
            (interaction_id,)
        ).fetchone()

        if exists is None:
            raise ValueError("Interaction does not exist.")

        cursor = conn.execute(
            """
            INSERT INTO feedback
            (interaction_id, rating, comments)
            VALUES (?, ?, ?)
            """,
            (interaction_id, rating, comments)
        )

        return cursor.lastrowid


def get_feedback(feedback_id):

    with get_database_connection() as conn:

        row = conn.execute(
            """
            SELECT * FROM feedback
            WHERE feedback_id = ?
            """,
            (feedback_id,)
        ).fetchone()

        return dict(row) if row else None


def list_feedback(
    interaction_id=None,
    rating=None,
    limit=100,
    offset=0
):

    validate_pagination(limit, offset)

    if rating is not None:
        validate_feedback_input(rating)

    query = """
        SELECT f.*, i.session_id, i.query,
               i.predicted_intent, i.risk_level
        FROM feedback AS f
        JOIN chat_interactions AS i
        ON f.interaction_id = i.interaction_id
        WHERE 1 = 1
    """

    parameters = []

    if interaction_id is not None:
        query += " AND f.interaction_id = ?"
        parameters.append(interaction_id)

    if rating is not None:
        query += " AND f.rating = ?"
        parameters.append(rating)

    query += " ORDER BY f.feedback_id DESC LIMIT ? OFFSET ?"

    parameters.extend([limit, offset])

    with get_database_connection() as conn:

        rows = conn.execute(query, parameters).fetchall()

        return [dict(row) for row in rows]


def update_feedback(feedback_id, rating, comments=None):

    rating, comments = validate_feedback_input(rating, comments)

    with get_database_connection() as conn:

        cursor = conn.execute(
            """
            UPDATE feedback
            SET rating = ?, comments = ?
            WHERE feedback_id = ?
            """,
            (rating, comments, feedback_id)
        )

        return cursor.rowcount == 1


def delete_feedback(feedback_id, confirm=False):

    if confirm is not True:
        raise ValueError("Deletion requires confirmation.")

    with get_database_connection() as conn:

        cursor = conn.execute(
            "DELETE FROM feedback WHERE feedback_id = ?",
            (feedback_id,)
        )

        return cursor.rowcount == 1


def delete_chat_interaction(interaction_id, confirm=False):

    if confirm is not True:
        raise ValueError("Deletion requires confirmation.")

    with get_database_connection() as conn:

        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute(
            """
            SELECT session_id FROM chat_interactions
            WHERE interaction_id = ?
            """,
            (interaction_id,)
        ).fetchone()

        if row is None:
            return False

        cursor = conn.execute(
            """
            DELETE FROM chat_interactions
            WHERE interaction_id = ?
            """,
            (interaction_id,)
        )

        deleted = cursor.rowcount == 1

        if deleted:
            conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (row["session_id"],)
            )

        return deleted


def get_table_counts():
    """Count records in the six known database tables."""

    with get_database_connection() as connection:

        return {

            table: connection.execute(

                f"SELECT COUNT(*) FROM {table}"

            ).fetchone()[0]

            for table in test_tables
        }

__all__ = ['get_database_connection', 'create_chat_session', 'get_chat_session', 'list_chat_sessions', 'update_chat_session_status', 'delete_chat_session', 'count_chat_sessions', 'validate_chatbot_result', 'save_chat_interaction', 'validate_pagination', 'get_chat_interaction', 'get_session_history', 'list_chat_interactions', 'list_fraud_assessments', 'get_dashboard_statistics', 'validate_feedback_input', 'add_feedback', 'get_feedback', 'list_feedback', 'update_feedback', 'delete_feedback', 'delete_chat_interaction', 'get_table_counts']
