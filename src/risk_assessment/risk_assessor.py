"""Policy-based banking risk and action assessment."""

import json
import re
import math
import time
import unicodedata

import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

RISK_MODEL_DIR = (
    PROJECT_DIR / "models" / "risk_assessment"
)

FRAUD_MODEL_DIR = (
    PROJECT_DIR / "models" / "fraud_detection"
)


# ============================================================
# LOAD RISK CONFIGURATION
# ============================================================

with open(
    RISK_MODEL_DIR / "risk_config.json",
    "r",
    encoding="utf-8"
) as file:

    risk_config = json.load(file)

thresholds = risk_config["fraud_amount_thresholds"]


# ============================================================
# LOAD ACTION CONFIGURATION
# ============================================================

with open(
    RISK_MODEL_DIR / "action_config.json",
    "r",
    encoding="utf-8"
) as file:

    action_config = json.load(file)

action_rules = action_config["action_rules"]


# ============================================================
# LOAD FRAUD MODEL CONFIGURATION
# ============================================================

with open(
    FRAUD_MODEL_DIR / "model_metadata.json",
    "r",
    encoding="utf-8"
) as file:

    fraud_metadata = json.load(file)

fraud_features = fraud_metadata["features"]

fraud_threshold = float(
    fraud_metadata["classification_threshold"]
)

amount_rule_threshold = float(
    fraud_metadata["amount_rule_threshold"]
)


# ============================================================
# LOAD EXISTING TRAINED FRAUD MODEL
# ============================================================

fraud_model = joblib.load(
    FRAUD_MODEL_DIR
    / "gradient_boosting_model.joblib"
)

fraud_class_index = list(
    fraud_model.classes_
).index(1)

# ============================================================
# RISK INDICATORS AND DAY CATEGORIES
# ============================================================

fraud_patterns = ['\\bunauthori[sz]ed\\b',
 '\\bfraudulent\\b',
 '\\bwithout my (permission|consent|knowledge)\\b',
 '\\b(?:i )?did not (make|authori[sz]e|request)\\b',
 "\\b(?:i )?didn't (make|authori[sz]e|request)\\b",
 '\\bunknown (transaction|debit|payment|charge)\\b',
 '\\bunrecognized (transaction|payment|charge)\\b',
 '\\bmoney (was )?stolen\\b',
 '\\b(?:someone|somebody).{0,50}(?:used my card|transferred|withdrew|debited)\\b']

high_risk_patterns = {'Multiple suspected fraudulent transactions': ['\\bmultiple.{0,40}(?:transactions|debits|payments|charges)\\b',
                                                '\\bseveral.{0,40}(?:transactions|debits|payments|charges)\\b'],
 'Suspected SIM swap': ['\\bsim swap\\b', '\\bsim cloning\\b'],
 'Suspected phishing or credential compromise': ['\\bphishing\\b',
                                                 '\\bvishing\\b',
                                                 '\\b(?:asking|asked|asks|requesting|requested).{0,40}\\b(?:otp|cvv|pin|password)\\b',
                                                 '\\b(?:shared|entered|revealed|gave).{0,30}\\b(?:otp|cvv|pin|password)\\b',
                                                 '\\b(?:used|stole).{0,20}\\bmy '
                                                 'otp\\b',
                                                 '\\b(?:otp|verification '
                                                 "code).{0,30}(?:didn't request|did "
                                                 'not request)\\b',
                                                 '\\bunrequested otp\\b'],
 'Suspected account takeover': ['\\baccount takeover\\b',
                                '\\baccount (?:was |has been )?hacked\\b',
                                '\\bsomeone.{0,30}(?:accessed|logged into).{0,20}my '
                                'account\\b'],
 'Cross-border suspected fraud': ['\\binternational\\b',
                                  '\\bcross.border\\b',
                                  '\\boverseas transaction\\b']}

medium_risk_patterns = {'Unauthorized recurring charge': ['\\brecurring (?:charge|payment|debit)\\b'],
 'Merchant dispute': ['\\bmerchant dispute\\b',
                      '\\bgoods.{0,20}not received\\b',
                      '\\bpaid.{0,40}not delivered\\b'],
 'Account restriction or freeze': ['\\baccount.{0,25}(?:restricted|frozen|blocked)\\b'],
 'Loan repayment difficulty': ['\\blost my job\\b',
                               "\\b(?:cannot|can't|unable "
                               'to).{0,30}(?:pay|repay).{0,20}(?:loan|emi)\\b',
                               '\\bpause.{0,20}\\bemi',
                               '\\bloan restructuring\\b'],
 'Account access problem': ['\\blocked out\\b',
                            "\\b(?:cannot|can't|unable to).{0,20}(?:log "
                            'in|login|access)\\b'],
 'Unresolved payment or refund dispute': ['\\brefund.{0,30}(?:pending|delayed|not '
                                          'received)\\b',
                                          '\\bfailed.{0,30}(?:transaction|payment)\\b',
                                          '\\b(?:transaction|payment).{0,20}failed\\b',
                                          '\\bcash not dispensed\\b']}

low_risk_patterns = {'Suspected duplicate charge': ['\\bduplicate (?:charge|debit|payment)\\b',
                                '\\b(?:charged|debited) twice\\b'],
 'Subscription dispute': ['\\bsubscription (?:dispute|charge)\\b']}

routine_query_patterns = ['\\b(?:what|how|when|which|can i)\\b.{0,100}\\b(?:cibil|interest '
 'rate|eligibility|documents|kyc|account balance|loan|joint account)\\b',
 '\\b(?:minimum|maximum).{0,40}(?:loan|cibil|interest)\\b']

valid_days = {'sunday': 'Sunday',
 'tuesday': 'Tuesday',
 'saturday': 'Saturday',
 'friday': 'Friday',
 'wednesday': 'Wednesday',
 'monday': 'Monday',
 'thursday': 'Thursday'}

# ============================================================
# RISK AND ACTION ASSESSMENT FUNCTIONS
# ============================================================

def normalize_risk_query(query):

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    if not query.strip():

        raise ValueError(
            "Query cannot be empty."
        )

    query = unicodedata.normalize(
        "NFKC", query
    )

    query = query.replace("’", "'")

    query = query.lower()

    return re.sub(
        r"\s+", " ", query
    ).strip()


def extract_transaction_amounts(query):

    text = normalize_risk_query(query)

    number_pattern = (
        r"(\d[\d,]*(?:\.\d+)?)"
        r"\s*(lakh|lakhs|lac|lacs|crore|crores|k|l)?"
    )

    patterns = [
        r"(?:₹|\brs\.?\s*|\binr\s*)\s*"
        + number_pattern,

        number_pattern
        + r"\s*(?:rupees|inr|rs\.?)\b"
    ]

    multipliers = {
        "k": 1000,
        "l": 100000,
        "lakh": 100000,
        "lakhs": 100000,
        "lac": 100000,
        "lacs": 100000,
        "crore": 10000000,
        "crores": 10000000
    }

    amounts = []

    for pattern in patterns:

        for match in re.finditer(pattern, text):

            number = float(
                match.group(1).replace(",", "")
            )

            unit = match.group(2)

            multiplier = multipliers.get(
                unit, 1
            )

            amount = number * multiplier

            if amount not in amounts:

                amounts.append(amount)

    return amounts


def matches_any(text, patterns):

    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def assess_query_risk(query, intent=None):

    text = normalize_risk_query(query)

    amounts = extract_transaction_amounts(text)

    maximum_amount = (
        max(amounts) if amounts else None
    )

    suspected_fraud = matches_any(
        text, fraud_patterns
    )

    # General educational questions are not
    # automatically treated as active incidents.

    educational_query = bool(
        re.match(
            r"^(?:what is|what are|define|explain|"
            r"how does|how can i prevent)\b",
            text
        )
    )

    candidates = []

    def add_risk(level, reason, source):

        candidates.append({
            "risk_level": level,
            "reason": reason,
            "source": source
        })

    # --------------------------------------------------------
    # HIGH-RISK SECURITY INDICATORS
    # --------------------------------------------------------

    for reason, patterns in high_risk_patterns.items():

        if not matches_any(text, patterns):

            continue

        if reason in [
            "Multiple suspected fraudulent transactions",
            "Cross-border suspected fraud"
        ]:

            if not suspected_fraud:

                continue

        elif educational_query and not suspected_fraud:

            continue

        suspected_fraud = True

        add_risk(
            "High",
            reason,
            "Fraud Handling Policy §5"
        )

    # --------------------------------------------------------
    # FRAUD-RELATED AMOUNT RULES
    # --------------------------------------------------------

    if suspected_fraud and maximum_amount is not None:

        if maximum_amount > thresholds[
            "high_lower_exclusive"
        ]:

            amount_risk = "High"

        elif maximum_amount >= thresholds[
            "medium_lower_inclusive"
        ]:

            amount_risk = "Medium"

        else:

            amount_risk = "Low"

        add_risk(
            amount_risk,
            f"Reported amount: INR {maximum_amount:,.2f}",
            "Fraud Handling Policy §5"
        )

    # --------------------------------------------------------
    # MEDIUM-RISK INDICATORS
    # --------------------------------------------------------

    for reason, patterns in medium_risk_patterns.items():

        if not matches_any(text, patterns):

            continue

        if reason == "Unauthorized recurring charge":

            if not suspected_fraud:

                continue

        source = (
            "Fraud Handling Policy §5"
            if reason in [
                "Unauthorized recurring charge",
                "Merchant dispute"
            ]
            else "Prototype operational rule"
        )

        add_risk(
            "Medium",
            reason,
            source
        )

    # --------------------------------------------------------
    # LOW-RISK INDICATORS
    # --------------------------------------------------------

    for reason, patterns in low_risk_patterns.items():

        if matches_any(text, patterns):

            add_risk(
                "Low",
                reason,
                "Fraud Handling Policy §5"
            )

    # --------------------------------------------------------
    # MISSING FRAUD INFORMATION
    # --------------------------------------------------------

    if suspected_fraud and not candidates:

        add_risk(
            "Medium",
            "Suspected fraud with insufficient details",
            "Prototype precautionary rule"
        )

    # --------------------------------------------------------
    # ROUTINE AND UNKNOWN QUERIES
    # --------------------------------------------------------

    if not candidates:

        if educational_query or matches_any(
            text, routine_query_patterns
        ):

            add_risk(
                "Low",
                "Routine banking information request",
                "Prototype operational rule"
            )

        else:

            add_risk(
                "Medium",
                "Insufficient information; review required",
                "Prototype precautionary rule"
            )

    # --------------------------------------------------------
    # SELECT HIGHEST APPLICABLE RISK
    # --------------------------------------------------------

    priorities = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    highest_risk = max(
        candidates,
        key=lambda item: priorities[
            item["risk_level"]
        ]
    )

    risk_level = highest_risk["risk_level"]

    # --------------------------------------------------------
    # URGENCY AND ESCALATION
    # --------------------------------------------------------

    if risk_level == "High":

        urgency = "Immediate"

        escalation = "Immediate escalation"

    elif suspected_fraud:

        urgency = "Immediate"

        escalation = (
            "Senior agent review"
            if risk_level == "Medium"
            else "Standard agent handling"
        )

    elif risk_level == "Medium":

        urgency = "Priority"

        escalation = "Senior agent review"

    else:

        urgency = "Routine"

        escalation = "Standard agent handling"

    return {
        "query": query,
        "intent": intent,
        "risk_level": risk_level,
        "urgency": urgency,
        "suspected_fraud": suspected_fraud,
        "extracted_amounts": amounts,
        "maximum_amount": maximum_amount,
        "risk_reason": highest_risk["reason"],
        "matched_rules": candidates,
        "policy_references": sorted({
            item["source"]
            for item in candidates
        }),
        "escalation": escalation,
        "automatic_action": False
    }


def select_action_categories(query, risk_result, intent=None):

    text = normalize_risk_query(query)

    normalized_intent = str(
        intent or ""
    ).strip().lower()

    categories = []

    # --------------------------------------------------------
    # SECURITY AND FRAUD TAKE PRIORITY
    # --------------------------------------------------------

    if risk_result["suspected_fraud"]:

        security_indicators = [

            r"\bphishing\b",

            r"\bvishing\b",

            r"\bsim swap\b",

            r"\baccount takeover\b",

            r"\bhacked\b",

            r"\b(?:otp|cvv|pin|password)\b"
        ]

        if matches_any(text, security_indicators):

            categories.append("credential_security")

        categories.append("fraud_reporting")

        return categories

    # --------------------------------------------------------
    # LOAN REPAYMENT DIFFICULTY
    # --------------------------------------------------------

    repayment_patterns = medium_risk_patterns[
        "Loan repayment difficulty"
    ]

    if matches_any(text, repayment_patterns):

        return ["loan_repayment_support"]

    # --------------------------------------------------------
    # REFUND AND PAYMENT DISPUTES
    # --------------------------------------------------------

    refund_patterns = [

        r"\brefund\b",

        r"\breversal\b",

        r"\bmerchant dispute\b",

        r"\bduplicate (?:charge|debit|payment)\b",

        r"\b(?:charged|debited) twice\b",

        r"\bsubscription dispute\b",

        r"\bcash not dispensed\b",

        r"\b(?:atm|upi|imps|neft)"
        r".{0,50}(?:failed|debited|pending)\b",

        r"\b(?:transaction|payment)"
        r".{0,20}failed\b"
    ]

    if matches_any(text, refund_patterns):

        return ["payment_refund_support"]

    # --------------------------------------------------------
    # KYC SUPPORT
    # --------------------------------------------------------

    if (
        normalized_intent == "kyc"
        or re.search(r"\bkyc\b", text)
    ):

        return ["kyc_support"]

    # --------------------------------------------------------
    # LOAN SUPPORT
    # --------------------------------------------------------

    loan_patterns = [

        r"\bloan\b",

        r"\bcibil\b",

        r"\bemi\b",

        r"\bforeclosure\b"
    ]

    if (
        normalized_intent == "loan"
        or matches_any(text, loan_patterns)
    ):

        return ["loan_support"]

    # --------------------------------------------------------
    # ACCOUNT ACCESS SUPPORT
    # --------------------------------------------------------

    account_patterns = [

        r"\baccount balance\b",

        r"\baccount access\b",

        r"\blogin\b",

        r"\blog in\b",

        r"\bpassword\b",

        r"\blocked out\b",

        r"\baccount.{0,25}"
        r"(?:frozen|restricted|blocked)\b"
    ]

    if (
        normalized_intent == "account access"
        or matches_any(text, account_patterns)
    ):

        return ["account_access_support"]

    return ["general_support"]


def unique_actions(items):

    return list(dict.fromkeys(items))


def recommend_banking_actions(
    query,
    intent=None,
    risk_result=None
):

    if risk_result is None:

        risk_result = assess_query_risk(
            query,
            intent=intent
        )

    categories = select_action_categories(
        query,
        risk_result,
        intent=intent
    )

    customer_actions = []

    staff_actions = []

    policy_references = []

    for category in categories:

        rule = action_rules[category]

        customer_actions.extend(
            rule["customer_actions"]
        )

        staff_actions.extend(
            rule["staff_actions"]
        )

        policy_references.extend(
            rule["policy_references"]
        )

    # --------------------------------------------------------
    # RISK-BASED STAFF ESCALATION
    # --------------------------------------------------------

    if risk_result["risk_level"] == "High":

        staff_actions.insert(
            0,
            "Immediately escalate the case to an "
            "authorized specialist."
        )

    elif risk_result["risk_level"] == "Medium":

        staff_actions.insert(
            0,
            "Route the case for senior agent review."
        )

    # --------------------------------------------------------
    # KNOWLEDGE LIMITATION HANDLING
    # --------------------------------------------------------

    knowledge_limitation = None

    if "account_access_support" in categories:

        knowledge_limitation = (
            "No dedicated account access policy is available. "
            "Recommendations are general operational guidance."
        )

    elif "loan_repayment_support" in categories:

        knowledge_limitation = (
            "The available loan policy does not establish "
            "specific repayment restructuring eligibility."
        )

    elif "general_support" in categories:

        knowledge_limitation = (
            "Additional information is required to identify "
            "the applicable policy."
        )

    # --------------------------------------------------------
    # FINAL STRUCTURED OUTPUT
    # --------------------------------------------------------

    return {

        "query": query,

        "intent": intent,

        "risk_level": risk_result["risk_level"],

        "urgency": risk_result["urgency"],

        "escalation": risk_result["escalation"],

        "action_categories": categories,

        "customer_actions": unique_actions(
            customer_actions
        ),

        "staff_actions": unique_actions(
            staff_actions
        ),

        "policy_references": unique_actions(
            policy_references
        ),

        "knowledge_limitation": knowledge_limitation,

        "automatic_action": False,

        "action_status": "Recommendation only"
    }


def validate_transaction_features(transaction):

    if not isinstance(transaction, dict):

        raise TypeError(
            "Transaction must be provided as a dictionary."
        )

    missing_features = [

        feature
        for feature in fraud_features
        if feature not in transaction
    ]

    if missing_features:

        raise ValueError(
            "Missing transaction features: "
            + ", ".join(missing_features)
        )

    validated = {}

    # --------------------------------------------------------
    # VALIDATE NUMERICAL FEATURES
    # --------------------------------------------------------

    numeric_features = [
        "amount_inr",
        "hour_of_day"
    ]

    for feature in numeric_features:

        value = transaction[feature]

        if isinstance(value, (bool, np.bool_)):

            raise ValueError(
                f"Invalid Boolean value for {feature}."
            )

        try:

            value = float(value)

        except (TypeError, ValueError):

            raise ValueError(
                f"Invalid numeric value for {feature}."
            )

        if not math.isfinite(value):

            raise ValueError(
                f"{feature} must be finite."
            )

        validated[feature] = value

    # --------------------------------------------------------
    # VALIDATE TRANSACTION AMOUNT
    # --------------------------------------------------------

    if validated["amount_inr"] <= 0:

        raise ValueError(
            "Transaction amount must be greater than zero."
        )

    # --------------------------------------------------------
    # VALIDATE HOUR OF DAY
    # --------------------------------------------------------

    hour = validated["hour_of_day"]

    if not hour.is_integer() or not 0 <= hour <= 23:

        raise ValueError(
            "Hour of day must be an integer from 0 to 23."
        )

    validated["hour_of_day"] = int(hour)

    # --------------------------------------------------------
    # VALIDATE CATEGORICAL DAY OF WEEK
    # --------------------------------------------------------

    day = transaction["day_of_week"]

    if not isinstance(day, str):

        raise ValueError(
            "Day of week must be a valid day name."
        )

    normalized_day = day.strip().lower()

    if normalized_day not in valid_days:

        raise ValueError(
            "Invalid day of week. Expected one of: "
            + ", ".join(sorted(valid_days.values()))
        )

    # Preserve original categorical encoding

    validated["day_of_week"] = valid_days[
        normalized_day
    ]

    return validated


def predict_transaction_fraud(transaction):

    validated = validate_transaction_features(
        transaction
    )

    input_df = pd.DataFrame(
        [validated],
        columns=fraud_features
    )

    start_time = time.perf_counter()

    model_score = float(

        fraud_model.predict_proba(input_df)[
            0, fraud_class_index
        ]
    )

    prediction = int(
        model_score >= fraud_threshold
    )

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Independent amount-based benchmark

    amount_rule_prediction = int(

        validated["amount_inr"]
        >= amount_rule_threshold
    )

    return {

        "transaction_features": validated,

        "fraud_score": round(model_score, 6),

        "classification_threshold": fraud_threshold,

        "fraud_prediction": prediction,

        "prediction_label": (
            "Suspected Fraud"
            if prediction == 1
            else "Not Flagged"
        ),

        "amount_rule_prediction": (
            amount_rule_prediction
        ),

        "model_rule_agreement": (
            prediction == amount_rule_prediction
        ),

        "inference_time_ms": round(
            inference_time, 4
        ),

        "model_name": fraud_metadata["model_name"],

        "score_calibrated": False,

        "automatic_action": False
    }


def assess_banking_case(
    query,
    intent=None,
    transaction=None
):

    query_risk = assess_query_risk(
        query,
        intent=intent
    )

    recommendations = recommend_banking_actions(
        query=query,
        intent=intent,
        risk_result=query_risk
    )

    transaction_result = None

    combined_risk = query_risk["risk_level"]

    combined_urgency = query_risk["urgency"]

    combined_escalation = query_risk["escalation"]

    review_reasons = []

    # --------------------------------------------------------
    # OPTIONAL TRANSACTION ANALYSIS
    # --------------------------------------------------------

    if transaction is not None:

        transaction_result = (
            predict_transaction_fraud(transaction)
        )

        # Positive fraud prediction increases
        # operational review priority.

        if transaction_result["fraud_prediction"] == 1:

            combined_risk = "High"

            combined_urgency = "Immediate"

            combined_escalation = "Immediate escalation"

            review_reasons.append(
                "Transaction fraud model flagged "
                "the supplied transaction."
            )

            recommendations["staff_actions"].insert(
                0,
                "Immediately refer the flagged transaction "
                "for authorized fraud investigation."
            )

            recommendations["customer_actions"].append(
                "Verify the transaction through official "
                "banking channels. Report it immediately "
                "if you do not recognize it."
            )

        # A negative prediction must never reduce
        # an existing customer query risk level.

        if not transaction_result["model_rule_agreement"]:

            review_reasons.append(
                "ML prediction and amount benchmark "
                "disagree; manual review recommended."
            )

    # --------------------------------------------------------
    # UPDATE COMBINED RECOMMENDATIONS
    # --------------------------------------------------------

    recommendations["risk_level"] = combined_risk

    recommendations["urgency"] = combined_urgency

    recommendations["escalation"] = combined_escalation

    recommendations["staff_actions"] = unique_actions(
        recommendations["staff_actions"]
    )

    recommendations["customer_actions"] = unique_actions(
        recommendations["customer_actions"]
    )

    return {

        "query": query,

        "intent": intent,

        "query_risk": query_risk,

        "transaction_analysis": transaction_result,

        "transaction_analysis_status": (
            "Completed"
            if transaction is not None
            else "Not requested"
        ),

        "combined_risk": combined_risk,

        "combined_urgency": combined_urgency,

        "combined_escalation": combined_escalation,

        "review_reasons": review_reasons,

        "recommendations": recommendations,

        "automatic_action": False
    }

# ============================================================
# REUSABLE BANKING RISK ASSESSOR
# ============================================================

class BankingRiskAssessor:
    """Provide unified banking risk and action assessment."""

    def assess_query(self, query, intent=None):
        """Assess customer query risk and urgency."""

        return assess_query_risk(
            query=query,
            intent=intent
        )

    def recommend_actions(
        self,
        query,
        intent=None,
        risk_result=None
    ):
        """Generate customer and staff recommendations."""

        return recommend_banking_actions(
            query=query,
            intent=intent,
            risk_result=risk_result
        )

    def predict_transaction(self, transaction):
        """Predict fraud using structured transaction data."""

        return predict_transaction_fraud(
            transaction
        )

    def assess(
        self,
        query,
        intent=None,
        transaction=None
    ):
        """Perform combined banking case assessment."""

        return assess_banking_case(
            query=query,
            intent=intent,
            transaction=transaction
        )
