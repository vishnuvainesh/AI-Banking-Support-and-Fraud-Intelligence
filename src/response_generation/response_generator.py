"""Local LLM response generation for banking RAG."""

import json
import re
import time

from pathlib import Path

import requests


class BankingResponseGenerator:
    """Generate banking responses using a local llama.cpp server."""

    PHONE_PATTERN = re.compile(
        r"\b\d{3,4}[-\s]?[Xx*]{2,}"
        r"(?:[-\s]?[Xx*]{2,})+\b"
    )

    def __init__(
        self,
        project_dir=None,
        base_url="http://127.0.0.1:8080",
        timeout=180
    ):
        """Initialize the local response generator."""

        self.project_dir = (
            Path(project_dir)
            if project_dir is not None
            else Path(__file__).resolve().parents[2]
        )

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        config_path = (
            self.project_dir
            / "models"
            / "response_generation"
            / "prompt_config_v2.json"
        )

        if not config_path.exists():
            raise FileNotFoundError(
                f"Prompt configuration missing: {config_path}"
            )

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        self.system_prompt = self.config["system_prompt"]

        self.user_template = (
            self.config["user_prompt_template"]
        )

        self.temperature = self.config.get(
            "temperature", 0.1
        )

        self.max_tokens = self.config.get(
            "max_tokens", 350
        )

        self.context_window = self.config.get(
            "context_window", 4096
        )

        self.model_id = None

    def check_server(self):
        """Check whether the local inference server is ready."""

        try:

            response = requests.get(
                f"{self.base_url}/health",
                timeout=10
            )

            response.raise_for_status()

            return (
                response.json().get("status") == "ok"
            )

        except requests.RequestException:

            return False

    def get_model_id(self):
        """Retrieve the active local model identifier."""

        response = requests.get(
            f"{self.base_url}/v1/models",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("data", [])

        if not models:
            raise RuntimeError(
                "No local LLM is available."
            )

        self.model_id = models[0]["id"]

        return self.model_id

    def sanitize_context(self, context):
        """Remove known placeholder telephone numbers."""

        if not isinstance(context, str):
            raise TypeError(
                "Context must be a string."
            )

        return self.PHONE_PATTERN.sub(
            "verified official banking contact",
            context
        )

    def build_messages(self, query, context):
        """Construct banking-specific LLM messages."""

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string."
            )

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        context = self.sanitize_context(context)

        if not context.strip():

            context = (
                "No relevant banking knowledge is available."
            )

        return [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": self.user_template.format(
                    query=query.strip(),
                    context=context
                )
            }
        ]

    @staticmethod
    def clean_response(response):
        """Remove known unwanted response formatting."""

        response = re.sub(
            r"(?im)^\s*Dear customer,\s*",
            "",
            response
        )

        response = re.sub(
            r"(?im)^\s*Best regards,\s*"
            r"(?:\n\s*\[Your Name\])?",
            "",
            response
        )

        response = re.sub(
            r"\[Your Name\]",
            "",
            response,
            flags=re.IGNORECASE
        )

        return response.strip()

    def validate_response(
        self,
        response,
        policy_results
    ):
        """Detect selected response quality problems."""

        issues = []

        if self.PHONE_PATTERN.search(response):

            issues.append(
                "Placeholder telephone number detected."
            )

        if re.search(
            r"\[your name\]",
            response,
            flags=re.IGNORECASE
        ):

            issues.append(
                "Placeholder signature detected."
            )

        internal_terms = [
            r"\bSAR\b",
            r"suspicious activity report",
            r"FIU-IND",
            r"preserve.{0,80}7 years",
            r"notify.{0,30}fraud risk team",
            r"initiate.{0,30}chargeback"
        ]

        for pattern in internal_terms:

            if re.search(
                pattern,
                response,
                flags=re.IGNORECASE
            ):

                issues.append(
                    "Possible internal banking procedure; "
                    "manual review required."
                )

                break

        available_references = {
            item["chunk_id"]
            for item in policy_results
        }

        cited_references = set(
            re.findall(
                r"\bCHUNK_\d+\b",
                response
            )
        )

        invalid_references = (
            cited_references - available_references
        )

        if invalid_references:

            issues.append(
                "Unsupported policy references: "
                + ", ".join(sorted(invalid_references))
            )

        if available_references and not cited_references:

            issues.append(
                "No policy references cited; review required."
            )

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "cited_references": sorted(cited_references),
            "invalid_references": sorted(invalid_references)
        }

    def generate(
        self,
        query,
        context,
        policy_results=None,
        temperature=None,
        max_tokens=None
    ):
        """Generate and validate a local banking response."""

        if policy_results is None:
            policy_results = []

        messages = self.build_messages(
            query,
            context
        )

        if not self.check_server():

            raise ConnectionError(
                "Local llama.cpp server is unavailable. "
                "Start llama-server.exe before generating."
            )

        if self.model_id is None:

            self.get_model_id()

        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": (
                self.temperature
                if temperature is None
                else temperature
            ),
            "max_tokens": (
                self.max_tokens
                if max_tokens is None
                else max_tokens
            ),
            "stream": False
        }

        start_time = time.perf_counter()

        try:

            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

        except requests.RequestException as error:

            raise RuntimeError(
                f"Local LLM generation failed: {error}"
            ) from error

        elapsed_time = (
            time.perf_counter() - start_time
        )

        result = response.json()

        choice = result["choices"][0]

        raw_response = choice["message"]["content"]

        if not raw_response or not raw_response.strip():

            raise RuntimeError(
                "The local LLM returned an empty response."
            )

        generated_response = self.clean_response(
            raw_response
        )

        validation = self.validate_response(
            generated_response,
            policy_results
        )

        usage = result.get("usage", {})

        finish_reason = choice.get(
            "finish_reason", "unknown"
        )

        if finish_reason == "length":

            validation["issues"].append(
                "Response may be incomplete."
            )

            validation["passed"] = False

        return {
            "query": query,
            "raw_response": raw_response,
            "response": generated_response,
            "model": self.model_id,
            "validation": validation,
            "generation_time_seconds": round(
                elapsed_time, 4
            ),
            "prompt_tokens": usage.get(
                "prompt_tokens", 0
            ),
            "completion_tokens": usage.get(
                "completion_tokens", 0
            ),
            "total_tokens": usage.get(
                "total_tokens", 0
            ),
            "finish_reason": finish_reason,
            "requires_review": True
        }
