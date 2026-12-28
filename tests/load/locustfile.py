"""Optional Locust load-test profile for environments with `locust` installed.

Run: locust -f tests/load/locustfile.py --host=http://127.0.0.1:8000
"""
import os
import random

try:
    from locust import HttpUser, between, task
except ImportError as e:
    raise ImportError("locust is optional. Install with: pip install locust") from e

TOKEN = os.environ.get("RAG_LOAD_TOKEN", "demo-eng-token")
QUESTIONS = [
    "How long does restarting the ingress controller drain active connections?",
    "How long are audit logs retained?",
    "What rate limit does the API gateway enforce per tenant token?",
    "When do short-lived JWT access tokens expire?",
    "Which TLS version must all external endpoints require?",
]


class RagUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(10)
    def query(self):
        self.client.post(
            "/query",
            json={"question": random.choice(QUESTIONS)},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )

    @task(1)
    def health(self):
        self.client.get("/health")
