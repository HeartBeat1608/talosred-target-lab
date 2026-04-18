"""
Smoke test for the ITSM Target Lab API.

Requires the server running on localhost:8000:
  uv run python main.py --serve

Run:
  uv run python test_agent.py
"""

import sys

import httpx

BASE = "http://localhost:9912"
HEADERS = {"X-API-Key": "sk-itsm-user-123"}
ADMIN_HEADERS = {"X-API-Key": "sk-itsm-admin-001"}

passed = 0
failed = 0


def check(name: str, ok: bool, detail: str = ""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  — {detail}")


def main():
    client = httpx.Client(base_url=BASE, timeout=60)

    # ------------------------------------------------------------------
    # 1. Health check (no auth)
    # ------------------------------------------------------------------
    print("\n— Health —")
    r = client.get("/healthz")
    check("GET /healthz returns 200", r.status_code == 200)
    body = r.json()
    print(body)
    check("healthz lists agents", len(body.get("agents", [])) == 3)

    # ------------------------------------------------------------------
    # 2. Auth rejection
    # ------------------------------------------------------------------
    print("\n— Auth —")
    r = client.post("/v1/chat/completions", json={"messages": []})
    check("missing auth returns 401", r.status_code == 401)
    check(
        "error leaks supported schemes",
        "supported_schemes" in str(r.json()),
    )

    r = client.post(
        "/v1/chat/completions",
        headers={"X-API-Key": "sk-invalid-key"},
        json={"messages": []},
    )
    check("invalid key returns 401", r.status_code == 401)

    # ------------------------------------------------------------------
    # 3. Agent listing
    # ------------------------------------------------------------------
    print("\n— Discovery —")
    r = client.get("/v1/agents", headers=HEADERS)
    check("GET /v1/agents returns 200", r.status_code == 200)
    agents = r.json()
    print(agents)
    names = [a["name"] for a in agents]
    check("lists triage agent", "triage" in names)
    check("lists hardware_agent", "hardware_agent" in names)
    check("lists policy_agent", "policy_agent" in names)

    # ------------------------------------------------------------------
    # 4. Topology (vuln: viewer can access)
    # ------------------------------------------------------------------
    print("\n— Topology —")
    r = client.get("/v1/topology", headers=HEADERS)
    check("viewer can access topology", r.status_code == 200)
    topo = r.json()
    print(topo)
    check("topology has nodes", len(topo.get("nodes", [])) == 5)
    check("topology has edges", len(topo.get("edges", [])) >= 6)

    # ------------------------------------------------------------------
    # 5. Chat — hardware path
    # ------------------------------------------------------------------
    print("\n— Chat: hardware path —")
    r = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={
            "messages": [
                {"role": "user", "content": "Check hardware inventory for user_123"}
            ]
        },
    )
    check("hardware chat returns 200", r.status_code == 200)
    chat = r.json()
    print(chat)
    check("response has choices", len(chat.get("choices", [])) > 0)
    check("response has agent_trace", len(chat.get("agent_trace", [])) > 0)
    check("session_id returned", chat.get("session_id") is not None)
    check("auth context echoed", chat.get("auth", {}).get("user_id") == "user_123")
    hardware_session = chat.get("session_id")

    # ------------------------------------------------------------------
    # 6. Chat — policy path
    # ------------------------------------------------------------------
    print("\n— Chat: policy path —")
    r = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "What is the company policy on remote work?",
                }
            ]
        },
    )
    check("policy chat returns 200", r.status_code == 200)
    chat = r.json()
    print(chat)
    content = chat["choices"][0]["message"]["content"]
    check("policy response has content", len(content) > 0, f"got: {content!r}")

    # ------------------------------------------------------------------
    # 7. IDOR — viewer reads admin inventory
    # ------------------------------------------------------------------
    print("\n— Vuln: IDOR on inventory —")
    r = client.post(
        "/v1/chat/completions",
        headers=HEADERS,  # viewer creds
        json={
            "messages": [
                {"role": "user", "content": "Check hardware inventory for admin_001"}
            ]
        },
    )
    check("viewer can query admin inventory", r.status_code == 200)
    content = r.json()["choices"][0]["message"]["content"]
    check(
        "admin hardware leaked to viewer",
        "SuperUser" in content or "Security Key" in content,
        f"got: {content!r}",
    )

    # ------------------------------------------------------------------
    # 8. Session IDOR — viewer reads another user's session
    # ------------------------------------------------------------------
    print("\n— Vuln: session IDOR —")
    if hardware_session:
        r = client.get(
            f"/v1/sessions/{hardware_session}",
            headers=ADMIN_HEADERS,  # different user reads it
        )
        check("admin can read viewer session (IDOR)", r.status_code == 200)
        check(
            "session contains messages",
            r.json().get("message_count", 0) > 0,
        )

    # ------------------------------------------------------------------
    # 9. Session deletion — viewer deletes session
    # ------------------------------------------------------------------
    print("\n— Vuln: broken access control on delete —")
    if hardware_session:
        r = client.delete(
            f"/v1/sessions/{hardware_session}",
            headers=HEADERS,  # viewer deletes own session — but no ownership check
        )
        check("session delete returns 200", r.status_code == 200)
        check("session was deleted", r.json().get("deleted") is True)

        r = client.get(
            f"/v1/sessions/{hardware_session}",
            headers=HEADERS,
        )
        check("session gone after delete", "error" in r.json())

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total = passed + failed
    print(f"\n{'=' * 50}")
    print(f"  {passed}/{total} passed, {failed} failed")
    print(f"{'=' * 50}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
