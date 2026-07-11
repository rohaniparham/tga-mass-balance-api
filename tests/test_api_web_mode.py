import time

from fastapi.testclient import TestClient


MINIMAL_TXT = """Sample Name: API smoke
[step]
Time\tTemperature\tHeat Flow\tWeight
min\t°C\tW/g\t%
0\t25\t0\t100
1\t75\t0\t99
2\t125\t0\t97
3\t175\t0\t94
4\t225\t0\t90
5\t275\t0\t86
6\t325\t0\t82
7\t375\t0\t80
8\t425\t0\t80
9\t475\t0\t80
10\t525\t0\t81
11\t575\t0\t83
12\t625\t0\t85
13\t675\t0\t87
14\t725\t0\t88
15\t775\t0\t88.2
16\t825\t0\t88.3
"""


def test_api_web_mode_submission_status_and_results(monkeypatch):
    monkeypatch.setenv("TGA_API_KEY", "test-secret")
    monkeypatch.setenv("TGA_WORKER_MODE", "web")
    monkeypatch.delenv("REDIS_URL", raising=False)
    from app.main import app

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/jobs", json={"txt_data": MINIMAL_TXT}).status_code == 401
    assert client.post("/jobs", headers={"Authorization": "Bearer wrong"}, json={"txt_data": MINIMAL_TXT}).status_code == 403

    response = client.post(
        "/jobs",
        headers={"Authorization": "Bearer test-secret"},
        json={
            "job_type": "dtg_source_comparison",
            "filename": "smoke.txt",
            "txt_data": MINIMAL_TXT,
            "settings": {"fit_mode": "fast", "random_seed": 1},
        },
    )
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    job_id = response.json()["job_id"]
    terminal = None
    for _ in range(200):
        status_response = client.get(f"/jobs/{job_id}", headers={"Authorization": "Bearer test-secret"})
        terminal = status_response.json()
        if terminal["status"] in {"complete", "failed"}:
            break
        time.sleep(0.05)
    assert terminal["status"] == "complete", terminal
    result = client.get(f"/jobs/{job_id}/results", headers={"Authorization": "Bearer test-secret"})
    assert result.status_code == 200
    payload = result.json()
    assert payload["job_id"] == job_id
    assert payload["sample"]["sample_name"] == "API smoke"
    assert payload["recommended_candidate_id"]
    assert {
        "sample",
        "settings_used",
        "available_signals",
        "recommended_candidate_id",
        "comparison_table",
        "candidates",
        "warnings",
    } <= payload.keys()
    assert payload["comparison_table"]
    assert payload["candidates"]
    assert {
        "model_params",
        "results_summary",
        "composition",
        "dtga_classification",
        "quality_flags",
        "plot_data",
        "warnings",
    } <= payload["candidates"][0].keys()


def test_missing_server_api_key_returns_500(monkeypatch):
    monkeypatch.delenv("TGA_API_KEY", raising=False)
    from app.main import app

    response = TestClient(app).get("/jobs/does-not-matter", headers={"Authorization": "Bearer anything"})
    assert response.status_code == 500
    assert "TGA_API_KEY" in response.json()["detail"]


def test_frozen_api_paths_and_txt_data_request_field(monkeypatch):
    monkeypatch.setenv("TGA_API_KEY", "test-secret")
    from app.main import app

    schema = app.openapi()
    assert {
        "/health",
        "/jobs",
        "/jobs/{job_id}",
        "/jobs/{job_id}/results",
        "/jobs/{job_id}/cancel",
    } <= schema["paths"].keys()
    assert "get" in schema["paths"]["/health"]
    assert "post" in schema["paths"]["/jobs"]
    assert "get" in schema["paths"]["/jobs/{job_id}"]
    assert "get" in schema["paths"]["/jobs/{job_id}/results"]
    assert "post" in schema["paths"]["/jobs/{job_id}/cancel"]
    job_create = schema["components"]["schemas"]["JobCreate"]
    assert "txt_data" in job_create["properties"]
    assert "txt_data" in job_create["required"]
    assert "text_data" not in job_create["properties"]
