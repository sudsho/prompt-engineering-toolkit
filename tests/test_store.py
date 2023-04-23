import os

from src.store import Store


def _store(tmp_path):
    return Store(db_path=str(tmp_path / "runs.db"))


def test_upsert_prompt_inserts(tmp_path):
    s = _store(tmp_path)
    p = s.upsert_prompt("classify_v1", "say {{ x }}")
    assert p.id is not None
    assert p.name == "classify_v1"


def test_upsert_prompt_updates_source(tmp_path):
    s = _store(tmp_path)
    p1 = s.upsert_prompt("classify_v1", "say {{ x }}")
    p2 = s.upsert_prompt("classify_v1", "say it: {{ x }}")
    assert p1.id == p2.id
    assert p2.source == "say it: {{ x }}"


def test_create_run_and_finish(tmp_path):
    s = _store(tmp_path)
    p = s.upsert_prompt("p", "{{ x }}")
    r = s.create_run(prompt_id=p.id, evalset="x.jsonl",
                     provider="echo", model="echo")
    assert r.status == "pending"
    s.finish_run(r.id, status="done")
    rs = s.list_runs()
    assert any(row.id == r.id and row.status == "done" for row in rs)


def test_results_round_trip(tmp_path):
    s = _store(tmp_path)
    p = s.upsert_prompt("p", "{{ x }}")
    r = s.create_run(prompt_id=p.id, evalset="x.jsonl",
                     provider="echo", model="echo")
    s.add_result(run_id=r.id, idx=0, input_json='{"x":1}',
                 output="ok", target="ok", latency_ms=10)
    s.add_result(run_id=r.id, idx=1, input_json='{"x":2}',
                 output="bad", target="ok", latency_ms=12, error=None)
    rows = s.results_for(r.id)
    assert len(rows) == 2
    by_idx = {row.idx: row for row in rows}
    assert by_idx[0].output == "ok"
    assert by_idx[1].output == "bad"


def test_update_score_persists(tmp_path):
    s = _store(tmp_path)
    p = s.upsert_prompt("p", "{{ x }}")
    r = s.create_run(prompt_id=p.id, evalset="x.jsonl",
                     provider="echo", model="echo")
    s.add_result(run_id=r.id, idx=0, input_json='{"x":1}',
                 output="ok", target="ok")
    s.update_score(r.id, 0, 1.0)
    rows = s.results_for(r.id)
    assert rows[0].score == 1.0
