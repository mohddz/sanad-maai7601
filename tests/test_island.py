from sanad.config import load_faults, load_island
from sanad.island.exercise import run_exercise


def _run(faults, seed=0):
    return run_exercise(load_island(), load_faults(), faults, seed)


def test_same_seed_same_record():
    a, b = _run([], 3), _run([], 3)
    assert [e.model_dump() for e in a.events] == [e.model_dump() for e in b.events]
    assert a.truth.outcomes == b.truth.outcomes


def test_baseline_has_calls_and_no_fault_tags():
    rec = _run([])
    assert any(e.kind == "call" for e in rec.events)
    assert rec.truth.event_faults == {}


def test_faults_tag_events_and_worsen_outcomes():
    base = _run([]).truth.outcomes
    rec = _run(["F1-inventory", "F2-approval-delay", "F3-wrong-authority"])
    tagged = {f for fs in rec.truth.event_faults.values() for f in fs}
    assert {"F2-approval-delay", "F3-wrong-authority"} <= tagged
    assert rec.truth.outcomes["hours_without_help"] >= base["hours_without_help"]


def test_public_view_hides_ground_truth():
    rec = _run(["F2-approval-delay"])
    for e in rec.public_view():
        assert "fault" not in e.model_dump_json().lower()
