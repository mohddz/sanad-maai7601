"""Full-window export checks on invented source records."""

import json

import pytest

from sanad.evaluation.collection import validate_collection


def packet(folder):
    stamp = "2026-01-01T12:00:00+04:00"
    records = [
        {
            "record_id": "early",
            "source_sequence": 1,
            "timestamp": "2026-01-01T10:00:00+04:00",
            "actor": "Desk",
            "prose": "Boundary record.",
        },
        {
            "record_id": "anchor",
            "source_sequence": 2,
            "timestamp": stamp,
            "actor": "Desk",
            "prose": "Public status.",
        },
        {
            "record_id": "late",
            "source_sequence": 3,
            "timestamp": "2026-01-01T14:00:01+04:00",
            "actor": "Desk",
            "prose": "Outside.",
        },
    ]
    public = {
        "cases": [
            {
                "case_id": "c",
                "passages": [
                    {
                        "passage_id": r["record_id"],
                        "text": f"{r['timestamp']} | {r['actor']}: {r['prose']}",
                    }
                    for r in records[:2]
                ],
            }
        ],
        "queries": [{"query_id": "q", "case_id": "c", "text": "Why?"}],
    }
    source = {"incidents": [{"case_id": "c", "records": records}]}
    metadata = {
        "incidents": [
            {
                "case_id": "c",
                "anchor": {"timestamp": stamp, "record_id": "anchor"},
                "window": {
                    "start_inclusive": "2026-01-01T10:00:00+04:00",
                    "end_inclusive": "2026-01-01T14:00:00+04:00",
                    "included_record_ids": ["early", "anchor"],
                },
                "query_variants": [{"query_id": "q", "text": "Why?"}],
            }
        ]
    }
    for name, data in [
        ("public", public),
        ("source-logs", source),
        ("collection-metadata", metadata),
    ]:
        (folder / f"{name}.json").write_text(json.dumps(data))
    return public, metadata


def test_inclusive_boundaries_and_source_order(tmp_path):
    packet(tmp_path)
    result = validate_collection(tmp_path)
    assert result["public_records"] == 2
    assert result["time_excluded_records"] == 1
    assert result["all_windows_exactly_match"] is True


def test_dropping_a_window_record_cannot_pass(tmp_path):
    public, _ = packet(tmp_path)
    public["cases"][0]["passages"].pop(0)
    (tmp_path / "public.json").write_text(json.dumps(public))
    with pytest.raises(ValueError, match="exact full source window"):
        validate_collection(tmp_path)


def test_metadata_cannot_change_question_text(tmp_path):
    _, metadata = packet(tmp_path)
    metadata["incidents"][0]["query_variants"][0]["text"] = "Different?"
    (tmp_path / "collection-metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Variant query"):
        validate_collection(tmp_path)
