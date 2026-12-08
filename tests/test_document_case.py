"""Toy-only document-case tests; never open authentic source, questions or results."""

import itertools
import json

import numpy as np
import pytest
from pydantic import ValidationError

from sanad.evaluation import document_case as dc
from sanad.public import PublicBundle
from sanad.retrieval import METHODS, TOKEN, RankedPassage, Ranking, Run, rank_bundle


def pid(i):
    return "p_" + f"{i:020x}"


def qid(i):
    return "q_" + f"{i:020x}"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def toy_inputs(tmp_path):
    paragraphs = {
        "source_sha256": "a" * 64,
        "private_source_note": "This is never public.",
        "paragraphs": [
            {
                "paragraph_id": pid(i),
                "text": text,
                "pdf_pages": [i + 5],
                "printed_pages": [i + 1],
                "source_spans": [{"page": i + 5, "block": 0}],
                "word_count": len(text.split()),
                "retrieval_token_count": len(TOKEN.findall(text)),
                "private_extraction_note": "Never rank this.",
            }
            for i, text in enumerate(
                [
                    "The outlet was shut because its lining failed.",
                    "Inspections stopped due to unsafe access.",
                    "A short note.",
                    "A longer background note about rainfall and levels.",
                    "A longer background note about rainfall and levels.",
                    "Therefore the owner commissioned a survey before reopening.",
                    "Routine weekly weather records continued throughout this period.",
                ]
            )
        ],
    }
    questions = {
        "questions": [
            {
                "query_id": qid(i),
                "text": text,
                "author_support_ids": [pid(i)],
                "length_stratum": ("short", "medium", "long", "short")[i],
                "rationale": "Private author intention.",
            }
            for i, text in enumerate(
                [
                    "Why was the outlet shut?",
                    "Why did inspections stop?",
                    "Why was the missing operation delayed?",
                    "Why was the ambiguous action taken?",
                ]
            )
        ]
    }
    source_path, questions_path = tmp_path / "paragraphs.json", tmp_path / "questions.json"
    write_json(source_path, paragraphs)
    write_json(questions_path, questions)
    return source_path, questions_path, paragraphs, questions


def prepared(tmp_path):
    source, questions, _, _ = toy_inputs(tmp_path)
    dc.prepare(source, questions, tmp_path / "prepared")
    public_path = tmp_path / "prepared/public.json"
    public = PublicBundle.model_validate_json(public_path.read_bytes())
    return public_path, public


def score_inputs(tmp_path):
    public_path, public = prepared(tmp_path)
    labels = dc.Labels(
        public_sha256=dc.digest(public_path),
        queries=[
            dc.QueryLabel(
                query_id=qid(i),
                status=status,
                sufficient_ids=supports,
                reason="Toy visible records only.",
            )
            for i, status, supports in [
                (0, "answerable", [pid(0), pid(5)]),
                (1, "answerable", [pid(1)]),
                (2, "no_support", []),
                (3, "excluded", []),
            ]
        ],
    )
    rankings = Run(
        public_digest=public.digest(),
        settings=dc.fixed_settings(),
        rankings=[
            Ranking(
                query_id=q.query_id,
                method=method,
                passages=[
                    RankedPassage(passage_id=p.passage_id, score=float(10 - i))
                    for i, p in enumerate(public.cases[0].passages[:5])
                ],
            )
            for q in public.queries
            for method in METHODS
        ],
    )
    return public, labels, rankings, dc.digest(public_path)


def test_prepare_preserves_full_order_title_and_public_allowlist(tmp_path):
    source, questions, original, _ = toy_inputs(tmp_path)
    result = dc.prepare(source, questions, tmp_path / "prepared")
    public = PublicBundle.model_validate_json((tmp_path / "prepared/public.json").read_bytes())
    packet = dc.ReviewPacket.model_validate_json(
        (tmp_path / "prepared/review-packet.json").read_bytes()
    )
    assert [p.passage_id for p in public.cases[0].passages] == [pid(i) for i in range(7)]
    assert {q.case_id for q in public.queries} == {public.cases[0].case_id}
    assert [p.text for p in public.cases[0].passages] == [
        dc.DOCUMENT_PREFIX + p["text"] for p in original["paragraphs"]
    ]
    assert packet.passages == public.cases[0].passages
    assert packet.public_sha256 == dc.digest(tmp_path / "prepared/public.json")
    assert set(packet.model_dump()) == {"public_sha256", "passages", "questions"}
    assert all(set(q.model_dump()) == {"query_id", "text"} for q in packet.questions)
    assert result["passages"][0]["text"] == original["paragraphs"][0]["text"]
    assert result["public_passage_prefix"] == dc.DOCUMENT_PREFIX
    combined = public.model_dump_json() + packet.model_dump_json()
    for private in ("author_support_ids", "rationale", "length_stratum", "private_", "pdf_pages"):
        assert private not in combined
    dirty = public.model_dump()
    dirty["cases"][0]["passages"][0]["author_support_ids"] = [pid(0)]
    with pytest.raises(ValidationError, match="Extra inputs"):
        PublicBundle.model_validate(dirty)
    with pytest.raises(ValueError, match="existing output"):
        dc.prepare(source, questions, tmp_path / "prepared")


def test_author_targets_cannot_change_public_or_packet(tmp_path):
    source, questions_path, _, questions = toy_inputs(tmp_path)
    dc.prepare(source, questions_path, tmp_path / "first")
    for q in questions["questions"]:
        q.update(
            author_support_ids=[pid(6)], length_stratum="long", rationale="Changed private key"
        )
    write_json(questions_path, questions)
    dc.prepare(source, questions_path, tmp_path / "second")
    for filename in ("public.json", "review-packet.json"):
        assert (tmp_path / "first" / filename).read_bytes() == (
            tmp_path / "second" / filename
        ).read_bytes()


@pytest.mark.parametrize("corruption", ["passage_duplicate", "query_duplicate", "bad_author_id"])
def test_prepare_rejects_duplicate_or_unknown_identities(tmp_path, corruption):
    source_path, questions_path, source, questions = toy_inputs(tmp_path)
    if corruption == "passage_duplicate":
        source["paragraphs"][1]["paragraph_id"] = pid(0)
    elif corruption == "query_duplicate":
        questions["questions"][1]["query_id"] = qid(0)
    else:
        questions["questions"][0]["author_support_ids"] = [pid(99)]
    write_json(source_path, source)
    write_json(questions_path, questions)
    with pytest.raises(ValueError, match="Duplicate|outside"):
        dc.prepare(source_path, questions_path, tmp_path / "out")


def test_score_multiple_supports_status_counts_and_denominator(tmp_path):
    inputs = score_inputs(tmp_path)
    result = dc.score(*inputs)
    assert result["counts"]["queries"] == 4
    assert result["counts"]["answerable"] == 2
    assert result["counts"]["no_support"] == 1
    assert result["counts"]["excluded"] == 1
    assert result["counts"]["sufficient_query_passage_pairs"] == 3
    assert len(result["exclusions"]) == 2
    assert all(row["n"] == 2 for row in result["summary"])
    assert all(row["n"] == 2 for row in result["paired_contrasts"])
    bm25 = next(row for row in result["summary"] if row["method"] == "bm25")
    assert bm25["mrr_at_5"] == 0.75
    assert bm25["hit_at_5"] == 1
    rows = [r for r in result["queries"] if r["method"] == "bm25"]
    assert [r["first_sufficient_rank"] for r in rows] == [1, 2]
    assert {row["method"] for row in result["summary"]} == {*METHODS, *dc.CONTROLS}
    assert all(row["query_id"] == qid(1) for row in result["examples"])
    assert "bootstrap_95_percentile_interval" not in json.dumps(result)
    assert result["query_blind_upper_bound"]["applicable"] is True
    assert result["query_blind_upper_bound"]["n_queries"] == 2
    assert result["query_blind_upper_bound"]["mrr_at_5"] == 0.75
    assert result["query_blind_upper_bound"]["hit_at_5"] == 1


def test_no_answerable_queries_has_no_metric_denominator(tmp_path):
    inputs = score_inputs(tmp_path)
    for label in inputs[1].queries:
        label.status, label.sufficient_ids = "excluded", []
    result = dc.score(*inputs)
    assert all(row["n"] == 0 and row["mrr_at_5"] is None for row in result["summary"])
    assert result["queries"] == []
    assert result["query_blind_upper_bound"]["applicable"] is False
    assert result["query_blind_upper_bound"]["mrr_at_5"] is None


def test_query_blind_bound_with_disjoint_multiple_supports_and_budget_cutoff():
    labels = [
        dc.QueryLabel(
            query_id=qid(i),
            status="answerable",
            sufficient_ids=[pid(2 * i), pid(2 * i + 1)],
            reason="Two independently sufficient toy passages.",
        )
        for i in range(6)
    ]
    bound = dc.query_blind_upper_bound(labels)
    assert bound["applicable"] is True
    assert bound["n_queries"] == 6
    assert bound["mrr_at_5"] == pytest.approx(sum(1 / i for i in range(1, 6)) / 6)
    assert bound["hit_at_5"] == pytest.approx(5 / 6)
    # A single support from each query placed consecutively attains the ceiling.
    order = [pid(2 * i) for i in range(6)] + [pid(2 * i + 1) for i in range(6)]
    metrics = [dc._metrics(order, set(label.sufficient_ids)) for label in labels]
    assert sum(row["mrr_at_5"] for row in metrics) / 6 == bound["mrr_at_5"]
    assert sum(row["hit_at_5"] for row in metrics) / 6 == bound["hit_at_5"]


def test_query_blind_bound_rejects_cross_query_support_overlap(tmp_path):
    inputs = score_inputs(tmp_path)
    inputs[1].queries[1].sufficient_ids = [pid(0), pid(1)]
    bound = dc.score(*inputs)["query_blind_upper_bound"]
    assert bound["applicable"] is False
    assert bound["n_queries"] == 2
    assert bound["mrr_at_5"] is None
    assert bound["hit_at_5"] is None
    assert "overlap" in bound["reason"]


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("label_digest", "SHA256"),
        ("run_digest", "public_digest"),
        ("duplicate_label", "Duplicate label"),
        ("missing_label", "every public query"),
        ("unknown_label", "every public query"),
        ("bad_support", "outside public"),
        ("duplicate_ranking", "Duplicate ranking"),
        ("missing_method", "every query"),
        ("unknown_query", "unknown query"),
        ("unknown_passage", "Invalid ranked"),
        ("duplicate_passage", "five distinct"),
        ("missing_passage", "five distinct"),
        ("nonfinite_score", "nonfinite"),
    ],
)
def test_score_rejects_malformed_identities_and_rankings(tmp_path, corruption, match):
    inputs = list(score_inputs(tmp_path))
    labels, run = inputs[1], inputs[2]
    if corruption == "label_digest":
        labels.public_sha256 = "b" * 64
    elif corruption == "run_digest":
        run.public_digest = "b" * 64
    elif corruption == "duplicate_label":
        labels.queries.append(labels.queries[0])
    elif corruption == "missing_label":
        labels.queries.pop()
    elif corruption == "unknown_label":
        labels.queries[0].query_id = qid(90)
    elif corruption == "bad_support":
        labels.queries[0].sufficient_ids = [pid(90)]
    elif corruption == "duplicate_ranking":
        run.rankings.append(run.rankings[0])
    elif corruption == "missing_method":
        run.rankings.pop()
    elif corruption == "unknown_query":
        run.rankings[0].query_id = qid(90)
    elif corruption == "unknown_passage":
        run.rankings[0].passages[0].passage_id = pid(90)
    elif corruption == "duplicate_passage":
        run.rankings[0].passages[1] = run.rankings[0].passages[0]
    elif corruption == "missing_passage":
        run.rankings[0].passages.pop()
    else:
        run.rankings[0].passages[0].score = float("nan")
    with pytest.raises(ValueError, match=match):
        dc.score(*inputs)


def test_labels_require_status_consistency_and_no_private_fields():
    base = dict(query_id=qid(0), status="answerable", sufficient_ids=[pid(0)], reason="Toy")
    for changes in (
        {"sufficient_ids": []},
        {"sufficient_ids": [pid(0), pid(0)]},
        {"status": "excluded"},
        {"author_support_ids": [pid(0)]},
    ):
        with pytest.raises(ValidationError):
            dc.QueryLabel.model_validate(base | changes)


@pytest.mark.parametrize("gold", [{"a"}, {"a", "c"}])
def test_exact_tie_expectation_matches_all_permutations(gold):
    scores = {"n1": 2, "n2": 2, "n3": 2, "a": 1, "b": 1, "c": 1, "d": 1}
    rr, hit = [], []
    for perm in itertools.permutations("abcd"):
        rank = next(i for i, passage in enumerate(perm, 4) if passage in gold)
        rr.append(1 / rank if rank <= 5 else 0)
        hit.append(float(rank <= 5))
    expected = dc.expected_tied(scores, gold)
    assert expected["expected_mrr_at_5"] == pytest.approx(sum(rr) / len(rr))
    assert expected["expected_hit_at_5"] == pytest.approx(sum(hit) / len(hit))


def test_uniform_random_exact_multi_support_expectation():
    gold = {"a", "e"}
    scores = dict.fromkeys("abcdef", 0)
    rrs, hits = [], []
    for order in itertools.permutations(scores):
        rank = next(i for i, passage in enumerate(order, 1) if passage in gold)
        rrs.append(1 / rank if rank <= 5 else 0)
        hits.append(float(rank <= 5))
    actual = dc.expected_tied(scores, gold)
    assert actual["expected_mrr_at_5"] == pytest.approx(sum(rrs) / len(rrs))
    assert actual["expected_hit_at_5"] == pytest.approx(sum(hits) / len(hits))


def test_longest_last_uses_maximum_length_tier_only(tmp_path):
    _, public = prepared(tmp_path)
    scores = dc.control_scores(public.cases[0].passages)
    lengths = {p.passage_id: len(TOKEN.findall(p.text)) for p in public.cases[0].passages}
    assert scores["longest_last"] == {
        p: -1 if length == max(lengths.values()) else length for p, length in lengths.items()
    }
    assert scores["causal_cues"][pid(0)] == 1
    assert scores["causal_cues"][pid(1)] == 1
    assert scores["causal_cues"][pid(5)] == 1


class FakeBGE:
    constructed = []

    def __init__(self, model_dir):
        self.constructed.append(model_dir)

    def tokenizer(self, texts, **kwargs):
        assert kwargs == {"truncation": False, "add_special_tokens": True}
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}

    def encode(self, texts):
        matrix = np.array(
            [[len(t), sum(t.encode()) % 101, sum(t.encode()) % 31 + 1] for t in texts],
            dtype=np.float32,
        )
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def frozen_toy(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    public_path, public = prepared(root)
    monkeypatch.setattr(dc, "ROOT", root)
    monkeypatch.setattr(dc, "version", lambda name: "toy-1.0")
    monkeypatch.setattr(dc.subprocess, "check_output", lambda *a, **kw: "toy-commit\n")
    monkeypatch.setattr(dc, "BGE", FakeBGE)
    FakeBGE.constructed = []
    labels_path = root / "data/toy/labels.json"
    # Invalid JSON deliberately proves run never parses labels.
    labels_path.parent.mkdir(parents=True)
    labels_path.write_bytes(b"OPAQUE SCORING LABELS: never parse in runner")
    required = (
        "src/sanad/public.py",
        "src/sanad/retrieval.py",
        "src/sanad/evaluation/document_case.py",
        "src/sanad/evaluation/tie_audit.py",
        "uv.lock",
    )
    for path in required:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("toy frozen artifact " + path)
    model_dir = root / "toy-model"
    model_dir.mkdir()
    for name in dc.MODEL_FILES:
        (model_dir / name).write_text("toy model artifact " + name)
    model_hashes = {name: dc.digest(model_dir / name) for name in dc.MODEL_FILES}
    monkeypatch.setattr(dc, "BGE_WEIGHTS_SHA256", model_hashes["model.safetensors"])
    paths = (*required, str(public_path.relative_to(root)), str(labels_path.relative_to(root)))
    freeze = {
        "status": dc.STATUS,
        "scoring_labels": str(labels_path.relative_to(root)),
        "files": {name: dc.digest(root / name) for name in paths},
        "settings": dc.fixed_settings(),
        "model_snapshot": {"files": model_hashes},
        "dependencies": dict.fromkeys(dc.MODEL_PACKAGES, "toy-1.0"),
        "public_digest": public.digest(),
    }
    freeze_path = root / "freeze.json"
    write_json(freeze_path, freeze)
    return root, public_path, public, freeze_path, freeze, model_dir


def test_capture_and_replay_exact_vectors_without_model_or_labels(tmp_path, monkeypatch):
    root, public_path, public, freeze_path, freeze, model_dir = frozen_toy(tmp_path, monkeypatch)
    first = root / "first"
    provenance = dc.run(public_path, freeze_path, first, model_dir=model_dir)
    assert FakeBGE.constructed == [model_dir]
    assert provenance["labels_parsed_during_inference"] is False
    assert provenance["input_truncation"]["n_truncated_inputs"] == 0
    assert provenance["commit"] == "toy-commit"
    assert provenance["elapsed_seconds"] > 0
    texts = json.loads((first / "embedding-texts.json").read_bytes())
    assert texts == dc._embedding_texts(public)
    # The corpus deliberately has repeated text; only passage text is deduplicated.
    assert len(texts) == len(public.cases[0].passages) - 1 + len(public.queries)
    values = np.load(first / "embeddings.npz", allow_pickle=False)["vectors"]
    expected = rank_bundle(public, METHODS, lambda requested: values)
    saved = Run.model_validate_json((first / "rankings.json").read_bytes())
    assert saved == expected
    assert saved.settings == freeze["settings"] == dc.fixed_settings()

    def no_model(*args, **kwargs):
        raise AssertionError("Replay constructed a model")

    monkeypatch.setattr(dc, "BGE", no_model)
    monkeypatch.setattr(
        dc, "version", lambda name: "toy-1.0" if name in dc.BASE_PACKAGES else "bad"
    )
    replayed = root / "replayed"
    replay_provenance = dc.run(public_path, freeze_path, replayed, replay=first)
    assert (first / "rankings.json").read_bytes() == (replayed / "rankings.json").read_bytes()
    assert np.array_equal(
        np.load(replayed / "embeddings.npz", allow_pickle=False)["vectors"], values
    )
    assert set(replay_provenance["dependencies"]) == set(dc.BASE_PACKAGES)
    assert replay_provenance["replay_source_provenance_sha256"] == dc.digest(
        first / "run-provenance.json"
    )
    with pytest.raises(ValueError, match="existing runs"):
        dc.run(public_path, freeze_path, first, replay=replayed)


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("frozen_code", "Changed frozen"),
        ("frozen_labels", "Changed frozen"),
        ("settings", "settings differ"),
        ("public_digest", "public_digest mismatch"),
        ("model_file", "model/tokenizer file mismatch"),
        ("missing_model_hash", "six model"),
        ("runtime", "dependency differs"),
        ("missing_labels", "scoring_labels"),
        ("outside_repo", "outside repository"),
    ],
)
def test_freeze_rejection_precedes_model_construction(tmp_path, monkeypatch, corruption, match):
    root, public_path, _, freeze_path, freeze, model_dir = frozen_toy(tmp_path, monkeypatch)
    if corruption == "frozen_code":
        (root / "src/sanad/retrieval.py").write_text("Changed")
    elif corruption == "frozen_labels":
        (root / freeze["scoring_labels"]).write_text("Changed")
    elif corruption == "settings":
        freeze["settings"]["rrf_constant"] = 5
    elif corruption == "public_digest":
        freeze["public_digest"] = "b" * 64
    elif corruption == "model_file":
        (model_dir / "tokenizer.json").write_text("Changed")
    elif corruption == "missing_model_hash":
        del freeze["model_snapshot"]["files"]["vocab.txt"]
    elif corruption == "runtime":
        freeze["dependencies"]["numpy"] = "Changed"
    elif corruption == "missing_labels":
        del freeze["scoring_labels"]
    else:
        freeze["files"]["../escape"] = "b" * 64
    write_json(freeze_path, freeze)
    with pytest.raises(ValueError, match=match):
        dc.run(public_path, freeze_path, root / "out", model_dir=model_dir)
    assert FakeBGE.constructed == []
    assert not (root / "out").exists()


@pytest.mark.parametrize("filename", ["embedding-texts.json", "embeddings.npz"])
def test_replay_rejects_changed_capture_files(tmp_path, monkeypatch, filename):
    root, public_path, _, freeze_path, _, model_dir = frozen_toy(tmp_path, monkeypatch)
    dc.run(public_path, freeze_path, root / "first", model_dir=model_dir)
    (root / "first" / filename).write_bytes(b"Changed")
    with pytest.raises(ValueError, match="Changed recorded replay"):
        dc.run(public_path, freeze_path, root / "second", replay=root / "first")
    assert not (root / "second").exists()


def test_full_list_rrf_replay_uses_ranks_below_top_five(tmp_path, monkeypatch):
    root, public_path, public, freeze_path, _, model_dir = frozen_toy(tmp_path, monkeypatch)
    # Change the toy corpus to seven unique paragraphs and a lexical query absent
    # from all passages, so BM25's full order is exactly opaque-ID order.
    for i, passage in enumerate(public.cases[0].passages):
        passage.text = f"unique passage {i}"
    for query in public.queries:
        query.text = "missingqueryterm"
    public_path.write_text(public.model_dump_json())
    freeze = json.loads(freeze_path.read_bytes())
    freeze["files"][str(public_path.relative_to(root))] = dc.digest(public_path)
    freeze["public_digest"] = public.digest()
    write_json(freeze_path, freeze)

    def encode(self, texts):
        # Semantic order reverses lexical order. All seven full-list fusion scores
        # must include both ranks, including ranks six and seven.
        return np.array([[float(i), 1.0] for i in range(7)] + [[1.0, 0.0]] * 4)

    monkeypatch.setattr(FakeBGE, "encode", encode)
    dc.run(public_path, freeze_path, root / "first", model_dir=model_dir)
    saved = Run.model_validate_json((root / "first/rankings.json").read_bytes())
    hybrid = next(row for row in saved.rankings if row.method == "hybrid")
    all_scores = {pid(i): 1 / (60 + i + 1) + 1 / (60 + 7 - i) for i in range(7)}
    expected_order = sorted(all_scores, key=lambda passage: (-all_scores[passage], passage))[:5]
    assert [p.passage_id for p in hybrid.passages] == expected_order
    assert [p.score for p in hybrid.passages] == pytest.approx(
        [all_scores[passage] for passage in expected_order]
    )
    dc.run(public_path, freeze_path, root / "second", replay=root / "first")
    assert (root / "first/rankings.json").read_bytes() == (
        root / "second/rankings.json"
    ).read_bytes()
