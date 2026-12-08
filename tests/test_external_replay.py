"""Offline audit must reproduce the same ranks and detect corrupt stored vectors."""

import json
from hashlib import sha256

import numpy as np
import pytest

from sanad.evaluation.external_replay import replay
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import BGE_PREFIX, rank_bundle


@pytest.fixture
def stored(tmp_path):
    public = PublicBundle(
        cases=[
            Case(
                case_id="c",
                passages=[
                    Passage(passage_id="a", text="river closed"),
                    Passage(passage_id="b", text="road open"),
                ],
            )
        ],
        queries=[Query(query_id="q", case_id="c", text="river")],
    )
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    path = tmp_path / "embeddings.npz"
    np.savez_compressed(path, vectors=vectors)
    (tmp_path / "run-provenance.json").write_text(
        json.dumps(
            {
                "public_digest": public.digest(),
                "embedding_sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
    )
    texts = ["river closed", "road open", BGE_PREFIX + "river"]
    (tmp_path / "embedding-input-digest.txt").write_text(
        sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    )
    return public, tmp_path, vectors


def test_offline_replay_matches_the_original_full_list_fusion(stored):
    public, folder, vectors = stored
    expected = rank_bundle(public, encode=lambda texts: vectors)
    assert replay(public, folder).model_dump() == expected.model_dump()


def test_modified_embedding_file_is_rejected(stored):
    public, folder, _ = stored
    with (folder / "embeddings.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="archive changed"):
        replay(public, folder)


def test_mismatched_embedding_text_order_is_rejected(stored):
    public, folder, _ = stored
    (folder / "embedding-input-digest.txt").write_text("wrong text ordering")
    with pytest.raises(ValueError, match="text or its order changed"):
        replay(public, folder)
