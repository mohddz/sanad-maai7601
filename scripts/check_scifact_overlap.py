"""Audit published benchmark overlap after scoring, never for method selection."""

import argparse
import csv
import io
import json
from hashlib import md5, sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
EXPECTED_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
CARD_URL = (
    "https://huggingface.co/BAAI/bge-small-en-v1.5/raw/"
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Refusing to overwrite an overlap audit")
    archive = urlopen(URL, timeout=60).read()
    if md5(archive).hexdigest() != EXPECTED_MD5:
        raise ValueError("Official BEIR archive checksum changed")
    card = urlopen(CARD_URL, timeout=30).read()
    with ZipFile(io.BytesIO(archive)) as files:
        corpus = [json.loads(line) for line in files.read("scifact/corpus.jsonl").splitlines()]
        queries = [json.loads(line) for line in files.read("scifact/queries.jsonl").splitlines()]
        qrels = list(
            csv.DictReader(
                io.StringIO(files.read("scifact/qrels/test.tsv").decode()), delimiter="\t"
            )
        )
    query_text = {str(row["_id"]): row["text"] for row in queries}
    test_ids = {row["query-id"] for row in qrels if int(row["score"]) > 0}
    original_claims = [
        json.loads(line) for line in (args.source / "claims_dev.jsonl").read_text().splitlines()
    ]
    original_docs = [
        json.loads(line) for line in (args.source / "corpus.jsonl").read_text().splitlines()
    ]
    original_ids = {str(row["id"]) for row in original_claims}
    beir_docs = {str(row["_id"]): row for row in corpus}
    claim_matches = sum(query_text.get(str(row["id"])) == row["claim"] for row in original_claims)
    doc_matches = sum(
        str(row["doc_id"]) in beir_docs
        and beir_docs[str(row["doc_id"])]["title"] == row["title"]
        and beir_docs[str(row["doc_id"])]["text"] == " ".join(row["abstract"])
        for row in original_docs
    )
    normalized_matches = sum(
        str(row["doc_id"]) in beir_docs
        and " ".join(
            (
                beir_docs[str(row["doc_id"])]["title"] + " " + beir_docs[str(row["doc_id"])]["text"]
            ).split()
        )
        == " ".join((row["title"] + " " + " ".join(row["abstract"])).split())
        for row in original_docs
    )
    result = {
        "status": "Post hoc provenance check; no ranking, labeling or model selection",
        "beir_archive": {"url": URL, "md5": EXPECTED_MD5, "sha256": sha256(archive).hexdigest()},
        "pinned_bge_model_card": {
            "url": CARD_URL,
            "sha256": sha256(card).hexdigest(),
            "reports_mteb_scifact_test": b"name: MTEB SciFact" in card,
        },
        "original_development_claims": len(original_claims),
        "beir_test_queries": len(test_ids),
        "same_query_id_set": original_ids == test_ids,
        "identical_claim_texts": claim_matches,
        "original_corpus_documents": len(original_docs),
        "beir_corpus_documents": len(corpus),
        "same_corpus_id_set": {str(row["doc_id"]) for row in original_docs} == set(beir_docs),
        "identical_title_and_abstract_texts": doc_matches,
        "whitespace_normalized_title_and_abstract_matches": normalized_matches,
        "beir_positive_qrels": sum(int(row["score"]) > 0 for row in qrels),
        "our_original_evidence_links": sum(len(row["evidence"]) for row in original_claims),
        "interpretation": (
            "The same public claim texts and corpus underpin the published model evaluation. "
            "Our evidence-only gold differs from official BEIR/MTEB relevance. This is not "
            "a newly unseen-to-model test; specific training exposure remains unestablished."
        ),
    }
    with args.out.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
