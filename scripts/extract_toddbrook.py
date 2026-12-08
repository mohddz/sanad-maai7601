#!/usr/bin/env python3
"""Extract a question-independent, attributable narrative corpus from Toddbrook.

Run with the separately recorded curation runtime (not the retrieval uv.lock):
  /opt/anaconda3/bin/python3 scripts/extract_toddbrook.py --pdf /path/to/report.pdf
No PDF download, model, ranking, question or relevance input is used.
"""

import argparse
import json
import platform
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import fitz

SOURCE_SHA256 = "670ffe77eddf5c6ba4198a0b92e865f93244270391faf256486c8d3b0909e594"
SOURCE_URL = (
    "https://assets.publishing.service.gov.uk/media/5e6f3f56d3bf7f2690785d52/"
    "toddbrook-reservoir-independent-review-reporta.pdf"
)
PUBLICATION_URL = (
    "https://www.gov.uk/government/publications/"
    "toddbrook-reservoir-incident-2019-independent-review"
)
LICENCE_URL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
TOKEN = re.compile(r"\w+(?:-\w+)*")
# These source-layout exceptions were fixed during source-only inspection.
MANUAL_BLOCK_EXCLUSIONS = {
    (9, 21): "panel_biography_personal_data_or_authorship_uncertain",
    **{(10, b): "panel_biography_personal_data_or_authorship_uncertain" for b in range(3, 8)},
    (26, 8): "unfinished_list_lead_in_without_colon",
    **{(8, b): "terms_of_reference_fragmented_numbered_list" for b in range(11, 16)},
    **{(9, b): "terms_of_reference_fragmented_lettered_list" for b in range(14, 19)},
    **{(47, b): "summary_question_list_not_narrative" for b in range(6, 10)},
}
RULES = [
    (
        "Read only PDF pages 5-54 (printed pages 1-50); all positions are "
        "1-based pages and 0-based PyMuPDF block/line indices."
    ),
    (
        "Use original text-dictionary order; join spans within each line "
        "without adding punctuation. Normalize Unicode whitespace only; retain "
        "source hyphens, superscript digits and wording."
    ),
    (
        "Split blocks at blank lines, standalone punctuation-only lines, and "
        "new bullet starts. Original numbered prose recommendations are "
        "retained, including repeated summary recommendations."
    ),
    (
        "Exclude margins (line top <80 or >=790), captions beginning "
        "Figure/Table, text below 11pt except inline superscripts, headings "
        "with dominant size >=13pt, and the two full table pages (PDF 20-21)."
    ),
    (
        "PDF 14 block 10 is a footnote with an anomalous 12pt span; exclude "
        "the complete footnote explicitly. Fragmented TOR lists, the summary "
        "question list, an unfinished list lead-in and panel biographies "
        "(personal data/authorship uncertainty) have fixed source-position "
        "exclusions."
    ),
    (
        "Before quotation/eligibility filtering, merge the last body unit on a "
        "page with the first on the next page when the former lacks terminal "
        "punctuation and the latter starts at y<=100. Headings, captions and "
        "list lead-ins are barriers. No same-page unrelated paragraphs are "
        "joined."
    ),
    (
        "Exclude a whole merged paragraph containing any curly or straight "
        "double quotation mark, including report-authored terminology in "
        "quotes; this intentionally over-excludes to avoid retained "
        "third-party quotation continuations."
    ),
    (
        "Exclude non-bold italic body passages unless they are numbered report "
        "recommendations; inspected italic quotations also contain double "
        "quotes. Indentation alone is not evidence of third-party authorship."
    ),
    (
        "Exclude colon-terminated list lead-ins, bullet items without terminal "
        "sentence punctuation, and paragraphs with fewer than 15 whitespace "
        "words, except complete non-bullet sentences of at least 10 words. No "
        "relevance, question or ranking information is consulted."
    ),
    (
        "Split eligible paragraphs over 240 whitespace words at sentence "
        "boundaries; if a single sentence exceeds that limit, exclude it "
        "rather than invent a boundary. Sentence-end detection protects common "
        "abbreviations and numbered recommendation prefixes."
    ),
    (
        "Each retained text must reconstruct exactly from the recorded "
        "normalized original line character spans. Opaque IDs hash source-PDF "
        "hash plus original page/block/line/character spans, never questions "
        "or labels."
    ),
]


def normalize(text):
    return " ".join(text.split())


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def unit_text(unit):
    return " ".join(line["text"] for line in unit["lines"])


def positions(unit, start=0, end=None):
    """Character spans into each whitespace-normalized original PDF line."""
    if end is None:
        end = len(unit_text(unit))
    spans = []
    offset = 0
    for line in unit["lines"]:
        length = len(line["text"])
        a, b = max(start, offset), min(end, offset + length)
        if a < b:
            spans.append(
                {
                    "pdf_page": line["page"],
                    "printed_page": line["page"] - 4,
                    "block_index": line["block"],
                    "line_index": line["line"],
                    "bbox": line["bbox"],
                    "char_start": a - offset,
                    "char_end": b - offset,
                }
            )
        offset += length + 1
    return spans


def source_span_key(spans):
    return "|".join(
        f"{s['pdf_page']}:{s['block_index']}:{s['line_index']}:{s['char_start']}:{s['char_end']}"
        for s in spans
    )


def layout_reason(unit):
    lines = unit["lines"]
    first = lines[0]
    text = unit_text(unit)
    if first["page"] in (20, 21):
        return "table_page"
    if (first["page"], first["block"]) in MANUAL_BLOCK_EXCLUSIONS:
        return MANUAL_BLOCK_EXCLUSIONS[first["page"], first["block"]]
    if (first["page"], first["block"]) == (14, 10):
        return "footnote_with_anomalous_large_span"
    if any(line["bbox"][1] < 80 or line["bbox"][1] >= 790 for line in lines):
        return "repeating_header_or_footer"
    if re.match(r"^(Figure|Table)\s+\d", text):
        return "figure_or_table_caption"
    sizes = Counter()
    for line in lines:
        for span in line["styles"]:
            sizes[round(span["size"], 2)] += span["characters"]
    dominant_size = sizes.most_common(1)[0][0]
    if dominant_size < 11:
        return "footnote_or_figure_label_small_type"
    if dominant_size >= 13:
        return "section_heading"
    return None


def read_units(doc):
    units = []
    line_lookup = {}
    punctuation_exclusions = []
    for page_i in range(4, 54):
        for block_i, block in enumerate(doc[page_i].get_text("dict")["blocks"]):
            if block["type"] != 0:
                continue
            current = []

            def flush():
                nonlocal current
                if current:
                    units.append({"lines": current})
                    current = []

            for line_i, line in enumerate(block["lines"]):
                text = normalize("".join(span["text"] for span in line["spans"]))
                if not text:
                    flush()
                    continue
                row = {
                    "page": page_i + 1,
                    "block": block_i,
                    "line": line_i,
                    "bbox": [round(v, 4) for v in line["bbox"]],
                    "text": text,
                    "styles": [
                        {"font": s["font"], "size": s["size"], "characters": len(s["text"].strip())}
                        for s in line["spans"]
                        if s["text"].strip()
                    ],
                }
                line_lookup[page_i + 1, block_i, line_i] = text
                if not re.search(r"\w", text):
                    flush()
                    punctuation_exclusions.append(({"lines": [row]}, "punctuation_only_line"))
                    continue
                if text.startswith("•"):
                    flush()
                current.append(row)
            flush()
    return units, line_lookup, punctuation_exclusions


def merge_continuations(units):
    # Remove only margins/footnotes from adjacency: headings/captions remain barriers.
    margin_reasons = {
        "repeating_header_or_footer",
        "footnote_or_figure_label_small_type",
        "footnote_with_anomalous_large_span",
    }
    content = [u for u in units if layout_reason(u) not in margin_reasons]
    merged = []
    consumed = set()
    for unit in content:
        if merged:
            prev = merged[-1]
            last_page = prev["lines"][-1]["page"]
            first_page = unit["lines"][0]["page"]
            previous_text = unit_text(prev)
            if (
                first_page == last_page + 1
                and layout_reason(prev)
                in (None, "panel_biography_personal_data_or_authorship_uncertain")
                and layout_reason(unit)
                in (None, "panel_biography_personal_data_or_authorship_uncertain")
                and unit["lines"][0]["bbox"][1] <= 100
                and not re.search(r"[.!?:;][\]\)\u201d\"']?$", previous_text)
            ):
                prev["lines"].extend(unit["lines"])
                consumed.add(id(unit))
                continue
        merged.append({"lines": list(unit["lines"])})
    return merged, [u for u in units if layout_reason(u) in margin_reasons], len(consumed)


def eligibility_reason(unit):
    reason = layout_reason(unit)
    if reason:
        return reason
    text = unit_text(unit)
    if any(c in text for c in '\u201c\u201d"'):
        return "whole_paragraph_double_quotation_conservative_rights_exclusion"
    numbered = bool(re.match(r"^\d+\.\s", text))
    if (
        any(
            "Italic" in s["font"] and "Bold" not in s["font"]
            for line in unit["lines"]
            for s in line["styles"]
        )
        and not numbered
    ):
        return "italic_body_possible_third_party_quotation"
    if text.endswith(":"):
        return "list_lead_in_not_standalone_narrative"
    if text.startswith("•") and not re.search(r"[.!?]$", text):
        return "fragmentary_bullet_item"
    count = len(text.split())
    if count < 15 and not (count >= 10 and not text.startswith("•") and re.search(r"[.!?]$", text)):
        return "short_fragment_under_15_words"
    return None


def sentence_chunks(text):
    if len(text.split()) <= 240:
        return [(0, len(text))]
    boundaries = []
    for match in re.finditer(r"[.!?](?:[)\]])?\s+(?=[A-Z])", text):
        before = text[: match.start() + 1]
        if re.search(r"(?:\bDr|\bProf|\bMr|\bMrs|\bMs|\bNo|\be\.g|\bi\.e|\bfig)\.$", before, re.I):
            continue
        if re.fullmatch(r"\d+\.", before):
            continue
        boundaries.append(match.start() + len(match.group().rstrip()))
    boundaries.append(len(text))
    sentences = []
    start = 0
    for end in boundaries:
        while start < len(text) and text[start].isspace():
            start += 1
        if end > start:
            sentences.append((start, end))
        start = end
    if any(len(text[a:b].split()) > 240 for a, b in sentences):
        return None
    chunks = []
    start = sentences[0][0]
    end = start
    for a, b in sentences:
        if len(text[start:b].split()) > 240:
            chunks.append((start, end))
            start = a
        end = b
    chunks.append((start, end))
    return chunks


def extract(pdf, output):
    pdf_hash = sha256(pdf.read_bytes()).hexdigest()
    if pdf_hash != SOURCE_SHA256:
        raise ValueError(f"Source PDF hash mismatch: {pdf_hash}")
    doc = fitz.open(pdf)
    if len(doc) != 89:
        raise ValueError("Unexpected source page count")
    units, lookup, punctuation = read_units(doc)
    merged, margin_units, merge_count = merge_continuations(units)
    exclusions = []
    paragraphs = []

    def exclude(unit, reason):
        text = unit_text(unit)
        exclusions.append(
            {
                "source_spans": positions(unit),
                "source_text_sha256": digest(text),
                "reason": reason,
                "word_count": len(text.split()),
            }
        )

    for unit, reason in punctuation:
        exclude(unit, reason)
    for unit in margin_units:
        exclude(unit, layout_reason(unit))
    eligible_before_split = 0
    split_count = 0
    for unit in merged:
        reason = eligibility_reason(unit)
        if reason:
            exclude(unit, reason)
            continue
        text = unit_text(unit)
        chunks = sentence_chunks(text)
        if chunks is None:
            exclude(unit, "single_sentence_over_240_words")
            continue
        eligible_before_split += 1
        split_count += len(chunks) - 1
        for start, end in chunks:
            piece = text[start:end]
            spans = positions(unit, start, end)
            reconstructed = " ".join(
                lookup[s["pdf_page"], s["block_index"], s["line_index"]][
                    s["char_start"] : s["char_end"]
                ]
                for s in spans
            )
            assert reconstructed == piece
            assert len(piece.split()) <= 240
            paragraph_id = "p_" + digest(SOURCE_SHA256 + "|" + source_span_key(spans))[:20]
            paragraphs.append(
                {
                    "paragraph_id": paragraph_id,
                    "text": piece,
                    "pdf_pages": sorted({s["pdf_page"] for s in spans}),
                    "printed_pages": sorted({s["printed_page"] for s in spans}),
                    "source_spans": spans,
                    "word_count": len(piece.split()),
                    "retrieval_token_count": len(TOKEN.findall(piece.casefold())),
                    "source_paragraph_sha256": digest(text),
                    "paragraph_char_start": start,
                    "paragraph_char_end": end,
                }
            )
    assert len({p["paragraph_id"] for p in paragraphs}) == len(paragraphs)
    lengths = sorted(p["retrieval_token_count"] for p in paragraphs)
    n = len(lengths)
    reason_counts = dict(sorted(Counter(x["reason"] for x in exclusions).items()))
    counts = {
        "source_text_units_before_cross_page_merge": len(units),
        "cross_page_continuations_merged": merge_count,
        "eligible_paragraphs_before_length_split": eligible_before_split,
        "additional_passages_from_length_split": split_count,
        "paragraphs": len(paragraphs),
        "excluded_units": len(exclusions),
        "exclusion_reasons": reason_counts,
        "whitespace_words": sum(p["word_count"] for p in paragraphs),
        "retrieval_tokens": sum(lengths),
        "retrieval_token_min": min(lengths),
        "retrieval_token_max": max(lengths),
        "retrieval_token_length_bins": {
            "0-49": sum(v < 50 for v in lengths),
            "50-99": sum(50 <= v < 100 for v in lengths),
            "100-149": sum(100 <= v < 150 for v in lengths),
            "150-199": sum(150 <= v < 200 for v in lengths),
            "200+": sum(v >= 200 for v in lengths),
        },
        "source_order_tie_broken_length_tertiles": [
            {
                "tertile": i + 1,
                "count": len(lengths[i * n // 3 : (i + 1) * n // 3]),
                "min_tokens": min(lengths[i * n // 3 : (i + 1) * n // 3]),
                "max_tokens": max(lengths[i * n // 3 : (i + 1) * n // 3]),
            }
            for i in range(3)
        ],
    }
    manifest = {
        "title": "Toddbrook Reservoir Independent Review Report",
        "author": "Professor David Balmforth",
        "report_date": "2020-02-10",
        "publisher": "Department for Environment, Food & Rural Affairs (Defra)",
        "publication_date": "2020-03-16",
        "source_pdf_url": SOURCE_URL,
        "official_publication_url": PUBLICATION_URL,
        "source_sha256": SOURCE_SHA256,
        "source_pdf_pages": 89,
        "extracted_pdf_pages": [5, 54],
        "extracted_printed_pages": [1, 50],
        "licence": "OGL-UK-3.0",
        "licence_url": LICENCE_URL,
        "licence_evidence": (
            "PDF page 2: © Crown copyright 2020; This information is licensed "
            "under the Open Government Licence v3.0."
        ),
        "attribution": (
            "Contains public sector information licensed under the Open Government "
            "Licence v3.0. © Crown copyright 2020. Source: Professor David "
            "Balmforth, Toddbrook Reservoir Independent Review Report, 10 February "
            "2020, published by Defra on 16 March 2020."
        ),
        "scope": (
            "One reservoir-safety review covering design, operation, inspection "
            "and maintenance; its terms exclude incident response. This is not an "
            "operational-response log corpus."
        ),
        "redistribution_scope": (
            "Only eligible report-authored narrative is redistributed. Full PDF, "
            "figures, tables, logos, footnotes and paragraphs containing "
            "double-quoted content are excluded; OGL does not grant third-party "
            "rights."
        ),
        "extraction": {
            "script": "scripts/extract_toddbrook.py",
            "rules": RULES,
            "fixed_source_position_exclusions": [
                {"pdf_page": p, "block_index": b, "reason": reason}
                for (p, b), reason in sorted(MANUAL_BLOCK_EXCLUSIONS.items())
            ],
            "whitespace_normalization": (
                "str.split joined with one ASCII space; no spelling correction, "
                "dehyphenation, paraphrase or punctuation repair"
            ),
            "retrieval_token_pattern": TOKEN.pattern,
            "token_length_note": (
                "Lexical tokenizer counts, not BGE subword counts; embedding "
                "truncation must be checked separately."
            ),
            "id_rule": (
                "p_ + sha256(source_sha256 + '|' + "
                "'|'.join(pdf_page:block_index:line_index:char_start:char_end))[:20]"
            ),
            "source_span_note": (
                "Character offsets address the normalized original line; bbox is the "
                "original complete line bounding box in PDF points. Partial sentence "
                "chunks retain exact line-character offsets."
            ),
        },
        "curation_runtime": {
            "python": platform.python_version(),
            "pymupdf": fitz.VersionBind,
            "mupdf": fitz.VersionFitz,
            "separate_from_retrieval_lock": True,
            "reference_executable": "/opt/anaconda3/bin/python3",
            "install_if_needed": f"python -m pip install PyMuPDF=={fitz.VersionBind}",
        },
        "curation_controls": {
            "questions_seen": False,
            "gold_labels_seen": False,
            "model_or_ranking_outputs_seen": False,
            "selection_basis": (
                "source layout, paragraph coherence and redistribution eligibility only"
            ),
            "source_authorship": "human-authored source; AI-assisted extraction and curation",
        },
        "manual_inspection": {
            "all_retained_narrative_passages_read": True,
            "rendered_pdf_pages_checked": [2, 27, 34, 36, 49, 50],
            "rights_policy": (
                "Conservative double-quote exclusion intentionally loses some eligible "
                "report terminology; no retained italic inspection quotation was found."
            ),
            "remaining_uncertainty": (
                "Report-level Crown/OGL notice is used for report-authored narrative. "
                "This is not a legal determination of every passage's authorship; "
                "embedded quotes and identified third-party material are "
                "conservatively removed."
            ),
        },
        "counts": counts,
    }
    output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "paragraphs.json": {"source_sha256": SOURCE_SHA256, "paragraphs": paragraphs},
        "source-manifest.json": manifest,
        "exclusions.json": {"source_sha256": SOURCE_SHA256, "exclusions": exclusions},
    }
    for name, value in outputs.items():
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/toddbrook"))
    args = parser.parse_args()
    extract(args.pdf, args.output)
