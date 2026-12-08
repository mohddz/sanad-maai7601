"""Plot saved first-support ranks; no new retrieval or label selection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text())
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42})
    names = {"bm25": "BM25", "bge": "Frozen BGE", "hybrid": "Rank fusion"}
    rows = {
        m: [r for r in data["queries"] if r["wording"] == "ordinary" and r["method"] == m]
        for m in names
    }
    colors = ["#183f69", "#4c759b", "#789ab8", "#acc2d2", "#dce5eb", "#c3c3c3"]
    fig, ax = plt.subplots(figsize=(6.3, 2.05), layout="constrained")
    left = [0, 0, 0]
    counts = {}
    for position, color in zip([1, 2, 3, 4, 5, None], colors, strict=True):
        values = [sum(r["first_sufficient_rank"] == position for r in rows[m]) for m in names]
        counts[str(position)] = values
        ax.barh(
            list(names.values()),
            values,
            left=left,
            label=str(position or "Miss"),
            color=color,
            edgecolor="white",
            linewidth=0.6,
            height=0.55,
        )
        for i, (start, width) in enumerate(zip(left, values, strict=True)):
            if width >= 3:
                ax.text(
                    start + width / 2,
                    i,
                    str(width),
                    ha="center",
                    va="center",
                    color="white" if position in (1, 2) else "black",
                )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.invert_yaxis()
    ax.set(
        xlabel="Decision questions (48 total); first sufficient rank or top-five miss", xlim=(0, 48)
    )
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncols=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    args.out.mkdir(parents=True, exist_ok=True)
    files = [args.out / f"first-support-ranks.{suffix}" for suffix in ["png", "pdf"]]
    if any(p.exists() for p in files):
        raise ValueError("Refusing to overwrite published figures")
    fig.savefig(files[0], dpi=200)
    fig.savefig(files[1], metadata={"Title": "Paired flood first-support ranks"})
    plt.close(fig)
    (args.out / "provenance.json").write_text(
        json.dumps(
            {
                "metrics_sha256": sha256(args.metrics.read_bytes()).hexdigest(),
                "matplotlib": matplotlib.__version__,
                "font": "Times New Roman 10 pt at 6.3 inches",
                "counts_by_rank": counts,
                "method_order": list(names),
                "interpretation": (
                    "Saved ordinary-language ranks; no independent human validation or time study"
                ),
                "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
