"""Render the post hoc inspection-budget curve from a saved component audit.

Requires Matplotlib (the published figure used 3.10.0) and Times New Roman.
This plotting dependency is separate from the frozen experiment environment.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.audit.read_text())
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.out_dir / f"inspection-budget.{suffix}" for suffix in ("png", "pdf")]
    provenance = args.out_dir / "plot-provenance.json"
    if any(path.exists() for path in [*paths, provenance]):
        raise ValueError("Refusing to overwrite published figure artifacts")
    fig, ax = plt.subplots(figsize=(6.3, 2.65), layout="constrained")
    style = {
        "bm25": ("BM25", "#284c7b", "o", "-"),
        "bge": ("Frozen BGE", "#a24e1b", "s", "--"),
        "hybrid": ("Rank fusion", "#216358", "^", "-."),
    }
    for method in data["methods"]:
        label, color, marker, line = style[method["method"]]
        rows = method["cumulative_hit_at_budget"]
        ax.plot(
            [row["budget"] for row in rows],
            [row["rate"] for row in rows],
            label=label,
            color=color,
            marker=marker,
            linestyle=line,
            markersize=5,
            linewidth=1.6,
        )
    ax.set(
        xlim=(0.85, 5.15), ylim=(0, 1), xlabel="Passage budget k", ylabel="Claims with evidence (%)"
    )
    ax.set_xticks(range(1, 6))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1], metadata={"Title": "Post hoc SciFact inspection-budget curve"})
    plt.close(fig)
    provenance.write_text(
        json.dumps(
            {
                "status": "Post hoc visualization of saved citations; not a reviewer-time study",
                "source_audit": str(args.audit),
                "source_sha256": sha256(args.audit.read_bytes()).hexdigest(),
                "matplotlib": matplotlib.__version__,
                "font": "Times New Roman, 10 pt at 6.3-inch figure width",
                "scored_claims": data["source"]["scored_claims"],
                "definition": (
                    "Fraction of evidence-positive claims with annotated evidence at rank <=k"
                ),
                "figures": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
