"""Format the primary four-arm revision_live.json SQLite timing table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = [
    "flight_nli_coast",
    "flight_nli_person",
    "food_nli_cooked",
    "food_nli_plant",
    "movie_nli_children",
    "movie_nli_suspense",
    "moma_nli_early",
    "moma_nli_person",
    "moma_vector_early",
    "moma_vector_person",
]


def lines():
    data = json.loads((ROOT / "results/pilot/challenge_audit/revision_live.json").read_text(encoding="utf-8"))
    rs = []
    for tag in ORDER:
        src, m, key = tag.split("_")
        name = {"flight": "Flights", "food": "Food", "movie": "Movies", "moma": "MoMA"}[src]
        title = name + " " + ("N" if m == "nli" else "V") + ", " + key
        r = data[tag]
        seconds = [f"{r[a]['median_seconds']:.2f}" for a in ("coin", "pps", "hybrid", "carry")]
        ratios = [
            f"{r['coin']['ratios']['elapsed']:.3f}",
            f"{r['pps']['ratios']['elapsed']:.3f}",
            f"{r['hybrid']['ratios']['elapsed']:.3f}",
            f"{r['hybrid']['ratios']['padded']:.3f}",
            f"{r['hybrid']['ratios']['batches']:.3f}",
        ]
        rs.append(" & ".join([title, *seconds, *ratios]) + r"\\")
    assert len(rs) == 10
    return "\n".join(rs)


if __name__ == "__main__":
    print(lines())
