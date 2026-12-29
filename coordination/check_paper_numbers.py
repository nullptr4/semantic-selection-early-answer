"""Check the finalized manuscript against closed local audit outputs, without executing queries."""
from math import comb, isclose
from pathlib import Path
import csv
import gzip
from hashlib import sha256
from zipfile import ZipFile
from collections import Counter
import json
import runpy
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "coordination"
BASE = ROOT / "results/pilot"
AUDIT = BASE / "challenge_audit"
S = (ROOT / "paper/measurements.tex").read_text(encoding="utf8")
MAIN = (ROOT / "paper/main.tex").read_text(encoding="utf8")
ADM = (ROOT / "paper/admission.tex").read_text(encoding="utf8")
assert __debug__


def load(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(label, expected):
    section = S.split(r"\label{tab:" + label + "}", 1)[1].split(r"\bottomrule", 1)[0]
    actual = [[part.strip() for part in line.strip().removesuffix(r"\\").split("&")]
              for line in section.split(r"\midrule", 1)[1].splitlines() if "&" in line]
    assert len(actual) == len(expected), (label, len(actual), len(expected))
    for a, b in zip(actual, expected):
        assert a == [str(x) for x in b], (label, a, b)
    print(label, len(actual), "rows verified")


def fmt(x):
    return format(x, ".3f").removeprefix("0")


def ratio(cells, arm):
    if not all(arm in c for c in cells):
        return "--"
    avg = mean(c[arm]["ratio"] for c in cells)
    return fmt(avg) + " / " + str(sum(c[arm]["misses"] for c in cells))


# Figure 1(a) exact marginal-5% vs 100% timely failure
assert isclose(comb(12, 9) / comb(15, 9), 4 / 91, abs_tol=1e-12)
assert "4.40\\%" in MAIN and r"\binom{12}{9}/\binom{15}{9}=4.40\%" in MAIN
print("fig1a exact trap verified (4/91 = 4.3956%)")

# Figure 1(b). Recompute misses directly from integer counts.
key = "nli_other_kitchen_100"
with ZipFile(BASE / "retail_replication.zip") as kit:
    expected = json.loads(kit.read("expected.json"))["outcomes"][key]
trace = gzip.decompress((BASE / "conditional" / (key + ".json.gz")).read_bytes())
assert sha256(trace).hexdigest() == expected
population = load(BASE / "retail/nli_other_kitchen.json")["positives"]
retail = json.loads(trace)
assert [r[0] for r in retail] == list(range(710000, 714096))
assert all(r[6] == (40 * r[4] < 19 * (population + r[5])) for r in retail)
served = [r for r in retail if r[1] <= 256]
assert (len(served), sum(r[6] for r in served), sum(r[6] for r in retail)) == (697, 69, 84)
assert "69/4,096" in MAIN and "69/697" in MAIN
print("fig1b retail outcomes verified (84 raw misses, 69/4096 after fallback, 69/697 served)")

# Theorem 3.3 numeric illustration (tau=.90, n=10000, B=7500)
q, a, d, gamma = 0.45, 0.405, 0.20, 9 / 11
G = a * 10000 - (a + d * q) * 7500
assert isclose(G, 337.5, abs_tol=1e-12)
assert isclose(2 * G * G / (d * d * 7500), 759.375, abs_tol=1e-12)
assert "6{,}695" in ADM and "337.5" in ADM and "2.5e^{-759.375}" in ADM
print("thm3.3 finite certificate verified (G=337.5, exp=759.375)")

# With 3m equal light keys, only the count of positive light keys matters.
# For t such keys and a positive heavy key, the integer F1 margin
# 20(140m + 9t) - 9(167m + 140m + 20t) is exactly 37m.
for m in (1, 2, 3, 10, 100):
    for t in range(3*m + 1):
        assert 20*(140*m + 9*t) - 9*(167*m + 140*m + 20*t) == 37*m
assert "140m" in ADM and "24.3m" in ADM
print("heavy-key example verified for five scales and all light-key counts")

# Table 2: tab:ratios (all 68 prior now include PPS and Hybrid)
groups = load(HERE / "closed_counts.json")
rev_replay = load(AUDIT / "revision_replay.json")["cells"]
rev_ver = load(HERE / "revision_verified.json")
prior = [rev_replay[k] for k in sorted(rev_replay)]
matched_keys = sorted(k for k, c in groups["prior"].items() if "pps" in c)
matched = [rev_replay[k] for k in matched_keys]
moma = list(groups["moma"].values())
decoder = list(groups["decoder"].values())
assert list(map(len, [prior, matched, moma, decoder])) == [68, 12, 4, 4]

cs = records(ROOT / "results/cswor_summary.csv")
assert {r["setting"] for r in cs} == set(matched_keys)
assert sum(int(r["over_d"]) for r in cs) == 277
csvalue = fmt(mean(float(r["padded_vs_d"]) for r in cs)) + " / " + str(sum(int(r["misses"]) for r in cs))
plans = {"Commit": "coin", "PPS": "pps", "Hybrid": "hybrid", "CS-WOR": "cs",
         "Plain": "plain", "Credit": "credit", "Carry": "carry"}
verify("ratios", [[title, *([ratio(g, arm) for g in (prior, matched, moma, decoder)]
                            if arm != "cs" else ["--", csvalue, "--", "--"])]
                  for title, arm in plans.items()])

# Per-seed checks for the three correction policies, including the transfer settings.
stops = Counter()
for group in ("prior", "moma", "decoder"):
    for tag, cell in groups[group].items():
        win = load(BASE / "window" / (tag + ".json"))["result"]
        assert win["base"] == cell["coin"]["padded"]
        for arm in ("plain", "credit", "carry"):
            runs = win["runs"][arm]
            assert [r["seed"] for r in runs] == list(range(134600, 134664))
            assert all(100*r["padded"] <= 105*win["base"] for r in runs)
            assert mean(r["padded"] for r in runs) == cell[arm]["padded"]
            assert sum(r["miss"] for r in runs) == cell[arm]["misses"]
        if group == "prior":
            stops.update(r["reason"] for r in win["runs"]["carry"])
assert (stops["repair"], stops["sample"], stops["shadow"]) == (4, 433, 252)
print("76 settings x 64 seeds x 3 correction policies verified", dict(stops))

# Table 3: tab:band (42 below, 21 News, 1 MovieLens, 4 above)
rows = [r for r in records(AUDIT / "service_by_setting.csv") if r["group"] == "prior"]
assert len(rows) == 68
band = [r for r in rows if r["in_band"] == "True"]
news_band = [r for r in band if r["setting"].startswith(("news_", "hold_", "third_"))]
movie_band = [r for r in band if r not in news_band]
lo = [r for r in rows if float(r["positive_fraction"]) < float(r["boundary"])]
hi = [r for r in rows if r not in lo + band]
assert list(map(len, [lo, news_band, movie_band, hi])) == [42, 21, 1, 4]

expected_band = []
for name, grp in [(r"$\theta<\gamma$", lo), ("Band, News", news_band), ("Band, Movie", movie_band), (r"$\theta>\gamma+s$", hi)]:
    prices = [fmt(mean(rev_replay[r["setting"]][arm]["padded"] / rev_replay[r["setting"]]["coin"]["padded"] for r in grp))
              for arm in ("credit", "carry", "pps", "hybrid")]
    expected_band.append([name, len(grp), *prices, sum(int(r["carry_below_floor"]) for r in grp),
                          sum(int(r["carry_miss"]) for r in grp)])
verify("band", expected_band)

# Table 4: tab:caps (pathwise 68 x 64)
caps = rev_ver["replay"]["cap"]
expected_caps = []
for title, arm in [("Carry", "carry"), ("Credit", "credit"), ("Hybrid", "hybrid"), ("PPS", "pps")]:
    c = caps[arm]
    misses = sum(rev_replay[k][arm]["misses"] for k in rev_replay)
    expected_caps.append([title, f"{c['over_commit']:,}", c["settings"], f"{c['peak']:.3f}", f"{c['over_density']:,}", misses])
verify("caps", expected_caps)

# Table 5: tab:pool (Earlier 68, Matched 12, MoMA 4, Qwen 4 vs Commit, PPS, Hybrid)
def pool(cells, ref):
    costs = [(c["carry"]["padded"], c[ref]["padded"]) for c in cells]
    return [fmt(mean(x / y for x, y in costs)), fmt(sum(x for x, y in costs) / sum(y for x, y in costs))]


verify("pool", [[name, *pool(g, "coin"), *pool(g, "pps"), *pool(g, "hybrid")]
                for name, g in (("Earlier 68", prior), ("Matched 12", matched), ("MoMA 4", moma), ("Qwen 4", decoder))])
assert sum(c["carry"]["padded"] < c["coin"]["padded"] for c in prior) == 34
assert sum(c["carry"]["padded"] < c["coin"]["padded"] for c in matched) == 3

# Table 6: tab:proxy
proxy = load(AUDIT / "proxy.json")["summary"]
proxy["M"] = load(BASE / "proxy_sensitivity/summary.json")["M"]
proxy_rows = []
for label, arm in [("Commit, proxy study seeds", "density_coin"), ("Proxy gain order with Commit", "gain_coin"),
                   ("SUPG joint selector", "supg"), ("LOTUS cascade", "lotus"),
                   ("Correct sampled keys", "lotus_repair"), ("Full-sample moments", "M")]:
    r = proxy[arm]
    proxy_rows.append([label, fmt(r["padded"]), fmt(r["price_10"]), r["misses"]])
nli = [rev_replay[k] for k in matched_keys if "_nli_" in k]
assert len(nli) == 6
for label, arm in (("Carry", "carry"), ("Hybrid", "hybrid")):
    value, misses = ratio(nli, arm).split(" / ")
    proxy_rows.append([label + ", replay seeds", value, value, misses])
verify("proxy", proxy_rows)

# Service floor & traces
stats = load(AUDIT / "service_floor.json")["groups"]["prior"]["summary"]["carry"]
assert (stats["under"], stats["under_misses"], stats["misses"], stats["any_under"]) == (551, 1, 8, 29)
assert f"{100 * stats['savings_under'] / stats['gross']:.2f}" + r"\%" in S
for name, index, values in [("moma_vector_person", 0, [134600, 3290, 3347, 8391, 0]),
                            ("decoder_food_plant", 37, [134637, 412024, 412628, 395681, 1])]:
    run = load(BASE / "window" / (name + ".json"))["result"]["runs"]["carry"][index]
    assert [run[k] for k in ("seed", "target", "negatives", "padded", "miss")] == values

# Budget grids (pre-registered 380 vs descriptive 532)
cc = rev_ver["budgets"]["client_contracts"]["all"]
rb = rev_ver["budgets"]["revision_budget"]["all"]
rb70 = rev_ver["budgets"]["revision_budget"]["70"]
assert (cc["n"], cc["served"], cc["free"], cc["saved"], cc["calls_saved"]) == (380, 370, 0, 119920, 338)
assert (rb["n"], rb["served"], rb["reasons"]["root"], rb["free"], rb["saved"], rb["calls_saved"]) == (532, 158, 247, 248, 5763632, 12185)
assert (rb70["served"], rb70["reasons"].get("root", 0), rb70["saved"], rb70["calls_saved"]) == (63, 0, 512112, 978)
for needle in ("119,920", "15,275,520", "0.79\\%", "9.99\\%", "5,763,632", "13,209,424", "43.63\\%", "68.66\\%", "12,185", "247", "248", "512,112", "17.84\\%", "56.44\\%", "54.56\\%"):
    assert needle in S, needle
print("both budget grids (380 + 532) and 70% slice verified")

# Table 7: Primary 4-arm revision_live (seeds 139000-139003, strictly separate)
assert runpy.run_path(str(HERE / "format_live.py"))["lines"]() in S
rl = rev_ver["live"]
assert isclose(rl["hybrid"]["total_seconds"], 619.1727, abs_tol=1e-3)
assert isclose(rl["pps"]["total_seconds"], 665.4553, abs_tol=1e-3)
assert isclose(rl["carry"]["total_seconds"], 761.6146, abs_tol=1e-3)
assert isclose(rl["coin"]["total_seconds"], 919.7670, abs_tol=1e-3)
assert (rl["coin"]["misses"], rl["pps"]["misses"], rl["hybrid"]["misses"], rl["carry"]["misses"]) == (1, 0, 0, 0)
assert all(rl[a]["flags"] == 40 for a in ("coin", "pps", "hybrid", "carry"))
for needle in ("619.17", "665.46", "761.61", "919.77"):
    assert needle in S, needle
print("primary 4-arm live table (160 runs, seeds 139000-139003) verified")

# Companion earlier 4-arm window_live totals (seeds 136900-136903)
trials = [r for f in (BASE / "window_live").glob("*.json") for r in load(f)["runs"]]
assert len(trials) == 160 and all(not r["miss"] and r["background"] > 5 for r in trials)
for arm in ("coin", "pps", "credit", "carry"):
    times = [r["elapsed"] for r in trials if r["mode"] == arm]
    assert len(times) == 40 and f"{sum(times):.2f}" in S
same_cc = 0
for row in records(AUDIT / "timing_by_setting.csv"):
    raw = load(BASE / "window_live" / (row["setting"] + ".json"))["runs"]
    lookup = {(r["mode"], r["seed"]): r for r in raw}
    same_cc += sum(lookup["carry", i]["padded"] == lookup["credit", i]["padded"] for i in range(136900, 136904))
assert same_cc == 38
print("companion Credit live totals (160 runs, seeds 136900-136903, 38/40 ties) verified")
