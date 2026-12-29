#!/usr/bin/env python3
"""Deterministic, dependency-free analysis of the paired RAG scores.json.

Run: python3 scripts/analyze_results.py results/formal_n100_seed42/scores.json
Outputs: analysis/ alongside the input file, or specify --out DIRECTORY.

Only the Python standard library is used. No database, API, or GPU is needed.
"""

import argparse
import csv
import hashlib
import html
import json
import math
import platform
import random
import sys
from pathlib import Path

GROUPS = ("G0", "G1", "G2", "G3", "G4")
NAMES = {
    "G0": "Closed-book",
    "G1": "BM25",
    "G2": "Dense",
    "G3": "Hybrid",
    "G4": "Agentic",
}
# (field, human-readable label, unit, applicable to G0)
METRICS = (
    ("em", "Exact match", "%", True),
    ("answer_f1", "Answer F1", "%", True),
    ("doc_recall_10", "Document recall@10", "%", False),
    ("exposed_doc_recall", "Exposed document recall", "%", False),
    ("support_precision", "Supporting fact precision", "%", False),
    ("support_recall", "Supporting fact recall", "%", False),
    ("support_f1", "Supporting fact F1", "%", False),
    ("citation_validity", "Citation validity (micro)", "%", False),
    ("abstained", "Abstention rate", "%", True),
    ("latency", "Mean end-to-end latency", "s", True),
    ("tool_calls", "Mean tool calls", "calls/question", True),
)
METRIC_INFO = {key: (label, unit, closed) for key, label, unit, closed in METRICS}
# Directed, predeclared descriptive contrasts: new group minus reference group.
CONTRASTS = (("G1", "G0"), ("G2", "G1"), ("G3", "G2"), ("G4", "G3"), ("G4", "G0"))
BOOT_METHOD = "paired nonparametric question-level percentile bootstrap"
WHITE, INK, MUTED, GRID, BLUE, ORANGE = "#FFFFFF", "#152536", "#586675", "#DDE3E9", "#2865A8", "#B35B19"


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".10f") if isinstance(v, float) else v for k, v in row.items()})


def check_number(value, lower=0.0, upper=None):
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and value >= lower
        and (upper is None or value <= upper)
    )


def load_scores(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("scores.json must contain a JSON array")
    by_group = {g: {} for g in GROUPS}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Every score record must be an object")
        g, q = row.get("group"), row.get("question_id")
        if g not in by_group or not isinstance(q, str) or not q:
            raise ValueError(f"Invalid group/question_id: {g}, {q}")
        if q in by_group[g]:
            raise ValueError(f"Duplicate question/group: {q}/{g}")
        if not isinstance(row.get("reference"), str):
            raise ValueError(f"Missing reference answer: {q}/{g}")
        for key, unit, g0 in ((k, u, c) for k, _, u, c in METRICS):
            if key == "citation_validity":
                continue  # This is derived from citation counts, not stored.
            if key not in row:
                raise ValueError(f"Missing {key}: {q}/{g}")
            value = row[key]
            if not g0 and g == "G0":
                if value is not None:
                    raise ValueError(f"{key} should be N/A in G0: {q}")
                continue
            if key == "abstained":
                valid = type(value) is bool
            elif key == "em":
                valid = check_number(value, upper=1) and value in (0, 1)
            elif key == "tool_calls":
                valid = type(value) is int and value >= 0
                if g != "G4":
                    valid = valid and value == 0
            else:
                valid = check_number(value, upper=1 if unit == "%" else None)
            if not valid:
                raise ValueError(f"Invalid {key}={value!r}: {q}/{g}")
        valid, total = row.get("valid_citations"), row.get("total_citations")
        if not (type(valid) is int and type(total) is int and 0 <= valid <= total):
            raise ValueError(f"Invalid citation counts: {q}/{g}")
        by_group[g][q] = row

    qids = sorted(by_group["G0"])
    if len(qids) < 2:
        raise ValueError("At least two paired questions are required")
    for g in GROUPS:
        if set(by_group[g]) != set(qids):
            raise ValueError(f"Question set differs in {g}; cannot perform a paired analysis")
    for q in qids:
        if len({by_group[g][q]["reference"] for g in GROUPS}) != 1:
            raise ValueError(f"Reference answer differs among groups: {q}")

    return qids, {g: [by_group[g][q] for q in qids] for g in GROUPS}


def percentile(sorted_values, probability):
    """Linear interpolation at (N - 1) * p, explicitly defined."""
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * probability
    left = int(index)
    weight = index - left
    right = min(left + 1, len(sorted_values) - 1)
    return sorted_values[left] + weight * (sorted_values[right] - sorted_values[left])


def interval(values):
    retained = sorted(v for v in values if v is not None)
    return percentile(retained, 0.025), percentile(retained, 0.975), len(retained)


def analyze(qids, groups, replicates, seed):
    n = len(qids)
    # Every sample of question indices is shared by all groups and metrics.
    # G0 evidence metrics are not assigned an artificial zero.
    series = {}
    for g in GROUPS:
        rows = groups[g]
        for key, _, unit, g0 in METRICS:
            if g == "G0" and not g0:
                continue
            if key == "citation_validity":
                # Micro average: total valid citations / total emitted citations.
                series[(g, key)] = (
                    tuple(row["valid_citations"] for row in rows),
                    tuple(row["total_citations"] for row in rows),
                    100.0,
                )
            else:
                series[(g, key)] = (
                    tuple(float(row[key]) for row in rows),
                    None,
                    100.0 if unit == "%" else 1.0,
                )

    def mean_value(numerators, denominators, scale):
        denominator = sum(denominators) if denominators is not None else n
        return scale * sum(numerators) / denominator if denominator else None

    observed = {col: mean_value(*values) for col, values in series.items()}
    boot = {col: [] for col in series}
    rng = random.Random(seed)

    # Python's Random.random() is used directly rather than choice/randrange.
    # The sorted question order and exact sampling algorithm are fixed.
    columns = [
        (col, nums.__getitem__, denoms.__getitem__ if denoms is not None else None, scale)
        for col, (nums, denoms, scale) in series.items()
    ]
    for _ in range(replicates):
        draw = [int(rng.random() * n) for _ in range(n)]
        for col, num_at, denom_at, scale in columns:
            denominator = sum(map(denom_at, draw)) if denom_at is not None else n
            value = scale * sum(map(num_at, draw)) / denominator if denominator else None
            boot[col].append(value)

    summaries = []
    for g in GROUPS:
        for key, label, unit, _ in METRICS:
            col = (g, key)
            if col not in series:
                estimate, low, high, valid_reps = None, None, None, 0
                denom = None
            else:
                estimate = observed[col]
                low, high, valid_reps = interval(boot[col])
                denom = sum(series[col][1]) if key == "citation_validity" else n
            summaries.append({
                "group": g, "strategy": NAMES[g], "metric": key, "label": label,
                "n": n, "unit": unit, "estimate": estimate, "ci_low": low,
                "ci_high": high, "valid_bootstrap_replicates": valid_reps,
                "denominator": denom,
            })

    contrasts = []
    em_counts = []
    for treatment, reference in CONTRASTS:
        a, b = groups[treatment], groups[reference]
        em_counts.append({
            "group": treatment,
            "reference_group": reference,
            "both_correct": sum(x["em"] == 1 and y["em"] == 1 for x, y in zip(a, b)),
            "only_group_correct": sum(x["em"] == 1 and y["em"] == 0 for x, y in zip(a, b)),
            "only_reference_correct": sum(x["em"] == 0 and y["em"] == 1 for x, y in zip(a, b)),
            "both_incorrect": sum(x["em"] == 0 and y["em"] == 0 for x, y in zip(a, b)),
        })
        for key, label, unit, _ in METRICS:
            col_a, col_b = (treatment, key), (reference, key)
            if col_a not in observed or col_b not in observed:
                continue
            if observed[col_a] is None or observed[col_b] is None:
                continue
            delta = observed[col_a] - observed[col_b]
            paired_deltas = (
                x - y if x is not None and y is not None else None
                for x, y in zip(boot[col_a], boot[col_b])
            )
            low, high, valid_reps = interval(paired_deltas)
            contrasts.append({
                "group": treatment, "strategy": NAMES[treatment],
                "reference_group": reference, "reference_strategy": NAMES[reference],
                "metric": key, "label": label, "n": n,
                "unit": "pp" if unit == "%" else unit, "delta": delta,
                "ci_low": low, "ci_high": high, "valid_bootstrap_replicates": valid_reps,
                "interval_excludes_zero": (
                    (low > 0 or high < 0) if low is not None and high is not None else None
                ),
            })
    return summaries, contrasts, em_counts


def display(value, unit, signed=False):
    if value is None:
        return "N/A"
    precision = 1 if unit in ("%", "pp") else 3
    spec = f"{'+' if signed else ''}.{precision}f"
    return f"{value:{spec}}"


def write_tables(out, summaries, contrasts):
    index = {(r["group"], r["metric"]): r for r in summaries}
    keys = ("em", "answer_f1", "doc_recall_10", "exposed_doc_recall", "support_f1",
            "citation_validity", "abstained", "latency", "tool_calls")

    def cell(g, k):
        r = index[(g, k)]
        if r["estimate"] is None:
            return "—"
        return f'{display(r["estimate"], r["unit"])} [{display(r["ci_low"], r["unit"])}, {display(r["ci_high"], r["unit"])}]'

    lines = [
        "| Metric | Unit | " + " | ".join(NAMES[g] for g in GROUPS) + " |",
        "|---|---|" + "---:|" * len(GROUPS),
    ]
    for k in keys:
        label, unit, _ = METRIC_INFO[k]
        lines.append(f"| {label} | {unit} | " + " | ".join(cell(g, k) for g in GROUPS) + " |")
    lines.extend([
        "", "Values are point estimates [95% percentile bootstrap CI].",
        "Citation validity is a micro-average over emitted citations; it is not semantic faithfulness.",
        "A degenerate [100%, 100%] bootstrap interval reflects no observed invalid citations, not certainty about the population.",
        "Latency is the recorded end-to-end duration, including any retry overhead present in scores.json.",
    ])
    (out / "table_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "| Metric | Agentic − Hybrid | 95% CI | Unit |",
        "|---|---:|---:|---|",
    ]
    for row in contrasts:
        if (row["group"], row["reference_group"]) != ("G4", "G3"):
            continue
        unit = row["unit"]
        lines.append(f'| {row["label"]} | {display(row["delta"], unit, True)} | '
                     f'[{display(row["ci_low"], unit, True)}, {display(row["ci_high"], unit, True)}] | {unit} |')
    lines.extend([
        "", "Paired differences use the same resampled questions in both groups.",
        "Intervals are unadjusted, pointwise estimates; multiple comparisons are exploratory.",
        "These intervals quantify question-sampling variability, not repeated-run or model-version variability.",
    ])
    (out / "table_agentic_vs_hybrid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Simple, portable SVG primitives. No graphics dependencies or external fonts.
def svg_open(width, height, title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{html.escape(title)}</title>',
        f'<rect width="100%" height="100%" fill="{WHITE}"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-variant-numeric="tabular-nums">',
    ]


def text(x, y, value, size=15, color=INK, anchor="start", bold=False):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">'
            f'{html.escape(str(value))}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=None):
    style = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{style}/>')


def marker(x, y, color, diamond=False):
    if diamond:
        return (f'<path d="M{x:.2f},{y-6:.2f} L{x+6:.2f},{y:.2f} '
                f'L{x:.2f},{y+6:.2f} L{x-6:.2f},{y:.2f} Z" fill="{color}"/>')
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"/>'


def whisker(xlo, xhi, y, color):
    return [
        line(xlo, y, xhi, y, color, 2),
        line(xlo, y - 5, xlo, y + 5, color, 2),
        line(xhi, y - 5, xhi, y + 5, color, 2),
    ]


def save_svg(path, elements):
    path.write_text("\n".join(elements + ["</g>", "</svg>"]) + "\n", encoding="utf-8")


def panel_plot(path, summaries, keys, included, title, n):
    index = {(r["group"], r["metric"]): r for r in summaries}
    left, panel_width, gap, row_height = 142, 300, 23, 45
    width = left + len(keys) * panel_width + (len(keys)-1) * gap + 20
    height = 126 + len(included) * row_height + 58
    plot_top = 122
    axis_y = plot_top + (len(included)-1) * row_height + 23
    e = svg_open(width, height, title)
    e.extend([
        text(22, 32, title, 21, INK, bold=True),
        text(22, 53, f"Paired sample of {n} questions; point estimates and 95% bootstrap intervals", 13, MUTED),
    ])
    for i, g in enumerate(included):
        e.append(text(left - 13, plot_top + i * row_height + 5,
                      NAMES[g], 15, INK, "end", g == "G4"))

    for j, key in enumerate(keys):
        x0 = left + j * (panel_width + gap)
        data_w = panel_width - 63
        label, unit, _ = METRIC_INFO[key]
        panel_label = label if unit == "%" else (
            label + " (s)" if unit == "s" else label + " / question"
        )
        e.append(text(x0, 88, panel_label, 14, INK, bold=True))
        if unit == "%":
            maximum = 100.0
            ticks = [0, 25, 50, 75, 100]
        else:
            max_hi = max(index[(g, key)]["ci_high"] or 0 for g in included)
            # Round up to a simple tick grid; retain zeros.
            step = 0.25 if max_hi <= 1 else 0.5 if max_hi <= 3 else math.ceil(max_hi / 4)
            maximum = max(step * 4, math.ceil(max_hi / step) * step)
            ticks = [step * i for i in range(round(maximum / step) + 1)]
        def convert(v):
            return x0 + data_w * v / maximum
        for tick in ticks:
            x = convert(tick)
            e.append(line(x, plot_top - 17, x, axis_y, GRID))
            label_tick = f"{tick:g}%" if unit == "%" else f"{tick:g}"
            e.append(text(x, axis_y + 20, label_tick, 11, MUTED, "middle"))

        for i, g in enumerate(included):
            row = index[(g, key)]
            y = plot_top + i * row_height
            value, low, high = row["estimate"], row["ci_low"], row["ci_high"]
            if value is None:
                e.append(text(x0 + data_w / 2, y + 4, "N/A", 13, MUTED, "middle"))
                continue
            color = ORANGE if g == "G4" else BLUE
            if low is not None and high is not None:
                e.extend(whisker(convert(low), convert(high), y, color))
            e.append(marker(convert(value), y, color, g == "G4"))
            suffix = "%" if unit == "%" else ""
            e.append(text(x0 + panel_width - 2, y + 5,
                          display(value, unit) + suffix, 13, INK, "end", g == "G4"))

    e.append(text(22, height-14, "Orange diamonds identify Agentic; intervals are pointwise, not multiplicity-adjusted.", 12, MUTED))
    save_svg(path, e)


def difference_plot(path, contrasts, n):
    desired = ["em", "answer_f1", "exposed_doc_recall", "support_f1", "abstained"]
    index = {r["metric"]: r for r in contrasts
             if (r["group"], r["reference_group"]) == ("G4", "G3")}
    rows = [index[k] for k in desired]
    max_abs = max(abs(v) for r in rows for v in (r["ci_low"], r["ci_high"], r["delta"]))
    step = 5 if max_abs <= 25 else 10
    limit = max(step * 2, math.ceil(max_abs / step) * step)
    width, height, left, right = 900, 395, 229, 668
    top, rheight = 116, 44
    axis_y = top + (len(rows)-1) * rheight + 23

    def convert(v):
        return left + (v + limit) / (2 * limit) * (right - left)

    e = svg_open(width, height, "Agentic versus Hybrid: paired differences")
    e.extend([
        text(22, 32, "Agentic versus Hybrid", 22, INK, bold=True),
        text(22, 54, f"Paired differences in percentage points; {n} questions; 95% bootstrap intervals", 13, MUTED),
        text(22, 86, "Metric", 13, MUTED, bold=True),
        text(width - 22, 86, "Difference [95% CI]", 13, MUTED, "end", True),
    ])
    # Keep the grid readable even with extremely wide confidence intervals.
    for tick in range(-limit, limit + 1, step):
        if limit / step > 5 and tick % (2*step) and tick != 0:
            continue
        x = convert(tick)
        e.append(line(x, top-16, x, axis_y, MUTED if tick == 0 else GRID,
                      1.7 if tick == 0 else 1, "4 3" if tick == 0 else None))
        e.append(text(x, axis_y+21, f"{tick:+d}" if tick else "0", 11, MUTED, "middle"))

    for i, row in enumerate(rows):
        y = top + i * rheight
        e.append(text(left-14, y+5, row["label"], 14, INK, "end"))
        e.extend(whisker(convert(row["ci_low"]), convert(row["ci_high"]), y, BLUE))
        e.append(marker(convert(row["delta"]), y, BLUE))
        value = (f'{row["delta"]:+.1f} [{row["ci_low"]:+.1f}, '
                 f'{row["ci_high"]:+.1f}]')
        e.append(text(width-22, y+5, value, 14, INK, "end"))

    e.append(text(22, height-13, "Difference = Agentic − Hybrid. Lower abstention is not necessarily better unless answers are accurate.", 12, MUTED))
    save_svg(path, e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--out", type=Path, help="Default: analysis/ adjacent to scores.json")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1000:
        parser.error("--bootstrap must be at least 1000")
    path = args.scores.resolve()
    out = args.out.resolve() if args.out else path.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    qids, groups = load_scores(path)
    n = len(qids)
    print(f"Validated {n} matched questions across {len(GROUPS)} groups.", flush=True)
    print(f"Running {args.bootstrap:,} paired bootstrap replicates (seed={args.seed})...", flush=True)
    summaries, contrasts, em_counts = analyze(qids, groups, args.bootstrap, args.seed)

    write_csv(out / "group_summary.csv", summaries)
    write_csv(out / "paired_differences.csv", contrasts)
    write_csv(out / "paired_em_counts.csv", em_counts)
    write_tables(out, summaries, contrasts)

    diagnostics = {
        "n_questions": n,
        "agentic_questions_with_tools": sum(r["tool_calls"] > 0 for r in groups["G4"]),
        "agentic_total_tool_calls": sum(r["tool_calls"] for r in groups["G4"]),
        "agentic_recall_improved_vs_hybrid": sum(
            a["exposed_doc_recall"] > b["exposed_doc_recall"]
            for a, b in zip(groups["G4"], groups["G3"])
        ),
        "agentic_recall_worsened_vs_hybrid": sum(
            a["exposed_doc_recall"] < b["exposed_doc_recall"]
            for a, b in zip(groups["G4"], groups["G3"])
        ),
    }
    write_json(out / "agentic_diagnostics.json", diagnostics)
    write_json(out / "analysis_config.json", {
        "analysis_version": "1.0.0",
        "input_sha256": digest(path),
        "script_sha256": digest(Path(__file__)),
        "python_version": platform.python_version(),
        "n_questions": n, "groups": list(GROUPS), "question_ids": qids,
        "bootstrap": {
            "method": BOOT_METHOD, "replicates": args.bootstrap, "seed": args.seed,
            "confidence_level": 0.95, "quantile_interpolation": "linear at (B-1)*p",
            "sampling": "sorted question IDs; int(Random(seed).random()*n); shared draw across groups",
            "multiple_comparison_adjustment": "none; pointwise descriptive intervals",
        },
        "contrast_direction": "group minus reference_group",
        "contrasts": [list(pair) for pair in CONTRASTS],
        "citation_validity": "micro-average over emitted citations; zero denominator is N/A",
        "latency": "original end-to-end latency (retry-adjusted estimates unavailable from scores.json)",
        "limitations": [
            "Intervals reflect variability from resampling the observed questions only.",
            "Single generation per question and model condition; generation stochasticity is not separately estimated.",
            "Supporting fact match is a gold-annotation overlap metric, not an exhaustive faithfulness judgment.",
            "No multiple-comparison adjustment; contrasts are descriptive/exploratory.",
            "Degenerate citation-validity intervals arise from all observed citations being valid; they do not establish population certainty.",
        ],
    })
    panel_plot(out / "answer_performance.svg", summaries,
               ["em", "answer_f1"], GROUPS, "Answer performance by retrieval strategy", n)
    panel_plot(out / "evidence_performance.svg", summaries,
               ["doc_recall_10", "exposed_doc_recall", "support_f1"], GROUPS[1:],
               "Evidence retrieval and citation performance", n)
    panel_plot(out / "runtime_performance.svg", summaries,
               ["latency", "tool_calls", "abstained"], GROUPS,
               "Operational performance", n)
    difference_plot(out / "agentic_vs_hybrid.svg", contrasts, n)

    print("\nAgentic minus Hybrid (pointwise 95% bootstrap intervals):")
    for row in contrasts:
        if (row["group"], row["reference_group"]) == ("G4", "G3"):
            u = row["unit"]
            print(f'{row["label"]:28} {display(row["delta"], u, True):>8} '
                  f'[{display(row["ci_low"], u, True)}, {display(row["ci_high"], u, True)}] {u}')
    print(f'\nAgentic used tools on {diagnostics["agentic_questions_with_tools"]}/{n} questions '
          f'({diagnostics["agentic_total_tool_calls"]} calls).')
    print("Done:", out)


if __name__ == "__main__":
    main()
