import json
from pathlib import Path
from statistics import fmean

from scripts.bench_nvfp4_serving import write_json

from .quantization import compare, violations

SCHEMA = 1


def compare_runs(ref, run, error, agreement):
    for key in ("schema", "family", "revision"):
        if ref[key] != run[key]:
            raise ValueError(f"Incompatible {key}")
    if ref["schema"] != SCHEMA or not ref["complete"] or not run["complete"]:
        raise ValueError("Incomplete or unsupported run")
    summary = compare(ref["rows"], run["rows"])
    problems = violations(summary, error, agreement)
    if ref["context"] or run["context"]:

        def reads(data):
            return [dict(r, id=f"{r['id']}/{r['trial']}") for r in data["context"]]

        long = compare(reads(ref), reads(run))
        problems.extend(violations(long, error, agreement))
        summary.update({"context-" + k: v for k, v in long.items()})
    return {"drift": summary, "problems": problems}


def load(path):
    return json.loads(Path(path).read_text())


def save(folder, result):
    write_json(folder / "results.json", result)
    lines = [
        f"# {result['family']} on {result['hardware']['backend']}",
        "",
        f"Checkpoint revision `{result['revision']}`, dtype `{result['dtype']}`, requested ISQ `{result['isq']}`",
        "",
        "Complete" if result["complete"] else "Incomplete",
        "",
    ]
    lines.extend(f"* {p}" for p in result["problems"])
    for layout, metrics in result.get("quality", {}).items():
        rows = [r for r in result["rows"] if str(r["set_size"]) == layout]
        lines.extend(
            [
                "",
                f"## Set size {layout}",
                "",
                f"Mean request time {fmean(r['seconds'] for r in rows):.4f} s",
                "",
            ]
        )
        lines.extend(
            f"* {key} {v['mean']:.6f} (n={v['n']})" for key, v in metrics.items()
        )
    if result["context"]:
        lines.extend(
            [
                "",
                "## Retrieval",
                "",
                "| Tokens | Position | Correct | Seconds |",
                "|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {r['tokens']} | {r['position']} | {r['correct']} | {r['seconds']:.4f} |"
            for r in result["context"]
        )
    if result["serving"]:
        lines.extend(
            [
                "",
                "## Serving",
                "",
                "| Questions | Set size | Workers | p50 s | p95 s | Decisions/s | Input tokens/s |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {r['questions']} | {r['set_size']} | {r['concurrency']} | {r['p50_s']:.4f} | {r['p95_s']:.4f} | {r['decisions_s']:.2f} | {r['tokens_s']:.2f} |"
            for r in result["serving"]
        )
    for title, key in [
        ("Sampled memory", "memory"),
        ("Reference differences", "comparison"),
        ("Hardware", "hardware"),
    ]:
        if result.get(key):
            lines.extend(
                [
                    "",
                    f"## {title}",
                    "",
                    "```json",
                    json.dumps(result[key], indent=2),
                    "```",
                ]
            )
    (folder / "report.md").write_text("\n".join(lines) + "\n")
