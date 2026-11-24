"""`quran-rerank run` scores every config; `quran-rerank table` prints the saved results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def markdown(results: dict) -> str:
    lines = ["| config | Arabic Hit@1 | Arabic Hit@5 | English Hit@1 | English Hit@5 | ms/query (mean, p95) |",
             "|---|---|---|---|---|---|"]
    for label, row in results.items():
        lat = row.get("latency_ms")
        ms = f"{lat['mean']}, {lat['p95']}" if lat else "–"
        lines.append(f"| {label} | {row['ar']['hit@1']:.2f} | {row['ar']['hit@5']:.2f} | "
                     f"{row['en']['hit@1']:.2f} | {row['en']['hit@5']:.2f} | {ms} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="quran-rerank")
    parser.add_argument("command", choices=["run", "table"])
    parser.add_argument("--results", type=Path, default=Path("results/results.json"))
    args = parser.parse_args()
    if args.command == "run":
        from .bench import run, save

        results = run(Path("data"), Path("cache"), Path("questions.jsonl"))
        save(results, args.results)
    else:
        results = json.loads(args.results.read_text(encoding="utf-8"))
    print(markdown(results))


if __name__ == "__main__":
    main()
