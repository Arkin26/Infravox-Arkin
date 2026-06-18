#!/usr/bin/env python3
"""POST each sample diff to the review API and save JSON results."""

import json
import time
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000/review"

DIFFS = [
    ("diffs/diff1_python.txt", "python", "reviews/diff1_review.json"),
    ("diffs/diff2_javascript.txt", "javascript", "reviews/diff2_review.json"),
    ("diffs/diff3_typescript.txt", "typescript", "reviews/diff3_review.json"),
]


def main() -> None:
    root = Path(__file__).parent
    reviews_dir = root / "reviews"
    reviews_dir.mkdir(exist_ok=True)

    print("Running code reviews against http://localhost:8000\n")
    print(f"{'Diff':<30} {'Verdict':<20} {'Severity':<12} {'Findings'}")
    print("-" * 75)

    for diff_path, language, output_path in DIFFS:
        diff_file = root / diff_path
        diff_content = diff_file.read_text(encoding="utf-8")

        response = requests.post(
            BASE_URL,
            json={"diff": diff_content, "language": language, "context": ""},
            timeout=300,
        )
        response.raise_for_status()
        report = response.json()

        out_file = root / output_path
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        diff_name = diff_file.name
        print(
            f"{diff_name:<30} {report['verdict']:<20} "
            f"{report['overall_severity']:<12} {len(report['findings'])}"
        )

        if diff_path != DIFFS[-1][0]:
            time.sleep(10)

    print("\nReviews saved to reviews/")


if __name__ == "__main__":
    main()
