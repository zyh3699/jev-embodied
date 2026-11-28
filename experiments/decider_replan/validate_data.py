"""Read-only, standard-library validation for the historical 10k decision dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

COUNTS = {"train": 8000, "validation": 1000, "test": 1000}


def validate_dataset(root: Path, *, verify_images: bool = False,
                     expected_counts: dict[str, int] | None = None) -> dict:
    root = root.resolve(strict=True)
    expected_counts = COUNTS if expected_counts is None else expected_counts
    seen_hashes: set[str] = set()
    seen_paths: set[str] = set()
    split_groups: dict[str, dict[str, set[str]]] = {}
    counts: dict[str, int] = {}
    for split, expected in expected_counts.items():
        if split not in COUNTS:
            raise ValueError("Unknown data split")
        manifest = root / f"{split}.jsonl"
        if not manifest.resolve().is_relative_to(root):
            raise ValueError("Manifest escapes data directory")
        labels = {0: 0, 1: 0}
        groups = {"task": set(), "instruction": set(), "family": set()}
        count = 0
        with manifest.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                location = f"{split}:{line_number}"
                if not isinstance(row, dict):
                    raise ValueError(f"{location}: sample must be an object")
                label = row.get("label")
                if type(label) is not int or label not in labels:
                    raise ValueError(f"{location}: expected a hard label 0 or 1")
                weight = row.get("weight", 1)
                if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                        or not math.isfinite(weight) or weight <= 0):
                    raise ValueError(f"{location}: invalid sample weight")
                image = row.get("image", "")
                if not isinstance(image, str) or not image:
                    raise ValueError(f"{location}: missing image path")
                relative = Path(image)
                if (relative.is_absolute() or ".." in relative.parts or "\\" in image
                        or not relative.parts or relative.parts[0] != "images"):
                    raise ValueError(f"{location}: unsafe image path")
                digest = row.get("sha256", "")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"{location}: invalid SHA-256")
                if digest in seen_hashes or image in seen_paths:
                    raise ValueError(f"{location}: duplicate image path or content hash")
                seen_hashes.add(digest)
                seen_paths.add(image)
                task_id, task = row.get("task_id"), row.get("task")
                if not isinstance(task_id, str) or not task_id or not isinstance(task, str) or not task:
                    raise ValueError(f"{location}: missing task metadata")
                groups["task"].add(task_id)
                groups["instruction"].add(re.sub("[^a-z0-9]", "", task.lower()))
                groups["family"].add(re.sub(r"_ep\d+$", "", task_id))
                if verify_images:
                    path = (root / relative).resolve(strict=True)
                    if not path.is_relative_to(root) or not path.is_file():
                        raise ValueError(f"{location}: image escapes data directory")
                    checksum = hashlib.sha256()
                    with path.open("rb") as data:
                        for chunk in iter(lambda: data.read(1024 * 1024), b""):
                            checksum.update(chunk)
                    if checksum.hexdigest() != digest:
                        raise ValueError(f"{location}: image hash mismatch")
                labels[label] += 1
                count += 1
        if count != expected or labels[0] != labels[1]:
            raise ValueError(f"{split}: expected {expected} balanced examples; got {count}, {labels}")
        for previous, previous_groups in split_groups.items():
            for group_type, keys in groups.items():
                if keys & previous_groups[group_type]:
                    raise ValueError(f"{split}/{previous}: overlapping {group_type} groups")
        split_groups[split] = groups
        counts[split] = count
    return {"status": "passed", "counts": counts,
            "unique_image_hashes": len(seen_hashes),
            "image_bytes_verified": verify_images,
            "label_semantics": "weak_intervention_proxy"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--verify-images", action="store_true",
                        help="Read all image files; use task-local disk rather than OSS")
    args = parser.parse_args()
    try:
        report = validate_dataset(args.data, verify_images=args.verify_images)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"Validation failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
