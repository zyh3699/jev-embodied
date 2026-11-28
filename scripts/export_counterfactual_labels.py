"""Export policy-relative I/B labels; never invent missing interval targets."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_jev.robotwin_counterfactual import export_labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-replicates", type=int, default=2)
    parser.add_argument("--min-effect", type=float, default=.25)
    args = parser.parse_args(argv)
    records = []
    for path in args.report:
        value = json.loads(path.read_text())
        for record in value["anchors"]:
            # Locators remain relative to their original collection/archive,
            # not to the potentially different output labels directory.
            record["input_ref"] = {**(record.get("input_ref") or {}), "source_report": str(path.resolve())}
            records.append(record)
    identities = [r["anchor_id"] for r in records]
    if len(set(identities)) != len(identities):
        parser.error("Duplicate anchors across input reports")
    if args.output.exists():
        parser.error("Never overwrite an existing label export")
    result = export_labels(records, args.min_replicates, args.min_effect)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"]))
    return result


if __name__ == "__main__":
    main()
