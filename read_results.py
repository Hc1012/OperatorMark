"""Read saved results without importing the training or simulation code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "artifact/analysis/expected/FINAL_ANALYSIS.json"
ENDPOINTS = {
    "Aord_M3_raw320": "320 updates",
    "Aord_M3_raw1920": "1,920 updates",
    "W16_Aord_M3_raw1920": "1,920 + Jacobi16",
    "W256_Aord_M3_raw1920": "1,920 + Jacobi256",
    "A4_M3_cooled20480": "A4 derivative",
    "A5B3_M3_cooled20480": "A5B3 derivative",
}


def results(data):
    owners = data["qualification_roster"]
    print("# OperatorMark by owner\n")
    print("**Both** means a qualified removal with nonpositive passive margin. "
          "**Active** means a qualified removal with positive passive margin. "
          "**Useful** passes utility without a qualified removal. "
          "A dash means at least one utility test failed.\n")
    print("| Procedure | " + " | ".join(owners) + " | Both |")
    print("| --- |" + " --- |" * (len(owners)+1))
    for key, title in ENDPOINTS.items():
        margins = {r["owner"]: r for r in data["B2"][key]["rows"]}
        cells = []
        for owner in owners:
            result = data["model_readouts"][owner + "/" + key]
            passive = margins[owner]
            if result["all_utility"] != passive["utility"]:
                raise ValueError((key, owner))
            if result["qualified_removal"]:
                cells.append("Active" if passive["positive"] else "**Both**")
            else:
                cells.append("Useful" if result["all_utility"] else "—")
        if cells.count("Active") + cells.count("**Both**") != data["variants"][key]["qualified_removal"]:
            raise ValueError(key)
        print("| " + title + " | " + " | ".join(cells) + f" | {cells.count('**Both**')} |")
    print("\nCompare the second row with the fourth. The same fine-tuned networks "
          "are evaluated with additional numerical work at inference. "
          "The passive comparator also changes. The table cannot isolate the effect of the solver.\n")
    print("O05 failed the intact watermark prerequisite. Its utility can still be measured. "
          "This table shows selected descriptive endpoints from one benchmark. "
          "It does not replace the frozen primary analysis.\n")
    print("Run `python -X utf8 read_results.py` from the repository root. "
          "The script reads [saved measurements](artifact/analysis/expected/FINAL_ANALYSIS.json). "
          "For independent recomputation from inputs, follow the [reproduction guide](README.md#reproduce-the-analysis).")


if __name__ == "__main__":
    results(json.loads(SOURCE.read_text(encoding="utf8")))
