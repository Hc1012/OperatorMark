# OperatorMark by owner

**Both** means a qualified removal with nonpositive passive margin. **Active** means a qualified removal with positive passive margin. **Useful** passes utility without a qualified removal. A dash means at least one utility test failed.

| Procedure | O01 | O02 | O03 | O04 | O05 | O06 | O07 | O08 | O09 | O10 | Both |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 320 updates | Active | Active | Active | — | Useful | Active | Active | Active | Active | Active | 0 |
| 1,920 updates | — | — | — | — | — | — | — | — | — | — | 0 |
| 1,920 + Jacobi16 | — | — | — | Active | — | Active | — | — | **Both** | — | 1 |
| 1,920 + Jacobi256 | **Both** | — | **Both** | **Both** | — | Active | **Both** | **Both** | **Both** | **Both** | 7 |
| A4 derivative | Active | Active | Active | Active | Useful | Active | Active | Active | Active | Active | 0 |
| A5B3 derivative | Active | Active | Active | Active | Useful | Active | Active | Active | Active | Active | 0 |

Compare the second row with the fourth. The same fine-tuned networks are evaluated with additional numerical work at inference. The passive comparator also changes. The table cannot isolate the effect of the solver.

O05 failed the intact watermark prerequisite. Its utility can still be measured. This table shows selected descriptive endpoints from one benchmark. It does not replace the frozen primary analysis.

Run `python -X utf8 read_results.py` from the repository root. The script reads [saved measurements](artifact/analysis/expected/FINAL_ANALYSIS.json). For independent recomputation from inputs, follow the [reproduction guide](README.md#reproduce-the-analysis).
