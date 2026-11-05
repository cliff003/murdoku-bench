# Screenshot track results

| File | Contents |
|---|---|
| [`RESULTS.md`](RESULTS.md) | All tables: acceptance, episodes, failure types, perception probe, image sizes and tokens |
| `summary.json` | The same numbers as structured data, per model |
| `<model>/failures.csv` | One row per condition: strict scores and the mutually exclusive failure types |
| `<model>/probe_validity.csv` | One row per probe group: parse and truncation counts, the 7/8 gate, and the metrics of valid groups |
| `<model>/compare.csv` | T, V and VT paired by puzzle: solved, placement accuracy, clue rate, tokens, turns, McNemar and Wilcoxon tests |

The columns of `RESULTS.md`:

- **Strict solved**: the submitted arrangement and the named murderer both match the answer key. This is the
  official score.
- **Placements all correct** and **verdict correct** count each part alone. The verdict is one of a few people and
  can be guessed, so verdict-correct alone overstates what a model understood.
- **Execution, coverage and measurement** are the acceptance layers of [`docs/vision.md`](../../docs/vision.md).
- **board_exact**: the transcription has every layer right. **P\***: with the true clues, the transcribed board still
  proves the recorded solution and verdict, so the reading errors did not matter for this puzzle.
  **cells_all_layers_acc**: the share of cells read correctly in all layers.
- **N/A (protocol truncation)**: too many responses in this group hit the token limit before their answer ended,
  so the group measured nothing. It does not mean the model reads images badly: Muse-Glimmer-30B's default probe is
  N/A for this reason, and its perception is unmeasured here, not zero.

Reruns of infrastructure failures replace the failed record and nothing else: Qwen3.8-27B's `V` has one such rerun
(`bd8a75b1efb6a2d4-vision`).
