# Reference scripts (sanitized)

These are the **sanitized reference implementations** from the study, not a one-click pipeline. They still require a working GPT-SoVITS v4 installation and your own prepared data/checkpoints.

The public repository intentionally does **not** include:

- datasets, transcripts, audio, or reference audio;
- GPT/SoVITS/RVC/gate weights;
- any absolute path, character name, or dataset name.

## Environment variables

Set these before running:

| Variable | Meaning |
|---|---|
| `GPT_SOVITS_ROOT` | path to the GPT-SoVITS repository (the directory containing `GPT_SoVITS/`) |
| `VOICE_AI_ROOT` | scratch root; defaults to the current directory |
| `VOICE_WORKSPACE` | workspace root; defaults to the current directory |
| `VOICE_DATA_DIR` | prepared evaluation data; defaults to `./data` |
| `VOICE_OUT_DIR` | output root; defaults to `./outputs` |
| `VOICE_GATE_DIR` | gate dataset/checkpoint directory; defaults to `$VOICE_OUT_DIR/gate` |
| `GROUP_A_CKPT` | GPT checkpoint for group A |
| `GROUP_B_CKPT` | GPT checkpoint for group B |
| `BASE_SOVITS` | base v4 SoVITS checkpoint |
| `GROUP_A_LOG` / `GROUP_B_LOG` | prepared GPT log dirs (phoneme/semantic/bert/cnhubert) |
| `GROUP_A_TEST_LIST` / `GROUP_B_TEST_LIST` | per-group evaluation lists |
| `EVAL_LIST` | mixed evaluation list; defaults to `$VOICE_DATA_DIR/eval30.list` |
| `REF_JSON` | reference-audio JSON (wav, text); defaults to `$VOICE_DATA_DIR/ref.json` |
| `EVAL_EXP` / `EVAL_EXP_V4` | GPT data experiment names for v2/v4 token modes |
| `WHISPER_MODEL` | faster-whisper model dir/name |
| `SOVITS_TRAIN_CONFIG` | config used for v4 token extraction |
| `BASELINE_DIR` / `BASELINE_ALL_DIR` | output dirs from `ab_baseline.py` / `ab_all_test.py` |
| `SENTENCE_GEN_DIR` | output dir from the sentence-classifier data generator |

## Expected data layout

```text
$VOICE_DATA_DIR/
  eval30.list                # path|speaker|lang|text, mixed groups
  ref.json                   # {"wav": "...", "text": "..."}
  group_a_test.list
  group_b_test.list
  group_a_manifest.json      # name -> duration metadata
  group_b_manifest.json
  ...
```

The GPT log directories must contain the usual GPT-SoVITS prepared files (`2-name2text-0.txt`, `6-name2semantic-0.tsv`, `3-bert/`, `4-cnhubert/`).

## Suggested order

1. `teacher_forced.py` — teacher-forced CE/top-1/KL/oracle.
2. `build_gate_dataset.py` — token features + CE-winner labels.
3. `train_gate.py` — train the small gate MLP.
4. `eval_gate.py` — teacher-forced gate evaluation.
5. `ab_baseline.py` / `ab_all_test.py` — A/B audio on matched test sets.
6. `r1_entropy.py` / `r2_hard.py` / `r3_soft.py` — routing attempts.
7. `audio_eval.py` — ASR CER + duration metrics.
8. `sentence_classifier.py` — sentence-level A/B classifier.
9. `extract_tokens.py` / `gt_token_decode.py` / `roundtrip.py` — decoder-ceiling and token-injection checks.

## Notes / known pitfalls

- The TTS acceleration path bypasses `infer_panel` monkeypatches. The routing scripts disable `create_acceleration` before loading TTS; keep that if you re-implement.
- `infer_panel` returns `prompt + generated`; when re-injecting tokens, use only the generated part (`y[-idx:]`).
- Routing experiments need a duration/EOS guard; do not trust teacher-forced CE alone.
- These scripts are reference implementations, not a supported package. API changes in GPT-SoVITS may require edits.
- The scripts use `os.chdir(REPO)` at import time; run them from a copy/worktree where that is acceptable.
