# SkillGuard — AI Security Review

An ISOM5160 academic prototype for reviewing English agent skills and suspicious prompt text. Both Hugging Face text-classification pipelines run locally on the server. No submitted skill is executed. Do not submit secrets or live credentials.

- Detection: `francisjump/skill-injection-detection_finetuned_model_1.0`, pinned revision `41dee8c7531ed7af280d33a447560c043ff4f8d5`, benign/malicious, 1,024-token input limit matching author evaluation.
- Intent classification: Google BERT-Mini (`google/bert_uncased_L-4_H-256_A-4`), epoch 3, trained on four balanced RedLockX labels. 256-token limit, no silent truncation. The checkpoint archive is split into three parts for GitHub's web upload limit; the app verifies SHA-256 and reconstructs it locally.

Install `requirements.txt` and run:

```bash
streamlit run app.py
```

Streamlit Community Cloud: choose this repository, branch `main`, entry point `app.py`. Python 3.11 or 3.12. No access token is required for the public detector. Model scores are uncalibrated. Review model disagreements and failures manually. The intent evaluation dataset is predominantly synthetic and is not evidence of production detection accuracy.

## Review workflow

Each selected pipeline shows a predicted-label callout, complete model scores and inference timing. Suspicious results prompt defensive next steps; disagreement and failed analysis are explicitly highlighted. The model details are documented here rather than in the review interface.

Published BERT-Mini checkpoint: https://huggingface.co/Chen1236/skillguard-prompt-injection-intent-bert-mini (the app's bundled checkpoint has identical weights).

## Code and interface

`app.py` is organized around `main()` and named pipeline configuration records.
The selected mode is mapped to a tuple of pipeline specifications; a single
loop loads, validates and executes each chosen Hugging Face pipeline. A
dictionary keyed by pipeline and ordered label-score dictionaries preserve each
result and any specific failure. A pandas DataFrame presents the small set of
scores as a table. Input size and token limits are named constants, and overlong
text is rejected rather than silently truncated.

The white interface includes the original local SVG illustrations
(`hero.svg`, `detect.svg`, `intent.svg`) and `style.css`. All four files must
remain next to `app.py`. No external image request, user-generated HTML or
credential is needed. The headline describes a screening layer—not a
network firewall or an automatic guarantee of agent security.

### Combined screening decision

Combined review displays **Decision: Reject** only when the skill detector
predicts `malicious` and the intent classifier predicts `instruction_override`,
`system_prompt_extraction`, or `data_exfiltration`. Both predictions must
complete successfully. A single flag requires human review. A failed pipeline
keeps the review incomplete, and no flags prompt standard publisher and
permissions checks. The JSON export includes the overall `decision` alongside
the per-model predictions. The app records a screening recommendation for the
reviewer, who controls approval in the target system.
