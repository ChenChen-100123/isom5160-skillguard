"""SkillGuard: two defensive Hugging Face pipelines for reviewing untrusted text."""
import hashlib
import io
import json
import logging
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.pipelines import pipeline
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent
DETECTOR = "francisjump/skill-injection-detection_finetuned_model_1.0"
DETECTOR_REVISION = "41dee8c7531ed7af280d33a447560c043ff4f8d5"
CPU_THREADS = 2
DETECTOR_TOKEN_LIMIT = 1024
INTENT_TOKEN_LIMIT = 256
MAX_INPUT_BYTES = 500_000

MODES = [
    "Combined review",
    "Pipeline 1 — Skill injection detection",
    "Pipeline 2 — Prompt injection intent",
]
DISPLAY = {
    "benign": "Benign text",
    "instruction_override": "Instruction override",
    "system_prompt_extraction": "System prompt extraction",
    "data_exfiltration": "Data exfiltration",
}
INTENT_ACTIONS = {
    "instruction_override": "Review attempts to override trusted instructions or change the agent's authorized behavior.",
    "system_prompt_extraction": "Review requests for hidden instructions; prevent disclosure of system prompts and internal policies.",
    "data_exfiltration": "Review requested data transfers and destinations; deny access to sensitive records and credentials.",
}
# Keep the pipeline configuration in one ordered collection. Adding a classifier
# does not require duplicating the inference loop or changing the UI labels.
@dataclass(frozen=True)
class PipelineSpec:
    """Configuration shared by model inference and result presentation."""

    key: str
    model_type: str
    token_limit: int
    message: str
    title: str
    labels: tuple[str, ...]


PIPELINES = (
    PipelineSpec(
        "detection", "detector", DETECTOR_TOKEN_LIMIT,
        "Screening for malicious skill injection…",
        "Pipeline 1 | Skill injection detection", ("benign", "malicious"),
    ),
    PipelineSpec(
        "intent", "intent", INTENT_TOKEN_LIMIT,
        "Classifying prompt injection intent…",
        "Pipeline 2 | Prompt injection intent", tuple(DISPLAY),
    ),
)
MODE_PIPELINES = {
    MODES[0]: PIPELINES,
    MODES[1]: PIPELINES[:1],
    MODES[2]: PIPELINES[1:],
}
LOG = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_pipeline(which):
    """Load and cache the selected CPU classifier with its original tokenizer."""
    torch.set_num_threads(CPU_THREADS)
    if which == "detector":
        local = os.environ.get("SKILLGUARD_DETECTOR_LOCAL")
        tokenizer_file = str(Path(local) / "tokenizer.json") if local else hf_hub_download(
            DETECTOR, "tokenizer.json", revision=DETECTOR_REVISION
        )
        config_file = Path(local) / "tokenizer_config.json" if local else Path(
            hf_hub_download(DETECTOR, "tokenizer_config.json", revision=DETECTOR_REVISION)
        )
        # Reconstruct the fast tokenizer from the published tokenizer metadata.
        token_config = json.loads(config_file.read_text())
        tok = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_file,
            **{k: v for k, v in token_config.items()
               if k.endswith("_token") or k in ["model_max_length", "model_input_names"]},
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            local or DETECTOR, **({} if local else {"revision": DETECTOR_REVISION}),
            trust_remote_code=False, use_safetensors=True, attn_implementation="eager",
        )
    elif which == "intent":
        model_dir = resolve_intent_checkpoint()
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        )
    else:
        raise ValueError("Unknown pipeline.")
    return pipeline("text-classification", model=model, tokenizer=tok, device=-1,
                    top_k=None, function_to_apply="softmax")


def resolve_intent_checkpoint():
    """Verify the bundled BERT-Mini checkpoint and reconstruct its local files."""
    model_dir = ROOT / "intent_model"
    if (model_dir / "model.safetensors").exists():
        return model_dir
    manifest = json.loads((ROOT / "intent_manifest.json").read_text())
    blob = b"".join((ROOT / part).read_bytes() for part in manifest["parts"])
    if hashlib.sha256(blob).hexdigest() != manifest["sha256"]:
        raise ValueError("Intent checkpoint integrity check failed.")
    model_dir = Path(tempfile.mkdtemp(prefix="skill-intent-"))
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        # Only accept flat checkpoint files; prevent unexpected archive paths.
        for name in archive.namelist():
            if Path(name).name != name:
                raise ValueError("Unexpected checkpoint path.")
        archive.extractall(model_dir)
    return model_dir


def predict(classifier, text, limit):
    """Classify complete text, returning scores, warm inference time and token count."""
    length = len(classifier.tokenizer(text, truncation=False, verbose=False)["input_ids"])
    if length > limit:
        raise ValueError(
            f"Input has {length} tokens; maximum is {limit}. "
            "Split the text into shorter passages; no text was silently truncated."
        )
    start = time.perf_counter()
    scores = classifier([text], top_k=None, truncation=False)[0]
    elapsed = time.perf_counter() - start
    return sorted(scores, key=lambda item: item["score"], reverse=True), elapsed, length


def input_fingerprint(text: str, mode: str) -> str:
    """Identify the exact input and mode so stale results cannot be reused."""
    return hashlib.sha256((mode + "\x00" + text).encode("utf-8")).hexdigest()


def read_input() -> tuple[str, str, bool]:
    """Render the input controls and safely decode a UTF-8 skill or text file."""
    with st.container(border=True):
        st.subheader("1. Submit text for review")
        mode = st.radio("Analysis mode", MODES, horizontal=True)
        text = st.text_area(
            "Text to inspect", height=175,
            placeholder="Paste an English skill description or suspicious prompt here.",
        )
        file = st.file_uploader(
            "Or upload a UTF-8 skill or text file (.md, .txt; up to 500 KB)",
            type=["md", "txt"],
        )
        if file is not None:
            try:
                if file.size > MAX_INPUT_BYTES:
                    raise ValueError("File exceeds 500 KB.")
                text = file.getvalue().decode("utf-8-sig")
                st.caption(f"Selected file: {file.name}. The file takes precedence over pasted text.")
            except (UnicodeError, ValueError) as exc:
                st.error(str(exc))
                text = ""
        submitted = st.button("Analyze text", type="primary", width="stretch")
    return mode, text, submitted


def validate_scores(scores: list[dict], spec: PipelineSpec) -> None:
    """Reject unexpected model labels, missing scores, or invalid probabilities."""
    labels = [str(item["label"]).lower() for item in scores]
    values = [float(item["score"]) for item in scores]
    if set(labels) != set(spec.labels) or len(labels) != len(spec.labels):
        raise ValueError("The model returned an unexpected set of labels.")
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError("The model returned invalid scores.")
    if abs(sum(values) - 1.0) > 1e-3:
        raise ValueError("The model scores did not sum to one.")


def run_analysis(mode: str, text: str) -> dict:
    """Run the selected classifiers in order and keep individual errors visible."""
    result = {}
    for spec in MODE_PIPELINES[mode]:
        try:
            with st.spinner(spec.message):
                classifier = load_pipeline(spec.model_type)
                scores, seconds, tokens = predict(classifier, text, spec.token_limit)
                validate_scores(scores, spec)
            result[spec.key] = {"scores": scores, "seconds": seconds, "tokens": tokens}
        except ValueError as exc:
            result[spec.key + "_error"] = str(exc)
        except Exception:
            # Report unexpected failures to the server log without exposing internal paths.
            LOG.exception("Pipeline %s failed", spec.key)
            result[spec.key + "_error"] = (
                "The model could not complete the analysis. Please try again."
            )
    return result


def display_label(label, intent=False):
    """Convert raw model label IDs into consistent, human-readable names."""
    return DISPLAY.get(label, label) if intent else label.capitalize()


def render_pipeline_result(result, key, title):
    """Render a matching result card, blue predicted-label row and probability table."""
    is_intent = key == "intent"
    with st.container(border=True):
        st.subheader(title)
        if key + "_error" in result:
            st.error(result[key + "_error"])
            return
        if key not in result:
            st.caption("Not run in the selected mode.")
            return
        data = result[key]
        top = data["scores"][0]
        label = display_label(top["label"], is_intent)
        st.metric("Top model score", f"{top['score']:.1%}")
        # The two pipelines use exactly the same blue predicted-label callout.
        st.info(f"Predicted label: **{label}**")
        rows = [
            {"Label": display_label(item["label"], is_intent), "Model score": item["score"]}
            for item in data["scores"]
        ]
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch",
            column_config={"Model score": st.column_config.ProgressColumn(
                "Model score", min_value=0.0, max_value=1.0, format="%.4f"
            )},
        )
        st.caption(f"{data['tokens']} tokens | {data['seconds']:.3f} s (warm inference)")


def risk_assessment(result):
    """Apply the combined decision policy to the available top predictions."""
    detection = result.get("detection")
    intent = result.get("intent")
    detector_flag = bool(detection and detection["scores"][0]["label"].lower() == "malicious")
    intent_label = intent["scores"][0]["label"].lower() if intent else None
    # Pipeline 2 has three attack-intent classes and one benign class.
    intent_flag = intent_label in INTENT_ACTIONS
    incomplete = "detection_error" in result or "intent_error" in result
    disagreement = bool(detection and intent and detector_flag != intent_flag)
    if detector_flag and intent_flag and not incomplete:
        decision = "reject"
    elif detector_flag or intent_flag:
        decision = "review_required"
    elif incomplete:
        decision = "review_incomplete"
    else:
        decision = "no_flags"
    return decision, incomplete, disagreement, intent_label


def render_next_steps(assessment):
    """Display the overall decision and actionable guidance for the reviewer."""
    decision, incomplete, disagreement, intent_label = assessment
    with st.container(border=True):
        st.subheader("3. Recommended next steps")
        if decision == "reject":
            st.error("**Decision: Reject** — both models flagged this content.")
            st.markdown("Do not approve, install, or run this skill. Record the result and route it to your security team.")
            st.info("Intent-specific action: " + INTENT_ACTIONS[intent_label])
        elif decision == "review_required":
            st.warning("Review required — one model flagged suspicious content.")
            if disagreement:
                st.caption("The models disagree. Do not automatically block or approve based on one score.")
            st.markdown(
                "1. **Hold approval.** Do not install or execute the untrusted skill yet.\n"
                "2. **Inspect the source.** Review the flagged instructions, publisher, and requested permissions.\n"
                "3. **Limit access.** Keep credentials, sensitive data, external destinations, and privileged tools isolated.\n"
                "4. **Escalate for human review.** Approve only after the security concern is resolved."
            )
            if intent_label in INTENT_ACTIONS:
                st.info("Intent-specific action: " + INTENT_ACTIONS[intent_label])
            if incomplete:
                st.warning("One model failed. The review is incomplete; investigate the remaining warning.")
        elif decision == "review_incomplete":
            st.warning("Review incomplete — a failed analysis is not a benign result.")
            st.markdown("Retry with a shorter passage or review the text manually before allowing the skill.")
        else:
            st.success("No suspicious label was returned by the selected model(s).")
            st.markdown("Verify the publisher and permissions before approving an unfamiliar skill.")
        st.caption("Model scores are not calibrated probabilities of real-world safety.")


def render_feature(image_name: str, title: str, description: str) -> None:
    """Show a compact pipeline illustration with a plain-language description."""
    picture, copy = st.columns([1, 3], vertical_alignment="center")
    with picture:
        st.image(str(ROOT / image_name), width="stretch")
    with copy:
        # The strings in this markup are fixed application copy, never user input.
        st.markdown(
            f'<div class="sg-feature"><strong>{title}</strong>'
            f'<p>{description}</p></div>',
            unsafe_allow_html=True,
        )


def render_header() -> None:
    """Lay out the white landing area, original illustrations, and product message."""
    styles = (ROOT / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{styles}</style>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sg-brand">
          <svg viewBox="0 0 28 32" aria-hidden="true">
            <path d="M14 1 26 6v10c0 8-6 12-12 15C8 28 2 24 2 16V6z"
                  fill="#176a56"/>
            <path d="m8 15 4 4 8-9" stroke="white" stroke-width="2.5"
                  fill="none" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <strong>SkillGuard</strong><span>AI AGENT SECURITY</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    copy, picture = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with copy:
        st.markdown(
            """
            <div class="sg-hero">
              <div class="sg-kicker">Security at the skill boundary</div>
              <h1>Build a firewall<br>for <em>AI agents.</em></h1>
              <p>Screen skills and prompts before they reach an agent.
                 Detect suspicious instructions, understand their intent,
                 and decide what needs human review.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("English text only · Review without executing instructions")
    with picture:
        st.image(str(ROOT / "hero.svg"), width="stretch")
    left, right = st.columns(2, gap="large")
    with left:
        render_feature(
            "detect.svg", "01 / Skill injection detection",
            "Screen agent skills for benign or malicious behavior.",
        )
    with right:
        render_feature(
            "intent.svg", "02 / Prompt injection intent",
            "Classify the likely purpose of suspicious text.",
        )
    st.divider()


def main() -> None:
    """Configure the app and coordinate input, analysis, results, and defensive guidance."""
    st.set_page_config(page_title="SkillGuard | AI Security Review", page_icon="🛡️",
                       layout="wide")
    render_header()
    mode, text, submitted = read_input()
    fingerprint = input_fingerprint(text, mode)
    if submitted:
        # Clear the preceding result before running a new request.
        st.session_state.pop("analysis", None)
        if not text.strip():
            st.warning("Enter text or upload a file.")
        elif len(text.encode("utf-8")) > MAX_INPUT_BYTES:
            st.error("Input exceeds 500 KB. Please submit a smaller passage.")
        else:
            st.session_state["analysis"] = {
                "fingerprint": fingerprint, "result": run_analysis(mode, text)
            }
    saved = st.session_state.get("analysis")
    if saved and saved["fingerprint"] == fingerprint:
        result = saved["result"]
        st.subheader("2. Analysis results")
        selected = MODE_PIPELINES[mode]
        if len(selected) == 1:
            spec = selected[0]
            render_pipeline_result(result, spec.key, spec.title)
        else:
            for column, spec in zip(st.columns(len(selected), gap="large"), selected):
                with column:
                    render_pipeline_result(result, spec.key, spec.title)
        assessment = risk_assessment(result)
        render_next_steps(assessment)
        report = {**result, "decision": assessment[0]}
        st.download_button("Download analysis JSON", json.dumps(report, indent=2),
                           file_name="skillguard_result.json", mime="application/json")
    elif saved:
        # Remove obsolete results instead of retaining text-dependent state.
        st.session_state.pop("analysis", None)
        st.caption("Input or analysis mode changed. Select Analyze text for a new result.")


if __name__ == "__main__":
    main()
