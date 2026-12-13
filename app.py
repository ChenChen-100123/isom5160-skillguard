"""SkillGuard: two defensive Hugging Face pipelines for reviewing untrusted text."""
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import zipfile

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
INTENT = "Chen1236/skillguard-prompt-injection-intent-bert-mini"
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
LOG = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_pipeline(which):
    """Load and cache the selected CPU classifier with its original tokenizer."""
    torch.set_num_threads(2)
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


def input_fingerprint(text, mode):
    """Identify the exact input and mode so stale results cannot be reused."""
    return hashlib.sha256((mode + "\x00" + text).encode("utf-8")).hexdigest()


def read_input():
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
                if file.size > 500_000:
                    raise ValueError("File exceeds 500 KB.")
                text = file.getvalue().decode("utf-8-sig")
                st.caption(f"Selected file: {file.name}. The file takes precedence over pasted text.")
            except (UnicodeError, ValueError) as exc:
                st.error(str(exc))
                text = ""
        submitted = st.button("Analyze text", type="primary", width="stretch")
    return mode, text, submitted


def run_analysis(mode, text):
    """Execute the requested pipelines independently and preserve failures explicitly."""
    result = {}
    requested = []
    if mode != MODES[2]:
        requested.append(("detection", "detector", 1024, "Screening for malicious skill injection…"))
    if mode != MODES[1]:
        requested.append(("intent", "intent", 256, "Classifying prompt injection intent…"))
    for key, which, limit, message in requested:
        try:
            with st.spinner(message):
                classifier = load_pipeline(which)
                scores, seconds, tokens = predict(classifier, text, limit)
            result[key] = {"scores": scores, "seconds": seconds, "tokens": tokens}
        except ValueError as exc:
            result[key + "_error"] = str(exc)
        except Exception:
            # Log unexpected server errors without exposing internal paths to visitors.
            LOG.exception("Pipeline %s failed", key)
            result[key + "_error"] = "The model could not complete the analysis. Please try again."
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
    """Distinguish suspicious, incomplete and unflagged results in any analysis mode."""
    detection = result.get("detection")
    intent = result.get("intent")
    detector_flag = bool(detection and detection["scores"][0]["label"].lower() == "malicious")
    intent_label = intent["scores"][0]["label"] if intent else None
    intent_flag = bool(intent_label and intent_label != "benign")
    incomplete = any(key.endswith("_error") for key in result)
    disagreement = bool(detection and intent and detector_flag != intent_flag)
    return detector_flag or intent_flag, incomplete, disagreement, intent_label


def render_next_steps(result):
    """Suggest defensive next steps without treating model scores as confirmed attacks."""
    suspicious, incomplete, disagreement, intent_label = risk_assessment(result)
    with st.container(border=True):
        st.subheader("3. Recommended next steps")
        if suspicious:
            st.warning("Review required — at least one model flagged suspicious content.")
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
        elif incomplete:
            st.warning("Review incomplete — a failed analysis is not a benign result.")
            st.markdown("Retry with a shorter passage or review the text manually before allowing the skill.")
        else:
            st.success("No suspicious label was returned by the selected model(s).")
            st.markdown("Verify the publisher and permissions before approving an unfamiliar skill.")
        if incomplete and suspicious:
            st.warning("One model failed. The review is incomplete; investigate the remaining warning.")
        st.caption("Model scores are not calibrated probabilities of real-world safety.")


def render_header():
    """Display a restrained, responsive header using only static presentation markup."""
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fb; }
        [data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 2rem; }
        .sg-hero { background: #172b45; color: #fff; padding: 1.65rem 1.85rem;
            border-radius: 18px; margin-bottom: 1.1rem; border-left: 5px solid #38bdf8; }
        .sg-kicker { color: #bae6fd; font-size: .78rem; font-weight: 700;
            letter-spacing: .13em; text-transform: uppercase; margin-bottom: .45rem; }
        .sg-hero h1 { color: #fff !important; margin: 0 0 .35rem; padding: 0; font-size: 2.15rem; }
        .sg-hero p { color: #e0e9f5; margin: 0; max-width: 800px; font-size: .98rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-radius: 12px; }
        @media (max-width: 600px) { .sg-hero { padding: 1.2rem; } .sg-hero h1 { font-size: 1.6rem; } }
        @media (prefers-color-scheme: dark) {
            .stApp { background: #0e1624; }
            [data-testid="stVerticalBlockBorderWrapper"] { background: #172234; }
        }
        </style>
        <section class="sg-hero">
          <div class="sg-kicker">ISOM5160 / AI security review</div>
          <h1>SkillGuard</h1>
          <p>Screen untrusted agent skills and suspicious prompt text before approval. Two independent classifiers help identify risk and intent without executing submitted instructions.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.caption("English text screening | Detection and intent classification")


def main():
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
        else:
            st.session_state["analysis"] = {
                "fingerprint": fingerprint, "result": run_analysis(mode, text)
            }
    saved = st.session_state.get("analysis")
    if saved and saved["fingerprint"] == fingerprint:
        result = saved["result"]
        st.subheader("2. Analysis results")
        if mode == MODES[0]:
            left, right = st.columns(2, gap="large")
            with left:
                render_pipeline_result(result, "detection", "Pipeline 1 | Skill injection detection")
            with right:
                render_pipeline_result(result, "intent", "Pipeline 2 | Prompt injection intent")
        elif mode == MODES[1]:
            render_pipeline_result(result, "detection", "Pipeline 1 | Skill injection detection")
        else:
            render_pipeline_result(result, "intent", "Pipeline 2 | Prompt injection intent")
        render_next_steps(result)
        st.download_button("Download analysis JSON", json.dumps(result, indent=2),
                           file_name="skillguard_result.json", mime="application/json")
    elif saved:
        st.caption("Input or analysis mode changed. Select Analyze text for a new result.")


if __name__ == "__main__":
    main()
