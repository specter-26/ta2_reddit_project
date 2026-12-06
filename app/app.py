"""Streamlit app for classifying dating problems and recommending advice categories using 04_improved_models Sup v2."""

from __future__ import annotations

import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(6)

from model_utils import BGE_MODEL_NAME, predict_problem_and_advice

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "models" / "dating_advisor_v2.joblib"
CROSSTAB_PATH = BASE_DIR / "problem_to_suggestion_crosstab.csv"

st.set_page_config(
    page_title="Dating Problem Classifier & Advice Finder",
    page_icon="💬",
    layout="wide",
)

PROBLEM_DESCRIPTIONS = {
    "Early Dating": "Navigating crushes, dating apps, first dates, asking someone out, mixed signals, or early-stage momentum.",
    "Breakups": "Processing a breakup, handling an ex, deciding on no-contact, or moving on after a relationship ends.",
    "Communication": "Struggles with opening up, feeling unheard, misunderstandings, mismatched expectations, or silent treatment.",
    "Trust/Boundaries": "Honesty, secrecy, jealousy, suspected infidelity, privacy, controlling behavior, or personal limits.",
    "Conflict": "Recurring arguments, escalation, resentment, emotional blow-ups, or unresolved disagreements.",
    "Sex/Intimacy": "Physical intimacy, mismatched libido, affection, sexual boundaries, or bedroom compatibility.",
    "Other": "Complex or mixed relationship situations that span multiple life circumstances outside the core categories.",
}

ADVICE_DETAILS = {
    "Dating Strategy": {
        "headline": "Focus on pacing, clarity, and intentional dating moves.",
        "guidance": (
            "Consider how you initiate, reciprocate, or clarify intentions. "
            "Small, low-pressure actions—like asking directly for a date, matching effort, "
            "or keeping your options open—help reveal genuine interest early on."
        ),
        "accent": "🧭",
    },
    "Talk it through": {
        "headline": "Have an honest, calm, direct conversation.",
        "guidance": (
            "Share what you're noticing and feeling using 'I' statements rather than assumptions. "
            "Giving the other person a clear chance to explain their perspective often clears up "
            "misunderstandings before they turn into resentment."
        ),
        "accent": "🗣️",
    },
    "Set boundary": {
        "headline": "Define and hold a clear personal limit.",
        "guidance": (
            "State clearly what behavior is or isn't okay for you, along with what you will do "
            "to protect your time, privacy, or emotional well-being—and follow through consistently."
        ),
        "accent": "🛡️",
    },
    "Repair/Help": {
        "headline": "Work together on rebuilding—or bring in outside support.",
        "guidance": (
            "If both people are willing to take accountability and invest effort, focus on concrete "
            "repair steps, mutual compromise, or couples/individual counseling to rebuild trust and habits."
        ),
        "accent": "🤝",
    },
    "Leave/Disengage": {
        "headline": "Step back, end the dynamic, or walk away.",
        "guidance": (
            "When core trust is broken, disrespect is ongoing, or your needs are repeatedly dismissed, "
            "creating distance (or ending the relationship / going no-contact) protects your peace."
        ),
        "accent": "🚪",
    },
    "Wait/More info": {
        "headline": "Pause before deciding and gather more context.",
        "guidance": (
            "Avoid jumping to a final conclusion right away. Observe patterns over a bit more time "
            "or gather missing facts before making a major commitment or breakup decision."
        ),
        "accent": "⏳",
    },
    "Other": {
        "headline": "Take a nuanced, situation-specific approach.",
        "guidance": (
            "Your situation touches practical or circumstantial factors that don't fit a single standard "
            "script—focus on your personal priorities, safety, and long-term well-being."
        ),
        "accent": "✨",
    },
}

EXAMPLES = {
    "Select an example...": ("", ""),
    "Mixed signals on Hinge (Early Dating)": (
        "Matched with someone great on Hinge, should I ask them out again?",
        "We went on two really good dates over the past two weeks and texted every day, "
        "but over the last three days their replies have gotten much shorter. "
        "I don't want to come on too strong, should I ask them out for this weekend or pull back?",
    ),
    "Partner goes through my phone (Trust/Boundaries)": (
        "My boyfriend keeps checking my phone when I'm in the shower",
        "We've been together for 10 months and I've never cheated or hidden anything, "
        "but I caught him reading my messages with my friends twice now. When I brought it up, "
        "he said if I have nothing to hide it shouldn't matter. I feel my privacy isn't respected.",
    ),
    "Silent treatment after arguments (Communication / Conflict)": (
        "My partner shuts down for days whenever we disagree",
        "Whenever we have even a minor disagreement about chores or plans, my girlfriend stops talking "
        "to me for two or three days. I try to sit down and talk it through calmly, but she won't "
        "open up and it leaves me walking on eggshells.",
    ),
    "Mismatched libido (Sex/Intimacy)": (
        "Feeling disconnected because of mismatched sex drives",
        "We love each other and get along great day to day, but for the last year our intimacy "
        "has dropped to almost nothing. I feel rejected when I initiate and I don't know how to "
        "bring it up without making them feel pressured.",
    ),
    "Ex reached out after breakup (Breakups)": (
        "My ex texted 'I miss you' after 3 months of no contact",
        "We broke up three months ago because we kept fighting about the same things. "
        "I've finally started feeling okay again, and tonight he texted asking to meet up for coffee. "
        "Part of me still loves him, what should I do?",
    ),
}


@st.cache_resource(show_spinner="Loading BGE encoder and Sup v2 classifiers...")
def load_models():
    if not BUNDLE_PATH.exists():
        return None, None
    bundle = joblib.load(BUNDLE_PATH)
    model_name = bundle.get("bge_model_name", BGE_MODEL_NAME)
    try:
        embed_model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        embed_model = SentenceTransformer(model_name)
    return bundle, embed_model


@st.cache_data
def load_crosstab() -> pd.DataFrame | None:
    if not CROSSTAB_PATH.exists():
        return None
    return pd.read_csv(CROSSTAB_PATH, index_col=0)


def apply_example():
    choice = st.session_state.get("example_choice", "Select an example...")
    title_val, body_val = EXAMPLES.get(choice, ("", ""))
    if choice != "Select an example...":
        st.session_state["title_input"] = title_val
        st.session_state["body_input"] = body_val


def main():
    st.title("Dating Problem Classifier & Advice Finder")
    st.caption(
        "Powered by the **Sup v2 (`BAAI/bge-base-en-v1.5` + Pragmatic Cues + TF-IDF + Logistic Regression)** "
        "models from `04_improved_models.ipynb`."
    )

    bundle, embed_model = load_models()
    if bundle is None or embed_model is None:
        st.error(
            f"Trained model bundle not found at `{BUNDLE_PATH}`.\n\n"
            "Run `python train_models.py` first to train and save the `04_improved_models` classifiers."
        )
        st.stop()

    post_meta = bundle["post_model"]
    comm_meta = bundle["comment_model"]

    with st.sidebar:
        st.header("Try an Example")
        st.selectbox(
            "Load a sample dating problem",
            options=list(EXAMPLES.keys()),
            key="example_choice",
            on_change=apply_example,
        )
        st.divider()
        st.header("Model Details (04_improved_models)")
        st.markdown(
            f"- **Encoder:** `{bundle['bge_model_name']}`\n"
            f"- **Problem Classifier:** 7-class Logistic Regression "
            f"(N={post_meta['n_samples']:,}, 5-fold CV Acc={post_meta['cv_strict_acc']:.3f}, "
            f"Macro F1={post_meta['cv_macro_f1']:.3f})\n"
            f"- **Advice Classifier:** 8-class comment model applied zero-shot to posts "
            f"(N={comm_meta['n_samples']:,}, 5-fold CV Acc={comm_meta['cv_strict_acc']:.3f}), "
            f"renormalized over the **7 actionable advice categories**.\n"
            f"- **Zero-Shot Post → Advice Eval (Notebook 04):** 73.8% Top-1 / 91.4% Top-2 hit rate on 244 held-out threads."
        )

    if "title_input" not in st.session_state:
        st.session_state["title_input"] = ""
    if "body_input" not in st.session_state:
        st.session_state["body_input"] = ""

    with st.form("problem_form"):
        title = st.text_input(
            "Short summary or title (optional)",
            key="title_input",
            placeholder="e.g., My partner cancels plans last minute every week",
        )
        body = st.text_area(
            "Describe your dating or relationship problem",
            key="body_input",
            height=170,
            placeholder=(
                "Share what happened, how long you've been dating or together, "
                "and what you're unsure about..."
            ),
        )
        submitted = st.form_submit_button(
            "Classify Problem & Get Advice Category",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not title.strip() and not body.strip():
            st.warning("Please enter a dating or relationship problem above.")
            st.stop()

        with st.spinner("Analyzing problem and matching advice category..."):
            result = predict_problem_and_advice(
                title=title,
                body=body,
                bundle=bundle,
                embed_model=embed_model,
            )

        prob_lbl = result["problem_label"]
        prob_conf = result["problem_confidence"]
        adv_lbl = result["advice_label"]
        adv_conf = result["advice_confidence"]
        adv_info = ADVICE_DETAILS.get(adv_lbl, ADVICE_DETAILS["Other"])

        st.divider()
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.subheader("1. Problem Classification")
            st.metric(
                label="Predicted Problem Category",
                value=prob_lbl,
                delta=f"{prob_conf:.1%} confidence",
                delta_color="off",
            )
            st.info(PROBLEM_DESCRIPTIONS.get(prob_lbl, ""))

        with col2:
            st.subheader("2. Recommended Advice Category")
            st.metric(
                label="Top Actionable Advice",
                value=f"{adv_info['accent']} {adv_lbl}",
                delta=f"{adv_conf:.1%} share among advice",
                delta_color="off",
            )
            st.success(f"**{adv_info['headline']}**\n\n{adv_info['guidance']}")

        ranked_adv = list(result["advice_probs"].items())
        if len(ranked_adv) > 1:
            runner_up, runner_conf = ranked_adv[1]
            st.caption(
                f"Runner-up advice category: **{runner_up}** ({runner_conf:.1%}). "
                f"*(Raw non-advice filter probability: {result['no_advice_raw_prob']:.1%}, excluded before renormalizing across actionable categories as in Notebook 04 Cell 11.)*"
            )

        st.divider()
        chart_col1, chart_col2 = st.columns(2, gap="large")

        with chart_col1:
            st.markdown("#### Problem Category Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Category": list(result["problem_probs"].keys()),
                    "Probability (%)": [
                        round(v * 100, 1) for v in result["problem_probs"].values()
                    ],
                }
            )
            st.bar_chart(
                prob_df.set_index("Category"),
                horizontal=True,
                color="#2a78d6",
            )

        with chart_col2:
            st.markdown("#### Actionable Advice Probabilities")
            adv_df = pd.DataFrame(
                {
                    "Advice Category": list(result["advice_probs"].keys()),
                    "Share (%)": [
                        round(v * 100, 1) for v in result["advice_probs"].values()
                    ],
                }
            )
            st.bar_chart(
                adv_df.set_index("Advice Category"),
                horizontal=True,
                color="#1f9d8b",
            )

        crosstab = load_crosstab()
        if crosstab is not None:
            with st.expander("How Reddit commenters typically respond to this problem category"):
                if prob_lbl == "Trust/Boundaries":
                    rows = [r for r in ["Trust/Infidelity", "Boundaries"] if r in crosstab.index]
                elif prob_lbl in crosstab.index:
                    rows = [prob_lbl]
                else:
                    rows = []

                if rows:
                    st.dataframe(crosstab.loc[rows].round(1), width="stretch")
                else:
                    st.dataframe(crosstab.round(1), width="stretch")


if __name__ == "__main__":
    main()
