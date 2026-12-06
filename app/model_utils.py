"""Shared preprocessing, feature engineering, and inference utilities matching 04_improved_models.ipynb."""

from __future__ import annotations

import html
import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

BGE_MODEL_NAME = "BAAI/bge-base-en-v1.5"

CANONICAL_POST_LABELS = [
    "Early Dating",
    "Breakups",
    "Communication",
    "Trust",
    "Boundaries",
    "Conflict",
    "Sex/Intimacy",
    "Other",
]

CANONICAL_COMMENT_LABELS = [
    "Dating Strategy",
    "Leave/Disengage",
    "Talk it through",
    "Set boundary",
    "Repair/Help",
    "Wait/More info",
    "No advice",
    "Other",
]

MERGED_TRUST_BOUNDARIES = "Trust/Boundaries"
MERGE_SOURCE_LABELS = {"Trust", "Boundaries"}


def normalize_label(val, canonical_list: list[str]):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return np.nan
    return s if s in canonical_list else "Other"


def normalize_reddit_id(s: pd.Series) -> pd.Series:
    """Normalizes Reddit base-36 IDs (strips t1_/t3_ prefixes, .0 float suffixes, and whitespace)."""
    cleaned = (
        s.astype(str)
        .str.strip()
        .str.replace(r"^t[13]_", "", regex=True)
        .str.replace(r"\.0$", "", regex=True)
    )
    invalid = cleaned.str.lower().isin(["", "nan", "none", "null", "na", "<na>"])
    return cleaned.where(~invalid, np.nan)


def standardize_id_columns(df: pd.DataFrame, is_post: bool) -> pd.DataFrame:
    """Maps varying ID column names into canonical `id` (and `parentPostId` for comments)."""
    out = df.copy()
    out.columns = out.columns.str.strip()
    col_lower_map = {c.lower(): c for c in out.columns}

    id_candidates = (
        ["id", "postid", "post_id", "submissionid", "submission_id", "name"]
        if is_post
        else ["id", "commentid", "comment_id", "name"]
    )
    for cand in id_candidates:
        if cand in col_lower_map:
            out["id"] = normalize_reddit_id(out[col_lower_map[cand]])
            break

    if not is_post:
        parent_candidates = [
            "parentpostid",
            "parent_post_id",
            "parentsubmissionid",
            "parent_submission_id",
            "submissionid",
            "submission_id",
            "postid",
            "post_id",
            "link_id",
        ]
        for cand in parent_candidates:
            if cand in col_lower_map:
                out["parentPostId"] = normalize_reddit_id(out[col_lower_map[cand]])
                break

    return out


def clean_reddit_text(text: str) -> str:
    """Unescapes HTML/markdown, strips URLs and Reddit boilerplate, and collapses whitespace."""
    if pd.isna(text):
        return ""
    t = html.unescape(str(text))
    t = re.sub(r"\[([^\]]+)\]\((?:https?://|/search/)[^\)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+|www\.\S+|/search/\?q=\S+", " ", t)
    t = re.sub(r"\\([\[\]\(\)\*\_\#])", r"\1", t)
    t = re.sub(
        r"^(?:original\s*post|last\s*update|update\s*\d*|edit\s*\d*|op)\s*[:\-]?\s*",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"i\s+(?:tried\s+to\s+post|posted)\s+this\s+before[^.!?]*[.!?]",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"i(?:'ve| have)\s+gotten\s+a\s+few\s+requests\s+for\s+(?:an?\s+)?update[^.!?]*[.!?]",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", t).strip()


def prepare_clean_df(
    df: pd.DataFrame,
    is_post: bool,
    canonical_labels: list[str] | None = None,
    deduplicate: bool = True,
    filter_noise_comments: bool = False,
) -> pd.DataFrame:
    """Standardizes IDs, cleans text, normalizes Primary/Secondary labels, and deduplicates."""
    out = standardize_id_columns(df, is_post=is_post)

    if deduplicate and "id" in out.columns:
        has_id = out["id"].notna()
        out = pd.concat(
            [out[has_id].drop_duplicates(subset=["id"]), out[~has_id]],
            ignore_index=True,
        )

    if is_post:
        titles = out["title"].fillna("").apply(clean_reddit_text)
        bodies = out["bodyText"].fillna("").apply(clean_reddit_text)
        out["_clean_text"] = [
            f"{ti} — {bo}" if (ti and bo) else (ti or bo)
            for ti, bo in zip(titles, bodies)
        ]
    else:
        out["_clean_text"] = out["bodyText"].fillna("").apply(clean_reddit_text)

    out = out[out["_clean_text"].str.len() > 0]
    if not is_post and filter_noise_comments:
        noise_pattern = (
            r"(?:^\[deleted\]$|^\[removed\]$|/search/\?q=|kyc\s+utility\s+project)"
        )
        out = out[
            ~out["_clean_text"].str.contains(
                noise_pattern, case=False, na=False, regex=True
            )
        ]

    if canonical_labels is not None and "Primary Label" in out.columns:
        out["true_primary"] = out["Primary Label"].apply(
            lambda x: normalize_label(x, canonical_labels)
        )
        out["true_secondary"] = out["Secondary Label"].apply(
            lambda x: normalize_label(x, canonical_labels)
        )
        out = out[out["true_primary"].notna()]

    if deduplicate:
        out = out.drop_duplicates(subset=["_clean_text"])

    return out.reset_index(drop=True)


def build_comment_context_texts(
    comments_df: pd.DataFrame,
    posts_dfs: list[pd.DataFrame],
    max_title_words: int = 15,
) -> list[str]:
    """Prepends truncated cleaned parent post title when parentPostId matches a valid post id."""
    post_title_map = {}
    for pdf in posts_dfs:
        if pdf is not None and "id" in pdf.columns and "title" in pdf.columns:
            valid = pdf[pdf["id"].notna()].copy()
            clean_titles = (
                valid["title"]
                .fillna("")
                .apply(clean_reddit_text)
                .apply(lambda t: " ".join(t.split()[:max_title_words]))
            )
            post_title_map.update(dict(zip(valid["id"], clean_titles)))

    out = []
    for _, r in comments_df.iterrows():
        c_text = r["_clean_text"]
        pid = r.get("parentPostId", np.nan)
        p_title = post_title_map.get(pid, "") if pd.notna(pid) else ""
        out.append(f"Post topic: {p_title} | Comment: {c_text}" if p_title else c_text)
    return out


def merge_trust_and_boundaries(
    df: pd.DataFrame,
    canonical_labels: list[str],
    merged_label: str = MERGED_TRUST_BOUNDARIES,
) -> tuple[pd.DataFrame, list[str]]:
    """Merges 'Trust' and 'Boundaries' across primary/secondary labels and canonical list."""
    out = df.copy()

    def _map_lbl(val):
        if pd.isna(val):
            return val
        return merged_label if str(val) in MERGE_SOURCE_LABELS else str(val)

    for col in ("true_primary", "true_secondary"):
        if col in out.columns:
            out[col] = out[col].apply(_map_lbl)

    merged_canonical: list[str] = []
    inserted = False
    for lbl in canonical_labels:
        if lbl in MERGE_SOURCE_LABELS:
            if not inserted:
                merged_canonical.append(merged_label)
                inserted = True
        else:
            if lbl not in merged_canonical:
                merged_canonical.append(lbl)
    if not inserted and merged_label not in merged_canonical:
        merged_canonical.append(merged_label)

    return out, merged_canonical


def extract_post_meta_features(df: pd.DataFrame) -> np.ndarray:
    """Extracts the 10 domain/pragmatic cues for post problem classification."""
    rows = []
    for _, r in df.iterrows():
        t = str(r["_clean_text"]).lower()
        title = str(r.get("title", "")).lower()
        rows.append(
            [
                np.log1p(len(t)),
                float("?" in title),
                float(
                    bool(
                        re.search(
                            r"\b(hinge|tinder|bumble|crush|first date|talking stage|ghosted|asked out)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(broke up|breakup|break up|dumped|ex-bf|ex-gf|my ex|divorce|separated)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(no contact|moved on|moving on|still hurt|still love|closure|heartbreak|heartbroken|over him|over her)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(cheat|cheated|cheating|affair|lied|lying|snooped|secret|hiding|boundary|boundaries|controlling|parents|in-laws|mother-in-law|privacy|disrespect)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(communicate|communication|silent treatment|stonewall|open up|bottle up|talk about)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(won't listen|wont listen|doesn't listen|doesnt listen|misunderstanding|misunderstood|shut down|shuts down|not on the same page|mixed signals)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(fight|fighting|yelling|screaming|argue|argument|anger|resentment|blow up|toxic)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(sex|sexual|bedroom|libido|intimacy|intimate|affection|virgin|foreplay)\b",
                            t,
                        )
                    )
                ),
            ]
        )
    return np.array(rows, dtype=float)


def extract_comment_meta_features(df: pd.DataFrame) -> np.ndarray:
    """Extracts the 9 domain/pragmatic cues for comment advice classification."""
    rows = []
    for _, r in df.iterrows():
        t = str(r["_clean_text"]).lower()
        rows.append(
            [
                np.log1p(len(t)),
                float(t.count("?")),
                float(
                    bool(
                        re.search(
                            r"\b(how old|how long|more context|clarify|what happened|give it time|wait and see|need more info|context)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(break up|dump|leave|walk away|end it|divorce|no contact|block)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(talk to|sit down|communicate|tell him|tell her|tell them|have a conversation|express|listen)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(boundary|boundaries|stand your ground|put your foot down|tolerate|say no|non-negotiable)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(therapy|therapist|counseling|counselor|apologize|compromise|work together|couples)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(ask her out|ask him out|ask them out|shoot your shot|flirt|hinge|tinder|date)\b",
                            t,
                        )
                    )
                ),
                float(
                    bool(
                        re.search(
                            r"\b(you should|you need to|i would|my advice|suggest|recommend)\b",
                            t,
                        )
                    )
                ),
            ]
        )
    return np.array(rows, dtype=float)


def compute_smoothed_sample_weights(
    y_primary: Iterable,
    y_target: list[float] | np.ndarray | None = None,
    weight_power: float = 0.40,
) -> np.ndarray:
    """Computes inverse-frequency class weights from y_primary and multiplies by y_target."""
    y_arr = np.asarray(list(y_primary), dtype=object)
    if y_target is None:
        base_arr = np.ones(len(y_arr), dtype=np.float64)
    else:
        base_arr = np.asarray(y_target, dtype=np.float64)

    counts = pd.Series(y_arr).value_counts()
    max_count = counts.max()
    weight_map = {lbl: (max_count / cnt) ** weight_power for lbl, cnt in counts.items()}
    class_w = np.array([weight_map.get(lbl, 1.0) for lbl in y_arr], dtype=np.float64)
    return class_w * base_arr


def build_fused_features(
    train_texts: list[str],
    eval_texts: list[str],
    emb_tr: np.ndarray,
    emb_ev: np.ndarray,
    aux_raw_tr: np.ndarray,
    aux_raw_ev: np.ndarray,
    aux_weight: float = 0.35,
    tfidf_weight: float = 0.50,
):
    """Fits TF-IDF and StandardScaler strictly on train_texts, L2-normalizes each block, and fuses."""
    tfidf = TfidfVectorizer(
        max_features=300,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True,
        norm="l2",
    )
    X_tfidf_tr = tfidf.fit_transform(train_texts).toarray()
    X_tfidf_ev = tfidf.transform(eval_texts).toarray()

    scaler = StandardScaler()
    aux_tr = normalize(scaler.fit_transform(aux_raw_tr), norm="l2")
    aux_ev = normalize(scaler.transform(aux_raw_ev), norm="l2")

    X_tr_fused = np.hstack(
        [
            normalize(emb_tr, norm="l2"),
            aux_weight * aux_tr,
            tfidf_weight * X_tfidf_tr,
        ]
    )
    X_ev_fused = np.hstack(
        [
            normalize(emb_ev, norm="l2"),
            aux_weight * aux_ev,
            tfidf_weight * X_tfidf_ev,
        ]
    )
    return X_tr_fused, X_ev_fused, tfidf, scaler


def apply_class_multipliers(
    proba: np.ndarray,
    classes: np.ndarray,
    multipliers: dict[str, float] | None,
) -> np.ndarray:
    """Applies per-class probability multipliers and returns adjusted predicted labels."""
    if not multipliers:
        return classes[np.argmax(proba, axis=1)]
    mult_vec = np.array([multipliers.get(str(c), 1.0) for c in classes], dtype=np.float64)
    scaled = proba * mult_vec[None, :]
    return classes[np.argmax(scaled, axis=1)]


def transform_for_inference(
    clean_text: str,
    title: str,
    emb_vec: np.ndarray,
    artifacts: dict,
    is_post: bool,
) -> np.ndarray:
    """Builds the exact fused feature vector for a single user-submitted problem."""
    df_row = pd.DataFrame({"_clean_text": [clean_text], "title": [title]})
    aux_raw = (
        extract_post_meta_features(df_row)
        if is_post
        else extract_comment_meta_features(df_row)
    )
    aux_norm = normalize(artifacts["scaler"].transform(aux_raw), norm="l2")
    tfidf_vec = artifacts["tfidf"].transform([clean_text]).toarray()
    emb_norm = normalize(emb_vec.reshape(1, -1), norm="l2")

    return np.hstack(
        [
            emb_norm,
            artifacts["aux_weight"] * aux_norm,
            artifacts["tfidf_weight"] * tfidf_vec,
        ]
    )


def predict_problem_and_advice(
    title: str,
    body: str,
    bundle: dict,
    embed_model,
) -> dict:
    """Classifies the user's dating problem and predicts the actionable advice category."""
    clean_title = clean_reddit_text(title)
    clean_body = clean_reddit_text(body)
    clean_text = (
        f"{clean_title} — {clean_body}"
        if (clean_title and clean_body)
        else (clean_title or clean_body)
    )

    emb_vec = embed_model.encode(
        [clean_text],
        batch_size=1,
        show_progress_bar=False,
        normalize_embeddings=True,
    )[0]

    # 1. Post Problem Classification (7-class Sup v2)
    post_art = bundle["post_model"]
    X_post = transform_for_inference(
        clean_text=clean_text,
        title=clean_title,
        emb_vec=emb_vec,
        artifacts=post_art,
        is_post=True,
    )
    post_clf = post_art["clf"]
    post_proba_raw = post_clf.predict_proba(X_post)[0]
    post_classes = np.array(post_clf.classes_)
    post_mults = post_art.get("class_multipliers") or {}
    mult_vec = np.array(
        [post_mults.get(str(c), 1.0) for c in post_classes], dtype=np.float64
    )
    post_scores = post_proba_raw * mult_vec
    post_scores_norm = post_scores / np.clip(post_scores.sum(), 1e-12, None)
    best_post_idx = int(np.argmax(post_scores_norm))

    problem_probs = {
        str(lbl): float(prob)
        for lbl, prob in sorted(
            zip(post_classes, post_scores_norm),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # 2. Zero-Shot Post -> Actionable Advice Classification (7 actionable classes, excluding "No advice")
    comm_art = bundle["comment_model"]
    X_comm = transform_for_inference(
        clean_text=clean_text,
        title=clean_title,
        emb_vec=emb_vec,
        artifacts=comm_art,
        is_post=False,
    )
    comm_clf = comm_art["clf"]
    raw_adv_probs = comm_clf.predict_proba(X_comm)[0]
    comm_classes = np.array(comm_clf.classes_)

    allowed_mask = np.array(
        [str(c).strip().lower() != "no advice" for c in comm_classes]
    )
    action_classes = comm_classes[allowed_mask]
    action_probs = raw_adv_probs[allowed_mask]
    action_probs_norm = action_probs / np.clip(action_probs.sum(), 1e-12, None)

    advice_probs = {
        str(lbl): float(prob)
        for lbl, prob in sorted(
            zip(action_classes, action_probs_norm),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    top_advice = next(iter(advice_probs.keys()))
    top_advice_conf = advice_probs[top_advice]

    return {
        "clean_text": clean_text,
        "problem_label": str(post_classes[best_post_idx]),
        "problem_confidence": float(post_scores_norm[best_post_idx]),
        "problem_probs": problem_probs,
        "advice_label": top_advice,
        "advice_confidence": float(top_advice_conf),
        "advice_probs": advice_probs,
        "no_advice_raw_prob": float(
            raw_adv_probs[~allowed_mask][0] if (~allowed_mask).any() else 0.0
        ),
    }
