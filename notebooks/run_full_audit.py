import os
import sys
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    brier_score_loss, confusion_matrix, make_scorer
)
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reposcore_utils import strip_badges, STRUCTURED_COLS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "models", "repos_final_with_topics.csv")
OUT_JSON = os.path.join(BASE_DIR, "models", "audit_results.json")
OUT_CAL_PNG = os.path.join(BASE_DIR, "models", "calibration_curve_v2.png")

EXTRA_LEAK_RE = re.compile(
    r"\b(img|href|https?|md|pytest|workflows?|travis|codecov|coverage|tests?)\b",
    re.IGNORECASE,
)

def clean_extended(text):
    t = strip_badges(text)
    t = re.sub(r"<[^>]+>", " ", t)
    return EXTRA_LEAK_RE.sub(" ", t)

df = pd.read_csv(DATA_PATH)
df["readme_text"] = df["readme_text"].fillna("")
df["topics"] = df["topics"].fillna("")
df["has_readme"] = df["has_readme"].astype(int)
y = df["quality"].values
n_total = len(df)
n_pos = int(y.sum())
pos_rate = float(y.mean())
brier_baseline = float(pos_rate * (1.0 - pos_rate))
print(f"Dataset: N={n_total}, pos={n_pos} ({pos_rate*100:.2f}%), Brier baseline={brier_baseline:.4f}")

# Train/hold-out split by row index so every ablation uses the EXACT same 80/20 split
idx_all = np.arange(n_total)
idx_train, idx_test, y_train, y_test = train_test_split(
    idx_all, y, test_size=0.2, random_state=42, stratify=y
)
df_train, df_test = df.iloc[idx_train], df.iloc[idx_test]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": "roc_auc",
}

def build_features(readme_fn, struct_cols, use_text=True, use_struct=True):
    parts_tr, parts_te = [], []
    if use_text:
        vec_rm = TfidfVectorizer(max_features=500, stop_words="english")
        X_rm_tr = vec_rm.fit_transform(df_train["readme_text"].apply(readme_fn))
        X_rm_te = vec_rm.transform(df_test["readme_text"].apply(readme_fn))
        vec_tp = TfidfVectorizer(max_features=100)
        X_tp_tr = vec_tp.fit_transform(df_train["topics"])
        X_tp_te = vec_tp.transform(df_test["topics"])
        parts_tr.extend([X_rm_tr, X_tp_tr])
        parts_te.extend([X_rm_te, X_tp_te])
    if use_struct:
        X_st_tr = csr_matrix(df_train[struct_cols].fillna(0).astype(float).values)
        X_st_te = csr_matrix(df_test[struct_cols].fillna(0).astype(float).values)
        parts_tr.append(X_st_tr)
        parts_te.append(X_st_te)
    X_tr = hstack(parts_tr).tocsr() if len(parts_tr) > 1 else parts_tr[0].tocsr()
    X_te = hstack(parts_te).tocsr() if len(parts_te) > 1 else parts_te[0].tocsr()
    scaler = StandardScaler(with_mean=False)
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    return X_tr, X_te

def eval_config(name, clf, X_tr, X_te):
    cv_res = cross_validate(clf, X_tr, y_train, cv=cv, scoring=scoring)
    clf.fit(X_tr, y_train)
    proba_te = clf.predict_proba(X_te)[:, 1]
    pred_te = (proba_te >= 0.50).astype(int)
    auc_te = float(roc_auc_score(y_test, proba_te)) if len(np.unique(y_test)) > 1 else 0.5
    out = {
        "cv_f1_mean": round(float(cv_res["test_f1"].mean()), 3),
        "cv_f1_std": round(float(cv_res["test_f1"].std()), 3),
        "cv_precision_mean": round(float(cv_res["test_precision"].mean()), 3),
        "cv_precision_std": round(float(cv_res["test_precision"].std()), 3),
        "cv_recall_mean": round(float(cv_res["test_recall"].mean()), 3),
        "cv_recall_std": round(float(cv_res["test_recall"].std()), 3),
        "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 3),
        "cv_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 3),
        "holdout_f1_050": round(float(f1_score(y_test, pred_te, zero_division=0)), 3),
        "holdout_precision_050": round(float(precision_score(y_test, pred_te, zero_division=0)), 3),
        "holdout_recall_050": round(float(recall_score(y_test, pred_te, zero_division=0)), 3),
        "holdout_roc_auc": round(auc_te, 3),
        "holdout_brier": round(float(brier_score_loss(y_test, proba_te)), 4),
    }
    print(f"[{name}] CV F1={out['cv_f1_mean']:.3f}±{out['cv_f1_std']:.3f} | CV AUC={out['cv_roc_auc_mean']:.3f}±{out['cv_roc_auc_std']:.3f} | Holdout AUC={out['holdout_roc_auc']:.3f} | Brier={out['holdout_brier']:.4f}")
    return out

no_proxy_cols = [c for c in STRUCTURED_COLS if c not in ("stars", "repo_age_days")]

ablations = {}
# (a) Raw README (no badge strip) + all structured
X_tr_raw, X_te_raw = build_features(lambda s: s, STRUCTURED_COLS, True, True)
ablations["rf_raw_readme"] = eval_config("RF Raw README", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_raw, X_te_raw)

# (b) Current: strip_badges + all structured
X_tr_cur, X_te_cur = build_features(strip_badges, STRUCTURED_COLS, True, True)
ablations["rf_badge_stripped"] = eval_config("RF Badge-Stripped", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_cur, X_te_cur)

# (c) Extended token-stripped README + all structured
X_tr_ext, X_te_ext = build_features(clean_extended, STRUCTURED_COLS, True, True)
ablations["rf_extended_stripped"] = eval_config("RF Extended-Stripped", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_ext, X_te_ext)

# (d) Without stars & repo_age_days
X_tr_noproxy, X_te_noproxy = build_features(clean_extended, no_proxy_cols, True, True)
ablations["rf_no_stars_age"] = eval_config("RF No Stars/Age", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_noproxy, X_te_noproxy)

# (e) Structured only
X_tr_st, X_te_st = build_features(strip_badges, STRUCTURED_COLS, False, True)
ablations["rf_structured_only"] = eval_config("RF Structured Only", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_st, X_te_st)

# (f) Text only (README + Topics)
X_tr_txt, X_te_txt = build_features(strip_badges, STRUCTURED_COLS, True, False)
ablations["rf_text_only"] = eval_config("RF Text Only", RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), X_tr_txt, X_te_txt)

# Baselines
baselines = {}
baselines["majority_class"] = eval_config("Majority Class", DummyClassifier(strategy="most_frequent"), X_tr_cur, X_te_cur)
X_tr_stars, X_te_stars = build_features(strip_badges, ["stars"], False, True)
baselines["stars_only_lr"] = eval_config("Stars-Only LR", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), X_tr_stars, X_te_stars)
baselines["logistic_regression"] = eval_config("Logistic Regression (All)", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), X_tr_cur, X_te_cur)

# Unified Threshold Sweep on X_train CV ONLY + Hold-out at 0.30 & 0.50
rf_main = RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42)
cv_proba_tr = cross_val_predict(rf_main, X_tr_cur, y_train, cv=cv, method="predict_proba")[:, 1]
threshold_sweep = {}
for t in [0.30, 0.40, 0.50, 0.60, 0.70]:
    p_t = (cv_proba_tr >= t).astype(int)
    threshold_sweep[f"{t:.2f}"] = {
        "precision": round(float(precision_score(y_train, p_t, zero_division=0)), 3),
        "recall": round(float(recall_score(y_train, p_t, zero_division=0)), 3),
        "f1": round(float(f1_score(y_train, p_t, zero_division=0)), 3),
    }

rf_main.fit(X_tr_cur, y_train)
proba_te_main = rf_main.predict_proba(X_te_cur)[:, 1]
holdout_eval = {}
for t in [0.30, 0.50]:
    p_t = (proba_te_main >= t).astype(int)
    holdout_eval[f"{t:.2f}"] = {
        "confusion_matrix": confusion_matrix(y_test, p_t).tolist(),
        "precision": round(float(precision_score(y_test, p_t, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, p_t, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, p_t, zero_division=0)), 3),
    }
print("Holdout 0.30:", holdout_eval["0.30"])
print("Holdout 0.50:", holdout_eval["0.50"])

# Calibration: Uncalibrated vs Sigmoid vs Isotonic
cal_sig = CalibratedClassifierCV(RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), method="sigmoid", cv=5)
cal_iso = CalibratedClassifierCV(RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42), method="isotonic", cv=5)
cal_sig.fit(X_tr_cur, y_train)
cal_iso.fit(X_tr_cur, y_train)
proba_sig = cal_sig.predict_proba(X_te_cur)[:, 1]
proba_iso = cal_iso.predict_proba(X_te_cur)[:, 1]
calibration = {
    "brier_baseline": round(brier_baseline, 4),
    "brier_uncalibrated_rf": round(float(brier_score_loss(y_test, proba_te_main)), 4),
    "brier_sigmoid": round(float(brier_score_loss(y_test, proba_sig)), 4),
    "brier_isotonic": round(float(brier_score_loss(y_test, proba_iso)), 4),
}
print("Calibration Brier:", calibration)

# Plot 10-bin Reliability Diagram
fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
for label, probs, marker in [
    (f"Uncalibrated RF (Brier={calibration['brier_uncalibrated_rf']:.3f})", proba_te_main, "o"),
    (f"Platt Sigmoid (Brier={calibration['brier_sigmoid']:.3f})", proba_sig, "s"),
    (f"Isotonic (Brier={calibration['brier_isotonic']:.3f})", proba_iso, "^"),
]:
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker=marker, linewidth=1.8, label=label)
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Fraction of Positives")
ax.set_title("Hold-Out Calibration Reliability Diagram (8 Quantile Bins)")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_CAL_PNG)
plt.close()

# SHAP Additivity Assertion
explainer = shap.TreeExplainer(rf_main)
X_sample = X_te_cur[:10].toarray()
sv = explainer.shap_values(X_sample, check_additivity=True)
sv1 = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
ev = float(np.ravel(explainer.expected_value)[-1])
pred_sample = rf_main.predict_proba(X_sample)[:, 1]
reconstructed = ev + sv1.sum(axis=1)
max_err = float(np.max(np.abs(reconstructed - pred_sample)))
assert np.allclose(reconstructed, pred_sample, atol=1e-4), f"SHAP additivity failed: max_err={max_err}"
print(f"SHAP additivity PASSED: expected_value={ev:.4f}, max_err={max_err:.2e}")

results = {
    "dataset": {"n_total": n_total, "n_train": len(idx_train), "n_test": len(idx_test), "n_pos": n_pos, "pos_rate": round(pos_rate, 4)},
    "ablations": ablations,
    "baselines": baselines,
    "cv_threshold_sweep_train": threshold_sweep,
    "holdout_eval": holdout_eval,
    "calibration": calibration,
    "shap_check": {"expected_value_class1": round(ev, 4), "max_additivity_error": max_err, "passed": True},
}
with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("Saved", OUT_JSON)
