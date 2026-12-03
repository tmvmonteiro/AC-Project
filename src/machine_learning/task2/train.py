import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import RANDOM_STATE, format_best_hp_row, slice_temporal_window
from task2.features import TARGET_COACH, build_coach_change_dataset

FIRST_TEST_YEAR = 2000


def apply_smote(X, y, k_neighbors=5, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    n_to_gen = len(neg_idx) - len(pos_idx)
    if n_to_gen <= 0 or len(pos_idx) < 2:
        return X_arr, y_arr

    X_pos = X_arr[pos_idx]
    k = min(k_neighbors, len(X_pos) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_pos)
    _, indices = nn.kneighbors(X_pos)

    synth = []
    for _ in range(n_to_gen):
        i = int(rng.integers(0, len(X_pos)))
        nbrs = indices[i, 1:]
        nbr = int(nbrs[int(rng.integers(0, len(nbrs)))])
        alpha = float(rng.random())
        synth.append(X_pos[i] + alpha * (X_pos[nbr] - X_pos[i]))

    X_out = np.vstack([X_arr, np.asarray(synth)])
    y_out = np.concatenate([y_arr, np.ones(n_to_gen, dtype=int)])
    return X_out, y_out


def apply_resampling(X, y, method, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    if method in ("None", "ClassWeight") or len(pos_idx) == 0 or len(neg_idx) == 0:
        return X_arr, y_arr
    if method == "RandomUndersampling":
        keep_neg = rng.choice(neg_idx, size=len(pos_idx), replace=False)
        keep_idx = np.sort(np.concatenate([pos_idx, keep_neg]))
        return X_arr[keep_idx], y_arr[keep_idx]
    if method == "RandomOversampling":
        add_pos = rng.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
        X_out = np.vstack([X_arr, X_arr[add_pos]])
        y_out = np.concatenate([y_arr, y_arr[add_pos]])
        perm = rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]
    if method == "SMOTE":
        X_out, y_out = apply_smote(X_arr, y_arr, k_neighbors=5, seed=seed)
        perm = rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]
    return X_arr, y_arr


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0
    brier = float(brier_score_loss(y_true, y_prob))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    return {
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "brier": brier,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "g_mean": float(np.sqrt(max(0.0, rec * specificity))),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": rec,
        "specificity": specificity,
        "base_rate": float(np.mean(y_true)),
    }


def _tune_classifier(estimator, param_grid):
    return GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        scoring="average_precision",
        n_jobs=-1,
    )


def get_coach_classifier_suite(use_balanced=True):
    cw = "balanced" if use_balanced else None
    return {
        "LogisticRegression": _tune_classifier(
            LogisticRegression(class_weight=cw, max_iter=1000, random_state=RANDOM_STATE),
            {"C": [0.05, 0.1, 0.25, 0.5, 1.0]},
        ),
        "DecisionTree": _tune_classifier(
            DecisionTreeClassifier(class_weight=cw, random_state=RANDOM_STATE),
            {"max_depth": [2, 3, 4], "min_samples_leaf": [10, 15, 25]},
        ),
        "GradientBoosting": _tune_classifier(
            GradientBoostingClassifier(min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE),
            {"n_estimators": [40, 70], "learning_rate": [0.03, 0.06], "max_depth": [2, 3]},
        ),
        "GaussianNB": GaussianNB(),
        "KNN": _tune_classifier(
            KNeighborsClassifier(),
            {"n_neighbors": [5, 9, 15, 21], "weights": ["uniform", "distance"]},
        ),
    }


def _prep_fold(tr, te, feature_list):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr[feature_list]))
    X_te = sc.transform(imp.transform(te[feature_list]))
    return X_tr, X_te, tr[TARGET_COACH].to_numpy(), te[TARGET_COACH].to_numpy()


def benchmark_resampling_methods(coach_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    test_years = [y for y in sorted(coach_df["year"].unique()) if y >= first_test_year]
    methods = ["None", "ClassWeight", "RandomUndersampling", "RandomOversampling", "SMOTE"]

    records = []
    for method in methods:
        cw = "balanced" if method == "ClassWeight" else None
        suite = {
            "GradientBoosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE),
            "LogisticRegression": LogisticRegression(C=0.25, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE),
            "DecisionTree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight=cw, random_state=RANDOM_STATE),
            "GaussianNB": GaussianNB(),
            "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        }

        for m_name, est in suite.items():
            y_true_all, y_prob_all = [], []
            for ty in test_years:
                tr, te = coach_df[coach_df["year"] < ty], coach_df[coach_df["year"] == ty]
                X_tr, X_te, y_tr, y_te = _prep_fold(tr, te, feature_list)
                X_fit, y_fit = apply_resampling(X_tr, y_tr, method)
                clf = clone(est)
                clf.fit(X_fit, y_fit)
                y_true_all.extend(y_te.tolist())
                y_prob_all.extend(clf.predict_proba(X_te)[:, 1].tolist())

            m = compute_classification_metrics(y_true_all, y_prob_all, threshold=0.5)
            records.append({"resampling_method": method, "algorithm": m_name, **{k: m[k] for k in ["roc_auc", "pr_auc", "f1", "g_mean", "balanced_acc", "precision", "recall", "base_rate"]}})

    return pd.DataFrame(records).sort_values(["pr_auc", "g_mean"], ascending=False).reset_index(drop=True)


def _append_coach_fold(by_season, detailed, season, alg_name, detailed_name, m_train, m_test, y_te, p_te, tm_te, fit_ms, predict_ms):
    by_season.append({
        "season": int(season),
        "algorithm": alg_name,
        "train_roc_auc": m_train["roc_auc"],
        "roc_auc": m_test["roc_auc"],
        "overfit_gap_auc": m_train["roc_auc"] - m_test["roc_auc"],
        "train_pr_auc": m_train["pr_auc"],
        "pr_auc": m_test["pr_auc"],
        "brier": m_test["brier"],
        "f1": m_test["f1"],
        "g_mean": m_test["g_mean"],
        "balanced_acc": m_test["balanced_acc"],
        "precision": m_test["precision"],
        "recall": m_test["recall"],
        "fit_time_ms": fit_ms,
        "predict_time_ms": predict_ms,
    })
    for i in range(len(tm_te)):
        detailed.append({
            "year": int(season),
            "tmID": str(tm_te[i]),
            "algorithm": detailed_name,
            "actual_change": int(y_te[i]),
            "predicted_prob": float(p_te[i]),
        })


def walk_forward_coach_benchmark(coach_df, feature_list, resampling_method="RandomUndersampling", first_test_year=FIRST_TEST_YEAR):
    test_years = [y for y in sorted(coach_df["year"].unique()) if y >= first_test_year]
    models = get_coach_classifier_suite(use_balanced=(resampling_method == "ClassWeight"))
    final_test_year = max(test_years)

    by_season, detailed, best_hp_rows = [], [], []
    for ty in test_years:
        tr, te = coach_df[coach_df["year"] < ty], coach_df[coach_df["year"] == ty]
        X_tr, X_te, y_tr, y_te = _prep_fold(tr, te, feature_list)
        tm_te = te["tmID"].to_numpy()

        base_p_tr = np.full(len(y_tr), float(np.mean(y_tr)))
        base_p_te = np.full(len(y_te), float(np.mean(y_tr)))
        _append_coach_fold(
            by_season, detailed, ty, "BaseRateBaseline (Reference)", "BaseRateBaseline",
            compute_classification_metrics(y_tr, base_p_tr),
            compute_classification_metrics(y_te, base_p_te),
            y_te, base_p_te, tm_te, 0.0, 0.0,
        )

        X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)
        for m_name, estimator in models.items():
            clf = clone(estimator)
            t0 = time.perf_counter()
            clf.fit(X_fit, y_fit)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            if ty == final_test_year and hasattr(clf, "best_params_"):
                best_hp_rows.append(
                    format_best_hp_row(m_name, "cv_pr_auc", clf.best_score_, clf.best_params_, f"{int(tr['year'].min())}-{int(tr['year'].max())}", fit_ms / 1000.0)
                )

            tr_probs = clf.predict_proba(X_tr)[:, 1]
            t1 = time.perf_counter()
            te_probs = clf.predict_proba(X_te)[:, 1]
            predict_ms = (time.perf_counter() - t1) * 1000.0

            _append_coach_fold(
                by_season, detailed, ty, m_name, m_name,
                compute_classification_metrics(y_tr, tr_probs),
                compute_classification_metrics(y_te, te_probs),
                y_te, te_probs, tm_te, fit_ms, predict_ms,
            )

    season_df = pd.DataFrame(by_season)
    pred_df = pd.DataFrame(detailed)
    best_hp_df = pd.DataFrame(best_hp_rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True) if best_hp_rows else pd.DataFrame()

    summary_rows = []
    for alg_name in season_df["algorithm"].unique():
        sub_s = season_df[season_df["algorithm"] == alg_name]
        det_name = "BaseRateBaseline" if alg_name == "BaseRateBaseline (Reference)" else alg_name
        sub_p = pred_df[pred_df["algorithm"] == det_name]
        pooled = compute_classification_metrics(sub_p["actual_change"], sub_p["predicted_prob"], threshold=0.5)
        mean_train_auc = float(sub_s["train_roc_auc"].mean())
        summary_rows.append({
            "algorithm": alg_name,
            "pooled_roc_auc": pooled["roc_auc"],
            "pooled_pr_auc": pooled["pr_auc"],
            "pooled_brier": pooled["brier"],
            "mean_season_roc_auc": float(sub_s["roc_auc"].mean()),
            "mean_season_pr_auc": float(sub_s["pr_auc"].mean()),
            "mean_train_roc_auc": mean_train_auc,
            "overfit_gap_auc": mean_train_auc - pooled["roc_auc"],
            "f1": pooled["f1"],
            "g_mean": pooled["g_mean"],
            "balanced_acc": pooled["balanced_acc"],
            "precision": pooled["precision"],
            "recall": pooled["recall"],
            "specificity": pooled["specificity"],
            "mean_fit_time_ms": float(sub_s["fit_time_ms"].mean()),
            "mean_predict_time_ms": float(sub_s["predict_time_ms"].mean()),
        })

    return {
        "summary": pd.DataFrame(summary_rows).sort_values("pooled_pr_auc", ascending=False).reset_index(drop=True),
        "season_by_season": season_df,
        "predictions": pred_df,
        "best_hyperparams": best_hp_df,
    }


def evaluate_threshold_and_param_tuning(coach_df, feature_list, predictions_df, best_algorithm="GradientBoosting", resampling_method="RandomUndersampling", first_test_year=FIRST_TEST_YEAR):
    sub_p = predictions_df[predictions_df["algorithm"] == best_algorithm]
    thresh_rows = []
    for thr in np.linspace(0.20, 0.70, 11):
        m = compute_classification_metrics(sub_p["actual_change"], sub_p["predicted_prob"], threshold=float(thr))
        thresh_rows.append({"threshold": round(float(thr), 2), **{k: m[k] for k in ["f1", "g_mean", "balanced_acc", "precision", "recall", "specificity"]}})

    test_years = [y for y in sorted(coach_df["year"].unique()) if y >= first_test_year]
    cw = "balanced" if resampling_method == "ClassWeight" else None
    grids = {
        "GradientBoosting_lr": [0.01, 0.02, 0.04, 0.06, 0.10, 0.20],
        "LogReg_C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0],
        "DecisionTree_max_depth": [2, 3, 4, 5, 6],
        "KNN_neighbors": [3, 5, 9, 13, 19, 25],
    }

    param_rows = []
    for p_name, vals in grids.items():
        for val in vals:
            y_tr_all, p_tr_all, y_te_all, p_te_all = [], [], [], []
            for ty in test_years:
                tr, te = coach_df[coach_df["year"] < ty], coach_df[coach_df["year"] == ty]
                X_tr, X_te, y_tr, y_te = _prep_fold(tr, te, feature_list)
                X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)

                if p_name == "GradientBoosting_lr":
                    clf = GradientBoostingClassifier(n_estimators=50, learning_rate=val, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE)
                elif p_name == "LogReg_C":
                    clf = LogisticRegression(C=val, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
                elif p_name == "DecisionTree_max_depth":
                    clf = DecisionTreeClassifier(max_depth=val, min_samples_leaf=10, class_weight=cw, random_state=RANDOM_STATE)
                else:
                    clf = KNeighborsClassifier(n_neighbors=val, weights="uniform")

                clf.fit(X_fit, y_fit)
                p_tr_all.extend(clf.predict_proba(X_tr)[:, 1].tolist())
                y_tr_all.extend(y_tr.tolist())
                p_te_all.extend(clf.predict_proba(X_te)[:, 1].tolist())
                y_te_all.extend(y_te.tolist())

            m_tr = compute_classification_metrics(y_tr_all, p_tr_all)
            m_te = compute_classification_metrics(y_te_all, p_te_all)
            param_rows.append({
                "model_parameter": p_name,
                "param_value": str(val),
                "train_roc_auc": m_tr["roc_auc"],
                "test_roc_auc": m_te["roc_auc"],
                "train_pr_auc": m_tr["pr_auc"],
                "test_pr_auc": m_te["pr_auc"],
                "overfit_gap_auc": m_tr["roc_auc"] - m_te["roc_auc"],
                "test_g_mean": m_te["g_mean"],
            })

    thresh_df = pd.DataFrame(thresh_rows)
    return {
        "threshold_df": thresh_df,
        "best_threshold": float(thresh_df.loc[thresh_df["g_mean"].idxmax(), "threshold"]),
        "param_df": pd.DataFrame(param_rows),
    }


def evaluate_coach_time_windows(cleaned_datasets, feature_list, resampling_method="RandomUndersampling"):
    configs = [
        ("Expanding (1983+ Modern)", 1983, None),
        ("Expanding (1990+)", 1990, None),
        ("Expanding (1995+)", 1995, None),
        ("Rolling 7y (1983+)", 1983, 7),
        ("Rolling 10y (1983+)", 1983, 10),
        ("Rolling 15y (1983+)", 1983, 15),
    ]
    cw = "balanced" if resampling_method == "ClassWeight" else None
    probes = {
        "GradientBoosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(C=0.1, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight=cw, random_state=RANDOM_STATE),
        "GaussianNB": GaussianNB(),
    }

    records = []
    for setup_name, start_yr, roll_w in configs:
        df = build_coach_change_dataset(cleaned_datasets, start_year=start_yr, verbose=False)
        test_years = [y for y in sorted(df["year"].unique()) if y >= FIRST_TEST_YEAR]
        if len(test_years) < 5:
            continue

        # Run baseline once per window
        base_probs, base_y, train_counts = [], [], []
        base_season_pr = []
        for ty in test_years:
            tr = slice_temporal_window(df, ty, rolling_window=roll_w)
            te = df[df["year"] == ty]
            if len(tr) < 40:
                continue
            train_counts.append(len(tr))
            p_b = np.full(len(te), float(tr[TARGET_COACH].mean()))
            y_te = te[TARGET_COACH].to_numpy()
            base_probs.extend(p_b.tolist())
            base_y.extend(y_te.tolist())
            base_season_pr.append(compute_classification_metrics(y_te, p_b)["pr_auc"])

        base_pooled = compute_classification_metrics(base_y, base_probs)

        for m_name, est in probes.items():
            y_all, p_all, season_pr = [], [], []
            for ty in test_years:
                tr = slice_temporal_window(df, ty, rolling_window=roll_w)
                te = df[df["year"] == ty]
                if len(tr) < 40:
                    continue
                X_tr, X_te, y_tr, y_te = _prep_fold(tr, te, feature_list)
                X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)
                clf = clone(est)
                clf.fit(X_fit, y_fit)
                probs = clf.predict_proba(X_te)[:, 1]
                y_all.extend(y_te.tolist())
                p_all.extend(probs.tolist())
                season_pr.append(compute_classification_metrics(y_te, probs)["pr_auc"])

            pooled = compute_classification_metrics(y_all, p_all)
            from common import _safe_wilcoxon
            w_p = _safe_wilcoxon(np.asarray(season_pr) - np.asarray(base_season_pr), alternative="greater")
            records.append({
                "setup": setup_name,
                "start_year": start_yr,
                "rolling_window": "Expanding" if roll_w is None else f"{roll_w}y",
                "test_period": f"{min(test_years)}-{max(test_years)}",
                "n_test_seasons": len(test_years),
                "mean_train_rows": round(float(np.mean(train_counts)), 1),
                "algorithm": m_name,
                "pooled_pr_auc": pooled["pr_auc"],
                "baseline_pr_auc": base_pooled["pr_auc"],
                "pr_auc_gain": pooled["pr_auc"] - base_pooled["pr_auc"],
                "pooled_roc_auc": pooled["roc_auc"],
                "g_mean": pooled["g_mean"],
                "wilcoxon_p_value": w_p,
            })

    return pd.DataFrame(records).sort_values(["pr_auc_gain", "pooled_roc_auc"], ascending=False).reset_index(drop=True)
