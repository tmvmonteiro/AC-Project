import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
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
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from task2.features import TARGET_COACH, build_coach_change_dataset


RANDOM_STATE = 42
FIRST_TEST_YEAR = 2000


def apply_smote(X, y, k_neighbors=5, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_needed = len(neg_idx) - len(pos_idx)

    if n_needed <= 0 or len(pos_idx) < 2:
        return X, y

    k = min(k_neighbors + 1, len(pos_idx))
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X[pos_idx])
    _, indices = nn.kneighbors(X[pos_idx])

    synth = []
    for _ in range(n_needed):
        pick = int(rng.integers(0, len(pos_idx)))
        nbrs = indices[pick][1:]
        nbr = int(nbrs[int(rng.integers(0, len(nbrs)))])
        lam = float(rng.random())
        diff = X[pos_idx[nbr]] - X[pos_idx[pick]]
        synth.append(X[pos_idx[pick]] + lam * diff)

    X_res = np.vstack([X, np.asarray(synth)])
    y_res = np.concatenate([y, np.ones(n_needed, dtype=int)])
    return X_res, y_res


def apply_resampling(X, y, method, seed=RANDOM_STATE):
    if method == "None" or method == "ClassWeight":
        return X, y

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    if method == "RandomUndersampling":
        n_keep = min(len(pos_idx), len(neg_idx))
        neg_sampled = rng.choice(neg_idx, size=n_keep, replace=False)
        keep_idx = np.sort(np.concatenate([pos_idx, neg_sampled]))
        return X[keep_idx], y[keep_idx]

    if method == "RandomOversampling":
        n_needed = len(neg_idx) - len(pos_idx)
        if n_needed <= 0:
            return X, y
        extra = rng.choice(pos_idx, size=n_needed, replace=True)
        X_out = np.vstack([X, X[extra]])
        y_out = np.concatenate([y, y[extra]])
        perm = rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]

    if method == "SMOTE":
        X_out, y_out = apply_smote(X, y, k_neighbors=5, seed=seed)
        perm = rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]

    return X, y


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()

    y_pred = []
    for p in y_prob_arr:
        if p >= threshold:
            y_pred.append(1)
        else:
            y_pred.append(0)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if len(np.unique(y_true_arr)) > 1:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    brier = float(brier_score_loss(y_true_arr, np.clip(y_prob_arr, 0.0, 1.0)))

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    if (tp + fn) > 0:
        sensitivity = float(tp / (tp + fn))
    else:
        sensitivity = 0.0

    if (tn + fp) > 0:
        specificity = float(tn / (tn + fp))
    else:
        specificity = 0.0

    g_mean = float(np.sqrt(sensitivity * specificity))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "g_mean": g_mean,
        "balanced_acc": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "specificity": specificity,
        "base_rate": float(np.mean(y_true_arr)),
    }


def _tune_classifier(estimator, param_grid):
    # StratifiedKFold runs strictly inside the pre-test training set (year < ty)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="average_precision",
    )


def get_coach_classifier_suite(use_balanced=True):
    if use_balanced:
        cw = "balanced"
    else:
        cw = None

    logreg = _tune_classifier(
        LogisticRegression(class_weight=cw, max_iter=1000, random_state=RANDOM_STATE),
        {"C": [0.05, 0.1, 0.25, 0.5, 1.0]},
    )
    dt = _tune_classifier(
        DecisionTreeClassifier(class_weight=cw, random_state=RANDOM_STATE),
        {"max_depth": [2, 3, 4], "min_samples_leaf": [10, 15, 25]},
    )
    gb = _tune_classifier(
        GradientBoostingClassifier(min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE),
        {"n_estimators": [40, 70], "learning_rate": [0.03, 0.06], "max_depth": [2, 3]},
    )
    nb = GaussianNB()
    knn = _tune_classifier(
        KNeighborsClassifier(),
        {"n_neighbors": [5, 9, 15, 21], "weights": ["uniform", "distance"]},
    )

    return {
        "LogisticRegression": logreg,
        "GaussianNB": nb,
        "KNN": knn,
        "DecisionTree": dt,
        "GradientBoosting": gb,
    }


def _get_resampling_probes(use_balanced=False):
    if use_balanced:
        cw = "balanced"
    else:
        cw = None
    return {
        "GradientBoosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(C=0.25, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight=cw, random_state=RANDOM_STATE),
        "GaussianNB": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
    }


def benchmark_resampling_methods(coach_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    years = sorted(coach_df["year"].unique())
    test_years = []
    for y in years:
        if y >= first_test_year:
            test_years.append(y)

    methods = ["None", "ClassWeight", "RandomUndersampling", "RandomOversampling", "SMOTE"]
    probe_models = ["GradientBoosting", "LogisticRegression", "DecisionTree", "GaussianNB", "KNN"]

    records = []
    for method in methods:
        if method == "ClassWeight":
            suite = _get_resampling_probes(use_balanced=True)
        else:
            suite = _get_resampling_probes(use_balanced=False)

        for m_name in probe_models:
            y_true_all = []
            y_prob_all = []

            for ty in test_years:
                tr = coach_df[coach_df["year"] < ty]
                te = coach_df[coach_df["year"] == ty]

                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(tr[feature_list]))
                X_te = sc.transform(imp.transform(te[feature_list]))
                y_tr = tr[TARGET_COACH].to_numpy()

                clf = clone(suite[m_name])
                X_fit, y_fit = apply_resampling(X_tr, y_tr, method)
                clf.fit(X_fit, y_fit)
                probs = clf.predict_proba(X_te)[:, 1]

                y_true_all.extend(te[TARGET_COACH].tolist())
                y_prob_all.extend(probs.tolist())

            metrics = compute_classification_metrics(y_true_all, y_prob_all, threshold=0.5)
            records.append({
                "resampling_method": method,
                "algorithm": m_name,
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "f1": metrics["f1"],
                "g_mean": metrics["g_mean"],
                "balanced_acc": metrics["balanced_acc"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "base_rate": metrics["base_rate"],
            })

    res_df = pd.DataFrame(records).sort_values(["pr_auc", "g_mean"], ascending=False).reset_index(drop=True)
    return res_df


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
    years = sorted(coach_df["year"].unique())
    test_years = []
    for y in years:
        if y >= first_test_year:
            test_years.append(y)

    if resampling_method == "ClassWeight":
        models = get_coach_classifier_suite(use_balanced=True)
    else:
        models = get_coach_classifier_suite(use_balanced=False)

    by_season = []
    detailed = []
    best_hp_rows = []
    final_test_year = max(test_years)

    for ty in test_years:
        tr = coach_df[coach_df["year"] < ty]
        te = coach_df[coach_df["year"] == ty]

        y_tr = tr[TARGET_COACH].to_numpy()
        y_te = te[TARGET_COACH].to_numpy()
        tm_te = te["tmID"].to_numpy()

        # Baseline: Historical base rate of coaching changes
        base_prob_tr = np.full(len(y_tr), float(np.mean(y_tr)))
        base_prob_te = np.full(len(y_te), float(np.mean(y_tr)))
        bm_tr = compute_classification_metrics(y_tr, base_prob_tr, threshold=0.5)
        bm_te = compute_classification_metrics(y_te, base_prob_te, threshold=0.5)
        _append_coach_fold(by_season, detailed, ty, "BaseRateBaseline (Reference)", "BaseRateBaseline", bm_tr, bm_te, y_te, base_prob_te, tm_te, 0.0, 0.0)

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(tr[feature_list]))
        X_te = sc.transform(imp.transform(te[feature_list]))
        X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)

        for m_name, estimator in models.items():
            clf = clone(estimator)
            t0 = time.perf_counter()
            clf.fit(X_fit, y_fit)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            if ty == final_test_year and hasattr(clf, "best_params_"):
                best_hp_rows.append({
                    "algorithm": m_name,
                    "cv_pr_auc": float(clf.best_score_),
                    "best_params_json": json.dumps(clf.best_params_),
                    "tuning_window": f"{int(tr['year'].min())}-{int(tr['year'].max())}",
                    "search_time_s": fit_ms / 1000.0,
                })

            tr_probs = clf.predict_proba(X_tr)[:, 1]
            t1 = time.perf_counter()
            te_probs = clf.predict_proba(X_te)[:, 1]
            predict_ms = (time.perf_counter() - t1) * 1000.0

            m_tr = compute_classification_metrics(y_tr, tr_probs, threshold=0.5)
            m_te = compute_classification_metrics(y_te, te_probs, threshold=0.5)
            _append_coach_fold(by_season, detailed, ty, m_name, m_name, m_tr, m_te, y_te, te_probs, tm_te, fit_ms, predict_ms)

    season_df = pd.DataFrame(by_season)
    pred_df = pd.DataFrame(detailed)
    if best_hp_rows:
        best_hp_df = pd.DataFrame(best_hp_rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    else:
        best_hp_df = pd.DataFrame()

    # Pooled out-of-sample ROC-AUC / PR-AUC across all test seasons gives stable minority class counts
    summary_rows = []
    for alg_name in season_df["algorithm"].unique():
        sub_s = season_df[season_df["algorithm"] == alg_name]
        det_name = alg_name
        if alg_name == "BaseRateBaseline (Reference)":
            det_name = "BaseRateBaseline"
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

    summary_df = pd.DataFrame(summary_rows).sort_values("pooled_pr_auc", ascending=False).reset_index(drop=True)
    return {
        "summary": summary_df,
        "season_by_season": season_df,
        "predictions": pred_df,
        "best_hyperparams": best_hp_df,
    }


def evaluate_threshold_and_param_tuning(
    coach_df,
    feature_list,
    predictions_df,
    best_algorithm="GradientBoosting",
    resampling_method="RandomUndersampling",
    first_test_year=FIRST_TEST_YEAR,
):
    # 1. Decision threshold sensitivity on imbalanced class probabilities
    sub_p = predictions_df[predictions_df["algorithm"] == best_algorithm]
    thresh_rows = []
    for thr in np.linspace(0.20, 0.70, 11):
        m = compute_classification_metrics(sub_p["actual_change"], sub_p["predicted_prob"], threshold=float(thr))
        thresh_rows.append({
            "threshold": round(float(thr), 2),
            "f1": m["f1"],
            "g_mean": m["g_mean"],
            "balanced_acc": m["balanced_acc"],
            "precision": m["precision"],
            "recall": m["recall"],
            "specificity": m["specificity"],
        })

    # 2. Hyperparameter sensitivity across 6 core classifier families
    years = sorted(coach_df["year"].unique())
    test_years = []
    for y in years:
        if y >= first_test_year:
            test_years.append(y)

    grids = {
        "GradientBoosting_lr": [0.01, 0.02, 0.04, 0.06, 0.10, 0.20],
        "LogReg_C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0],
        "DecisionTree_max_depth": [2, 3, 4, 5, 6],
        "KNN_neighbors": [3, 5, 9, 13, 19, 25],
    }

    param_rows = []
    for param_name, values in grids.items():
        for val in values:
            y_tr_all, p_tr_all = [], []
            y_te_all, p_te_all = [], []

            for ty in test_years:
                tr = coach_df[coach_df["year"] < ty]
                te = coach_df[coach_df["year"] == ty]
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(tr[feature_list]))
                X_te = sc.transform(imp.transform(te[feature_list]))
                y_tr = tr[TARGET_COACH].to_numpy()
                X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)

                if resampling_method == "ClassWeight":
                    cw = "balanced"
                else:
                    cw = None

                if param_name == "GradientBoosting_lr":
                    clf = GradientBoostingClassifier(
                        n_estimators=50, learning_rate=val, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE
                    )
                elif param_name == "LogReg_C":
                    clf = LogisticRegression(C=val, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
                elif param_name == "DecisionTree_max_depth":
                    clf = DecisionTreeClassifier(
                        max_depth=val, min_samples_leaf=10, class_weight=cw, random_state=RANDOM_STATE
                    )
                elif param_name == "KNN_neighbors":
                    clf = KNeighborsClassifier(n_neighbors=val, weights="uniform")
                else:
                    continue

                clf.fit(X_fit, y_fit)
                p_tr_all.extend(clf.predict_proba(X_tr)[:, 1].tolist())
                y_tr_all.extend(y_tr.tolist())
                p_te_all.extend(clf.predict_proba(X_te)[:, 1].tolist())
                y_te_all.extend(te[TARGET_COACH].tolist())

            m_tr = compute_classification_metrics(y_tr_all, p_tr_all, threshold=0.5)
            m_te = compute_classification_metrics(y_te_all, p_te_all, threshold=0.5)
            param_rows.append({
                "model_parameter": param_name,
                "param_value": str(val),
                "train_roc_auc": m_tr["roc_auc"],
                "test_roc_auc": m_te["roc_auc"],
                "train_pr_auc": m_tr["pr_auc"],
                "test_pr_auc": m_te["pr_auc"],
                "overfit_gap_auc": m_tr["roc_auc"] - m_te["roc_auc"],
                "test_g_mean": m_te["g_mean"],
            })

    thresh_df = pd.DataFrame(thresh_rows)
    best_idx = thresh_df["g_mean"].idxmax()
    best_threshold = float(thresh_df.loc[best_idx, "threshold"])

    return {
        "threshold_df": thresh_df,
        "best_threshold": best_threshold,
        "param_df": pd.DataFrame(param_rows),
    }


def _get_coach_time_window_configs():
    return [
        {"name": "Exp 1983+ (2000-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 2000},
        {"name": "Exp 1990+ (2000-09)", "start_year": 1990, "rolling_window": None, "min_test_year": 2000},
        {"name": "Exp 1983+ (2002-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 2002},
        {"name": "Exp 1995+ (2002-09)", "start_year": 1995, "rolling_window": None, "min_test_year": 2002},
        {"name": "Roll 7y (2002-09)", "start_year": 1983, "rolling_window": 7, "min_test_year": 2002},
        {"name": "Roll 10y (2002-09)", "start_year": 1983, "rolling_window": 10, "min_test_year": 2002},
        {"name": "Roll 15y (2002-09)", "start_year": 1983, "rolling_window": 15, "min_test_year": 2002},
    ]


def _slice_coach_window(coach_df, test_year, rolling_window):
    tr_df = coach_df[coach_df["year"] < test_year]
    if rolling_window is not None:
        recent_years = sorted(tr_df["year"].unique())[-rolling_window:]
        tr_df = tr_df[tr_df["year"].isin(recent_years)]
    return tr_df


def evaluate_coach_time_windows(cleaned_datasets, feature_list, resampling_method="RandomUndersampling"):
    configs = _get_coach_time_window_configs()
    if resampling_method == "ClassWeight":
        cw = "balanced"
    else:
        cw = None

    gb_est = GradientBoostingClassifier(
        n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE
    )
    dt_est = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=15, class_weight=cw, random_state=RANDOM_STATE
    )
    lr_est = LogisticRegression(C=0.25, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
    models = {
        "GradientBoosting": gb_est,
        "DecisionTree": dt_est,
        "LogisticRegression": lr_est,
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "GaussianNB": GaussianNB(),
    }

    records = []
    for cfg in configs:
        coach_df = build_coach_change_dataset(cleaned_datasets, start_year=cfg["start_year"], verbose=False)
        all_years = sorted(coach_df["year"].unique())
        test_years = []
        for yr in all_years:
            if yr >= cfg["min_test_year"]:
                test_years.append(yr)

        test_period = f"{int(min(test_years))}-{int(max(test_years))}"
        train_counts = []
        base_true_all = []
        base_prob_all = []
        base_season_pr = []

        for ty in test_years:
            tr_df = _slice_coach_window(coach_df, ty, cfg["rolling_window"])
            te_df = coach_df[coach_df["year"] == ty]
            train_counts.append(len(tr_df))

            y_te = te_df[TARGET_COACH].to_numpy()
            b_probs = np.full(len(y_te), float(tr_df[TARGET_COACH].mean()))
            base_true_all.extend(y_te.tolist())
            base_prob_all.extend(b_probs.tolist())
            base_m = compute_classification_metrics(y_te, b_probs, threshold=0.5)
            base_season_pr.append(base_m["pr_auc"])

        mean_train_rows = float(np.mean(train_counts))
        base_pooled = compute_classification_metrics(base_true_all, base_prob_all, threshold=0.5)

        for m_name, estimator in models.items():
            alg_true_all = []
            alg_prob_all = []
            alg_season_pr = []

            for ty in test_years:
                tr_df = _slice_coach_window(coach_df, ty, cfg["rolling_window"])
                te_df = coach_df[coach_df["year"] == ty]

                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(tr_df[feature_list]))
                X_te = sc.transform(imp.transform(te_df[feature_list]))
                y_tr = tr_df[TARGET_COACH].to_numpy()
                y_te = te_df[TARGET_COACH].to_numpy()

                X_fit, y_fit = apply_resampling(X_tr, y_tr, resampling_method)
                clf = clone(estimator)
                clf.fit(X_fit, y_fit)
                probs = clf.predict_proba(X_te)[:, 1]

                alg_true_all.extend(y_te.tolist())
                alg_prob_all.extend(probs.tolist())
                m_te = compute_classification_metrics(y_te, probs, threshold=0.5)
                alg_season_pr.append(m_te["pr_auc"])

            pooled_m = compute_classification_metrics(alg_true_all, alg_prob_all, threshold=0.5)
            diff_pr = np.asarray(alg_season_pr) - np.asarray(base_season_pr)
            try:
                _, w_p = stats.wilcoxon(diff_pr, alternative="greater")
            except Exception:
                w_p = np.nan
            if np.isfinite(w_p):
                w_out = float(w_p)
            else:
                w_out = np.nan

            records.append({
                "setup": cfg["name"],
                "start_year": cfg["start_year"],
                "rolling_window": str(cfg["rolling_window"]),
                "test_period": test_period,
                "n_test_seasons": len(test_years),
                "mean_train_rows": mean_train_rows,
                "algorithm": m_name,
                "pooled_pr_auc": pooled_m["pr_auc"],
                "baseline_pr_auc": base_pooled["pr_auc"],
                "pr_auc_gain": pooled_m["pr_auc"] - base_pooled["pr_auc"],
                "pooled_roc_auc": pooled_m["roc_auc"],
                "g_mean": pooled_m["g_mean"],
                "wilcoxon_p_value": w_out,
            })

    return pd.DataFrame(records)
