import warnings
warnings.filterwarnings("ignore")
 
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, confusion_matrix,
    ConfusionMatrixDisplay,
)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, confusion_matrix,
    ConfusionMatrixDisplay,
)

#1.  LOAD DATA

def load_data(path: str = "StudentPerformanceFactors.csv") -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


#2.  PREPROCESSING

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode all features and drop rows with missing values.
 
    Encoding strategy
    -
    Ordinal (Low/Medium/High)  → 0/1/2
    Ordinal (distance)         → Near=0, Moderate=1, Far=2
    Binary (Yes/No)            → 1/0
    Nominal                    → one-hot (drop_first=False for interpretability)
    Numerical                  → left as-is
    """
    df = df.copy()
 
    # Ordinal: Low/Medium/High 
    lmh = {"Low": 0, "Medium": 1, "High": 2}
    for col in [
        "Parental_Involvement", "Access_to_Resources", "Motivation_Level",
        "Family_Income", "Teacher_Quality",
    ]:
        df[col] = df[col].map(lmh)
 
    # Ordinal: distance 
    df["Distance_from_Home"] = df["Distance_from_Home"].map(
        {"Near": 0, "Moderate": 1, "Far": 2}
    )
 
    # Binary 
    for col in ["Extracurricular_Activities", "Internet_Access", "Learning_Disabilities"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})
 
    # One-hot 
    df = pd.get_dummies(
        df,
        columns=["School_Type", "Peer_Influence", "Gender", "Parental_Education_Level"],
        drop_first=False,
    )
 
    # Drop rows with any NaN (e.g. Teacher_Quality blanks) 
    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df)} rows with missing values → {len(df):,} remain")
 
    return df


#3.  EXPLORATORY DATA ANALYSIS
 
def run_eda(df_raw: pd.DataFrame, df_enc: pd.DataFrame) -> None:
    """Generate and save EDA figures."""
 
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
    # Score distribution 
    ax = axes[0]
    ax.hist(df_enc["Exam_Score"], bins=30, color="#6B08C2", edgecolor="white", alpha=0.85, linewidth=0.5)
    ax.axvline(df_enc["Exam_Score"].mean(), color="#DC2626", linestyle="", linewidth=1.5, label=f"Mean = {df_enc['Exam_Score'].mean():.1f}")
    ax.axvline(df_enc["Exam_Score"].median(), color="#0A9C16", linestyle=":", linewidth=1.5, label=f"Median = {df_enc['Exam_Score'].median():.1f}")
    ax.set_xlabel("Exam Score")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Exam Scores", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
 
    # Correlation bar chart 
    num_cols = [
        "Hours_Studied", "Attendance", "Previous_Scores", "Sleep_Hours",
        "Tutoring_Sessions", "Physical_Activity", "Parental_Involvement",
        "Access_to_Resources", "Motivation_Level", "Family_Income", "Teacher_Quality",
    ]
    corrs = df_enc[num_cols + ["Exam_Score"]].corr()["Exam_Score"].drop("Exam_Score").sort_values()
    bar_colors = ["#840DCD" if v < 0 else "#159A08" for v in corrs]
    ax = axes[1]
    ax.barh(corrs.index, corrs.values, color=bar_colors, height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson Correlation with Exam Score")
    ax.set_title("Feature Correlations (Numerical Features)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
 
    plt.tight_layout()
    plt.savefig("fig1_eda.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: fig1_eda.png")


#4.  MODEL TRAINING  (REGRESSION)
 
def train_regression_models(X_train, X_test, y_train, y_test, X_all, y_all):
    """
    Train LR, DT, RF regressors and return fitted models + metrics dict.
    """
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42),
    }
 
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred  = model.predict(X_test)
        rmse  = np.sqrt(mean_squared_error(y_test, pred))
        mae   = mean_absolute_error(y_test, pred)
        cv    = cross_val_score(model, X_all, y_all, cv=5,
                                scoring="neg_root_mean_squared_error")
        metrics[name] = {"rmse": rmse, "mae": mae, "cv_mean": -cv.mean(), "cv_std": cv.std()}
        print(f"  [{name}]  RMSE={rmse:.3f}  MAE={mae:.3f}  " f"CV-RMSE={-cv.mean():.3f}±{cv.std():.3f}")
 
    return models, metrics

    #5.  MODEL TRAINING  (CLASSIFICATION)
 
BINS   = [54, 62, 69, 102]
LABELS = ["Low", "Medium", "High"]
 
def bin_scores(y: pd.Series) -> pd.Categorical:
    """Bin continuous Exam_Score into Low/Medium/High tiers."""
    return pd.cut(y, bins=BINS, labels=LABELS)
 
 
def train_classification_models(X_train, X_test, y_train, y_test, lr_model):
    """
    Train DT and RF classifiers; threshold LR predictions as a baseline.
    Returns fitted classifiers + metrics dict.
    """
    clfs = {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42),
    }
    metrics = {}
 
    #Thresholded LR baseline
    lr_pred_cat = pd.cut(lr_model.predict(X_test), bins=BINS, labels=LABELS)
    metrics["Linear Regression\n(thresholded)"] = {
        "acc": accuracy_score(y_test, lr_pred_cat),
        "f1": f1_score(y_test, lr_pred_cat, average="macro"),
    }
 
    for name, clf in clfs.items():

        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        metrics[name] = {
            "acc": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred, average="macro"),
        }
 
    for name, m in metrics.items():

        print(f"  [{name.replace(chr(10), ' ')}]  "
              f"Acc={m['acc']:.3f}  Macro-F1={m['f1']:.3f}")
 
    return clfs, metrics
 
#6.  FEATURE IMPORTANCE FIGURES
 
def plot_feature_importance(reg_models: dict, feature_names: list) -> None:

    top_n   = 12
    fi_dt   = pd.Series(reg_models["Decision Tree"].feature_importances_, index=feature_names).sort_values(ascending=False)
    fi_rf   = pd.Series(reg_models["Random Forest"].feature_importances_, index=feature_names).sort_values(ascending=False)
 
    top_feats = fi_rf.head(top_n).index.tolist()
    dt_vals   = fi_dt[top_feats].values
    rf_vals   = fi_rf[top_feats].values
 
    fig, ax = plt.subplots(figsize=(10, 5))
    x, w = np.arange(top_n), 0.35
    ax.bar(x - w/2, dt_vals, w, label="Decision Tree", color="#5F02A7", alpha=0.85)
    ax.bar(x + w/2, rf_vals, w, label="Random Forest", color="#088B27", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "\n") for f in top_feats], fontsize=8)
    ax.set_ylabel("Feature Importance")
    ax.set_title("Top 12 Feature Importances: Decision Tree vs. Random Forest", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("fig2_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: fig2_feature_importance.png")
 
    #Print top-10 ranking
    print("\nTop-10 features (Random Forest):")
    for i, (feat, imp) in enumerate(fi_rf.head(10).items(), 1):
        print(f"  {i:2d}. {feat:<35s} {imp:.4f}")


#7.  REGRESSION SCATTER + CONFUSION MATRIX
 
def plot_predictions(reg_models, clf_models, X_test, y_test, Xc_test, yc_test) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
 
    for ax, (name, col) in zip(axes[:2], [
        ("Random Forest", "#088B27"),
        ("Linear Regression", "#C00202"),
    ]):
        pred = reg_models[name].predict(X_test)
        ax.scatter(y_test, pred, alpha=0.25, s=12, color=col)
        mn, mx = y_test.min(), y_test.max()
        ax.plot([mn, mx], [mn, mx], "r", linewidth=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Exam Score")
        ax.set_ylabel("Predicted Exam Score")
        ax.set_title(f"{name}: Actual vs. Predicted", fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
 
    #Confusion matrix (RF classifier)
    ax = axes[2]
    cm = confusion_matrix(yc_test, clf_models["Random Forest"].predict(Xc_test), labels=LABELS)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=LABELS, yticklabels=LABELS, cbar=False, linewidths=0.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Random Forest Classifier\nConfusion Matrix", fontweight="bold")
 
    plt.tight_layout()
    plt.savefig("fig3_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: fig3_predictions.png")

#8.  MODEL COMPARISON BAR CHARTS
 
def plot_model_comparison(reg_metrics: dict, clf_metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.35
 
    #Regression
    ax = axes[0]
    names_r = list(reg_metrics.keys())
    x = np.arange(len(names_r))
    rmse_v = [reg_metrics[n]["rmse"] for n in names_r]
    mae_v  = [reg_metrics[n]["mae"]  for n in names_r]
    ax.bar(x - w/2, rmse_v, w, label="RMSE", color="#330AE7", alpha=0.85)
    ax.bar(x + w/2, mae_v,  w, label="MAE",  color="#E23822", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names_r], fontsize=9)
    ax.set_ylabel("Error (score points)")
    ax.set_title("Regression Error Metrics", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
 
    #Classification
    ax = axes[1]
    names_c = list(clf_metrics.keys())
    x = np.arange(len(names_c))
    acc_v = [clf_metrics[n]["acc"] for n in names_c]
    f1_v  = [clf_metrics[n]["f1"]  for n in names_c]
    ax.bar(x - w/2, acc_v, w, label="Accuracy", color="#16A34A", alpha=0.85)
    ax.bar(x + w/2, f1_v,  w, label="Macro F1", color="#7C3AED", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names_c], fontsize=8)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Classification Metrics", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
 
    plt.tight_layout()
    plt.savefig("fig4_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: fig4_model_comparison.png")

#9.  MAIN PIPELINE
 
def main():
    print("=" * 65)
    print("  Student Academic Performance Prediction")
    print("=" * 65)
 
    #Load & preprocess 
    df_raw = load_data("StudentPerformanceFactors.csv")
    df     = preprocess(df_raw)
 
    X = df.drop("Exam_Score", axis=1)
    y = df["Exam_Score"]
    feature_names = X.columns.tolist()
 
    #EDA 
    print("\n[EDA]")
    run_eda(df_raw, df)
 
    #Regression split #
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
 
    #Train regression models #
    print("\n[Regression Models]")
    reg_models, reg_metrics = train_regression_models(
        X_train, X_test, y_train, y_test, X, y
    )
 
    #Classification split (stratified) 
    y_cat = bin_scores(y)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
 
    #Train classification models #
    print("\n[Classification Models]")
    clf_models, clf_metrics = train_classification_models(
        Xc_train, Xc_test, yc_train, yc_test, reg_models["Linear Regression"]
    )
 
    #Feature importance 
    print("\n[Feature Importance]")
    plot_feature_importance(reg_models, feature_names)
 
    #Prediction/confusion matrix figures #
    print("\n[Generating Figures]")
    plot_predictions(reg_models, clf_models, X_test, y_test, Xc_test, yc_test)
    plot_model_comparison(reg_metrics, clf_metrics)
 
    #Summary table 
    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    print("\nRegression Results:")
    print(f"  {'Model':<22} {'RMSE':>6}  {'MAE':>6}  {'CV-RMSE':>10}")
    print("  " + "-" * 50)

    for name, m in reg_metrics.items():
        print(f"  {name:<22} {m['rmse']:>6.3f}  {m['mae']:>6.3f}  "f"{m['cv_mean']:>6.3f}±{m['cv_std']:.3f}")
 
    print("\nClassification Results:")
    print(f"  {'Model':<30} {'Acc':>6}  {'F1':>6}")
    print("  " + "-" * 46)

    for name, m in clf_metrics.items():
        print(f"  {name.replace(chr(10), ' '):<30} {m['acc']:>6.3f}  {m['f1']:>6.3f}")
 
    print("\nAll figures saved. Analysis complete.")
 
 
if __name__ == "__main__":
    main()
