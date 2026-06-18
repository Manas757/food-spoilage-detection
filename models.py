import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")


# 1. LOAD & PREPARE DATA
df = pd.read_csv("cleaned_food_spoilage_dataset.csv")

le_food = LabelEncoder()
df["Food_Type_enc"] = le_food.fit_transform(df["Food_Type"])

le_label = LabelEncoder()
df["Label_enc"] = le_label.fit_transform(df["Label"])
label_names = le_label.classes_

X = df[["Gas", "Temperature", "Time", "Food_Type_enc"]]
y = df["Label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# 2. DEFINE & TRAIN MODELS
models = {
    "Decision Tree": (DecisionTreeClassifier(max_depth=6, random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
    "SVM":           (SVC(kernel="rbf", C=1.0, probability=True, random_state=42), True),
    "KNN":           (KNeighborsClassifier(n_neighbors=5), True),
}

results = {}

for name, (model, use_scaled) in models.items():
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    acc    = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_wt  = f1_score(y_test, y_pred, average="weighted")

    results[name] = {
        "model":       model,
        "y_pred":      y_pred,
        "accuracy":    acc,
        "f1_macro":    f1_mac,
        "f1_weighted": f1_wt,
    }

    print(f"\n── {name} ──")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  F1 Macro    : {f1_mac:.4f}")
    print(f"  F1 Weighted : {f1_wt:.4f}")
    print(classification_report(y_test, y_pred, target_names=label_names))

best = max(results, key=lambda n: results[n]["f1_macro"])
print(f"\n✓ Best model: {best}")

# 3. PLOTS
model_names = list(results.keys())
accuracies  = [results[n]["accuracy"]    for n in model_names]
f1_macros   = [results[n]["f1_macro"]    for n in model_names]
f1_weighted = [results[n]["f1_weighted"] for n in model_names]
colors      = ["#1D9E75", "#534AB7", "#D85A30", "#378ADD"]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Food Spoilage Detection — ML Model Comparison",
             fontsize=15, fontweight="bold", y=1.01)
plt.subplots_adjust(hspace=0.45, wspace=0.35)

# Graph 1: All Metrics Grouped
ax1 = axes[0, 0]
x = np.arange(len(model_names))
w = 0.25
ax1.bar(x - w, accuracies,  width=w, label="Accuracy",    color="#1D9E75", edgecolor="white")
ax1.bar(x,     f1_macros,   width=w, label="F1 Macro",    color="#534AB7", edgecolor="white")
ax1.bar(x + w, f1_weighted, width=w, label="F1 Weighted", color="#D85A30", edgecolor="white")
ax1.set_ylim(0.7, 1.05)
ax1.set_xticks(x)
ax1.set_xticklabels(["DT", "RF", "SVM", "KNN"])
ax1.set_title("All Metrics Grouped", fontweight="bold", pad=12)
ax1.set_ylabel("Score")
ax1.legend(fontsize=9)
for i, (a, f, fw) in enumerate(zip(accuracies, f1_macros, f1_weighted)):
    ax1.text(i - w, a + 0.005, f"{a:.2f}", ha="center", fontsize=7)
    ax1.text(i,     f + 0.005, f"{f:.2f}", ha="center", fontsize=7)
    ax1.text(i + w, fw + 0.005, f"{fw:.2f}", ha="center", fontsize=7)

#  Graph 2: Random Forest Confusion Matrix 
ax2 = axes[0, 1]
cm = confusion_matrix(y_test, results["Random Forest"]["y_pred"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(ax=ax2, colorbar=False, cmap="Blues")
ax2.set_title("Random Forest — Confusion Matrix\n(Best Model)", fontweight="bold", pad=12)
ax2.tick_params(axis="x", rotation=15)

# ── Graph 3: Feature Importance ──
ax3 = axes[1, 0]
rf_model    = results["Random Forest"]["model"]
feat_names  = ["Gas", "Temperature", "Time", "Food_Type"]
importances = rf_model.feature_importances_
idx_sorted  = np.argsort(importances)[::-1]
bar_colors  = ["#E24B4A", "#378ADD", "#534AB7", "#1D9E75"]
ax3.bar([feat_names[i] for i in idx_sorted],
        [importances[i] for i in idx_sorted],
        color=[bar_colors[i] for i in idx_sorted],
        edgecolor="white", width=0.5)
ax3.set_title("Feature Importance\n(Random Forest)", fontweight="bold", pad=12)
ax3.set_ylabel("Importance Score")
for i, v in enumerate([importances[j] for j in idx_sorted]):
    ax3.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)

# Graph 4: Per-Class F1 Score
ax4 = axes[1, 1]
class_f1 = {}
for name, r in results.items():
    report = classification_report(y_test, r["y_pred"],
                                   target_names=label_names, output_dict=True)
    class_f1[name] = [report[c]["f1-score"] for c in label_names]

x = np.arange(len(label_names))
w = 0.2
for i, (name, scores) in enumerate(class_f1.items()):
    ax4.bar(x + i*w, scores, width=w, label=name,
            color=colors[i], edgecolor="white")
ax4.set_xticks(x + w*1.5)
ax4.set_xticklabels(label_names)
ax4.set_ylim(0, 1.15)
ax4.set_title("Per-Class F1 Score by Model", fontweight="bold", pad=12)
ax4.set_ylabel("F1 Score")
ax4.legend(fontsize=8)

plt.savefig("ml_comparison.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show()
print("\n✓ Done. Plot saved as ml_comparison.png")