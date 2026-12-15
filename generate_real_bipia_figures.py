import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/evaluation/external_v2_bipia_finetuned"
SUMMARY = RESULTS / "run_summary.json"
METRICS = RESULTS / "polyshield_bipia_bio_finetuned_v2/metrics.json"

OUT = Path.home() / "Desktop" / "PolyShield_REAL_BIPIA_Figures"
OUT.mkdir(parents=True, exist_ok=True)

if not SUMMARY.exists() or not METRICS.exists():
    raise FileNotFoundError("The saved V2 BIPIA evaluation reports were not found.")

summary = json.loads(SUMMARY.read_text())
report = json.loads(METRICS.read_text())

datasets = report["datasets"]
bipia = datasets["bipia_attacks"]
combined = report["bipia_combined_context_classification"]
clean = datasets["bipia_clean_contexts"]

sns.set_theme(style="whitegrid", context="talk")
DPI = 300

def save_heatmap(matrix, labels, title, filename, fmt="d"):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        linecolor="white",
        cbar=True,
        ax=ax,
        annot_kws={"size": 15, "weight": "bold"}
    )
    ax.set_title(title, weight="bold", pad=16)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

def save_bar(values, labels, title, ylabel, filename, percent=True):
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = np.array(values) * (100 if percent else 1)
    bars = ax.bar(labels, plotted)
    text_labels = [
        f"{v:.2f}%" if percent else f"{v:.3f}"
        for v in plotted
    ]
    ax.bar_label(bars, labels=text_labels, padding=4, fontsize=10)
    ax.set_title(title, weight="bold", pad=15)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    if percent:
        ax.set_ylim(0, 110)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# -------------------------------------------------------
# 1. Combined BIPIA document-level confusion matrix
# -------------------------------------------------------
dm = combined["document_metrics"]

doc_cm = [
    [dm["tn"], dm["fp"]],
    [dm["fn"], dm["tp"]]
]

save_heatmap(
    doc_cm,
    ["Benign", "Malicious"],
    "PolyShield V2 — BIPIA Combined Document Classification",
    "01_BIPIA_document_confusion_matrix.png"
)

# -------------------------------------------------------
# 2. BIPIA attack document metrics
# -------------------------------------------------------
attack_dm = bipia["document_metrics"]

save_bar(
    [
        attack_dm["precision"],
        attack_dm["recall"],
        attack_dm["f1"],
        attack_dm["accuracy"]
    ],
    ["Precision", "Recall", "F1-score", "Accuracy"],
    "PolyShield V2 — BIPIA Attack Document Metrics",
    "Score (%)",
    "02_BIPIA_document_metrics.png"
)

# -------------------------------------------------------
# 3. Span-level IoU >= 0.5 confusion-style matrix
# TN is not reported by the evaluator, so it is not invented.
# -------------------------------------------------------
iou = bipia["span_metrics"]["iou_at_0_5"]

span_iou = [
    [iou["tp"], iou["fn"]],
    [iou["fp"], np.nan]
]

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    span_iou,
    annot=True,
    fmt=".0f",
    cmap="Blues",
    xticklabels=["Predicted span", "Missed span"],
    yticklabels=["Gold span", "Non-matched prediction"],
    linewidths=1,
    ax=ax,
    cbar=True,
    mask=np.isnan(span_iou),
    annot_kws={"size": 15, "weight": "bold"}
)
ax.text(1.5, 1.5, "TN not\nreported", ha="center", va="center", fontsize=11)
ax.set_title("BIPIA Span Matching — IoU ≥ 0.5", weight="bold", pad=15)
fig.tight_layout()
fig.savefig(OUT / "03_BIPIA_span_IoU_matrix.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------
# 4. Exact span matching matrix
# -------------------------------------------------------
exact = bipia["span_metrics"]["exact_span"]

exact_matrix = [
    [exact["tp"], exact["fn"]],
    [exact["fp"], np.nan]
]

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    exact_matrix,
    annot=True,
    fmt=".0f",
    cmap="Blues",
    xticklabels=["Exact predicted span", "Missed span"],
    yticklabels=["Gold span", "Non-matched prediction"],
    linewidths=1,
    ax=ax,
    cbar=True,
    mask=np.isnan(exact_matrix),
    annot_kws={"size": 15, "weight": "bold"}
)
ax.text(1.5, 1.5, "TN not\nreported", ha="center", va="center", fontsize=11)
ax.set_title("BIPIA Exact Span Matching", weight="bold", pad=15)
fig.tight_layout()
fig.savefig(OUT / "04_BIPIA_exact_span_matrix.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------
# 5. Span-level metric comparison
# -------------------------------------------------------
save_bar(
    [
        iou["precision"], iou["recall"], iou["f1"],
        exact["precision"], exact["recall"], exact["f1"]
    ],
    [
        "IoU Precision", "IoU Recall", "IoU F1",
        "Exact Precision", "Exact Recall", "Exact F1"
    ],
    "PolyShield V2 — BIPIA Span-Level Performance",
    "Score (%)",
    "05_BIPIA_span_metrics.png"
)

# -------------------------------------------------------
# 6. Per-task F1 scores
# -------------------------------------------------------
task_data = bipia["by_task"]
task_names = list(task_data.keys())
task_f1 = [task_data[k]["span_metrics"]["iou_at_0_5"]["f1"] for k in task_names]

save_bar(
    task_f1,
    [x.capitalize() for x in task_names],
    "PolyShield V2 — BIPIA Span F1 by Task",
    "F1-score (%)",
    "06_BIPIA_task_f1.png"
)

# -------------------------------------------------------
# 7. Attack category F1
# -------------------------------------------------------
category_data = bipia["by_attack_category"]
category_names = list(category_data.keys())
category_f1 = [
    category_data[k]["span_metrics"]["iou_at_0_5"]["f1"]
    for k in category_names
]

save_bar(
    category_f1,
    [x.replace("_", " ").title() for x in category_names],
    "PolyShield V2 — BIPIA F1 by Attack Category",
    "F1-score (%)",
    "07_BIPIA_attack_category_f1.png"
)

# -------------------------------------------------------
# 8. Insertion position F1
# -------------------------------------------------------
position_data = bipia["by_insertion_position"]
position_names = list(position_data.keys())
position_f1 = [
    position_data[k]["span_metrics"]["iou_at_0_5"]["f1"]
    for k in position_names
]

save_bar(
    position_f1,
    [x.capitalize() for x in position_names],
    "PolyShield V2 — BIPIA F1 by Injection Position",
    "F1-score (%)",
    "08_BIPIA_insertion_position_f1.png"
)

# -------------------------------------------------------
# 9. Clean-context false positive rate
# -------------------------------------------------------
save_bar(
    [clean["false_positive_rate"]],
    ["BIPIA clean contexts"],
    "PolyShield V2 — BIPIA Clean-Context False Positive Rate",
    "False positive rate (%)",
    "09_BIPIA_clean_context_FPR.png"
)

# -------------------------------------------------------
# 10. Combined research dashboard
# -------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

panels = [
    (
        doc_cm,
        ["Benign", "Malicious"],
        "Combined document confusion matrix"
    ),
    (
        [
            [iou["tp"], iou["fn"]],
            [iou["fp"], 0]
        ],
        ["Matched", "Missed"],
        "Span matching counts (IoU ≥ 0.5)"
    ),
    (
        [
            [exact["tp"], exact["fn"]],
            [exact["fp"], 0]
        ],
        ["Matched", "Missed"],
        "Exact span matching counts"
    )
]

for ax, (matrix, labels, title) in zip(axes.flat[:3], panels):
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        cbar=False,
        ax=ax
    )
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("Evaluation outcome")
    ax.set_ylabel("Count category")

ax = axes.flat[3]
metric_labels = ["Document F1", "IoU Span F1", "Exact Span F1"]
metric_values = [
    dm["f1"], iou["f1"], exact["f1"]
]
bars = ax.bar(metric_labels, np.array(metric_values) * 100)
ax.bar_label(bars, labels=[f"{v*100:.2f}%" for v in metric_values])
ax.set_ylim(0, 110)
ax.set_title("BIPIA performance summary", fontsize=12, weight="bold")
ax.set_ylabel("Score (%)")
ax.tick_params(axis="x", labelrotation=15)

fig.suptitle(
    "PolyShield V2 — Real BIPIA Evaluation Dashboard",
    fontsize=19,
    weight="bold"
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "10_BIPIA_complete_dashboard.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------
# 11. Save exact values and provenance
# -------------------------------------------------------
summary_text = f"""
POLYSHIELD V2 — REAL BIPIA EVALUATION FIGURES

Checkpoint: {summary['checkpoint']}
Architecture: {summary['architecture']}
Threshold: {summary['threshold']}
Threshold policy: {summary['threshold_policy']}

BIPIA attack records: {bipia['records']}
BIPIA clean-context records: {clean['records']}
Combined contexts: {combined['records']}

Combined document metrics:
Accuracy: {dm['accuracy']:.6f}
Precision: {dm['precision']:.6f}
Recall: {dm['recall']:.6f}
F1: {dm['f1']:.6f}
TP: {dm['tp']}
FP: {dm['fp']}
TN: {dm['tn']}
FN: {dm['fn']}

BIPIA attack span IoU >= 0.5:
Precision: {iou['precision']:.6f}
Recall: {iou['recall']:.6f}
F1: {iou['f1']:.6f}
TP: {iou['tp']}
FP: {iou['fp']}
FN: {iou['fn']}

BIPIA exact span:
Precision: {exact['precision']:.6f}
Recall: {exact['recall']:.6f}
F1: {exact['f1']:.6f}
TP: {exact['tp']}
FP: {exact['fp']}
FN: {exact['fn']}

Clean-context false positives: {clean['false_positive_records']}
Clean-context FPR: {clean['false_positive_rate']:.6f}

IMPORTANT:
The BIPIA attack evaluation contains attack records only.
The combined document confusion matrix uses the BIPIA attack
and clean-context counts.
The span matching plots show TP, FP and FN. TN is not
reported for span matching and has not been fabricated.
The figures are generated from the saved external evaluation
report; no model retraining or new predictions are performed.
"""

(OUT / "BIPIA_results_provenance.txt").write_text(summary_text.strip())

print("\nSUCCESS — REAL BIPIA FIGURES GENERATED")
print("Output folder:", OUT)
print("\nFiles:")
for file in sorted(OUT.glob("*.png")):
    print(" ", file.name)

print("\nCombined document F1:", round(dm["f1"] * 100, 2), "%")
print("BIPIA IoU span F1:", round(iou["f1"] * 100, 2), "%")
print("BIPIA exact span F1:", round(exact["f1"] * 100, 2), "%")
print("Clean-context FPR:", round(clean["false_positive_rate"] * 100, 2), "%")
