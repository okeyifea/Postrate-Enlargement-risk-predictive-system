from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.json"
DATASET_PATH = ROOT / "data" / "real_dataset.csv"
REPORT_JSON_PATH = ROOT / "evaluation_report.json"
REPORT_MD_PATH = ROOT / "evaluation_report.md"

ENGINEERED_FEATURE_ORDER = [
    "age",
    "psaLevel",
    "ipssScore",
    "bmi",
    "nocturia",
    "frequency",
    "streamStrength",
    "familyHistory",
    "diabetes",
    "symptomBurden",
    "metabolicLoad",
    "ageIpssInteraction",
    "psaStreamInteraction",
]

LOGISTIC_FEATURE_ORDER = ["bias", *ENGINEERED_FEATURE_ORDER]


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def dot(weights: list[float], features: list[float]) -> float:
    return sum(weight * feature for weight, feature in zip(weights, features))


def next_seed(current: int) -> int:
    return (current * 9301 + 49297) % 233280


def shuffled_copy(items: list, seed: int) -> list:
    output = items[:]
    current_seed = seed

    for index in range(len(output) - 1, 0, -1):
        current_seed = next_seed(current_seed)
        swap_index = math.floor((current_seed / 233280) * (index + 1))
        output[index], output[swap_index] = output[swap_index], output[index]

    return output


def bootstrap_sample(items: list, sample_size: int, seed: int) -> list:
    output = []
    current_seed = seed

    for _ in range(sample_size):
        current_seed = next_seed(current_seed)
        index = math.floor((current_seed / 233280) * len(items))
        output.append(items[index])

    return output


def sample_feature_indices(feature_count: int, subset_size: int, seed: int) -> list[int]:
    indices = shuffled_copy(list(range(feature_count)), seed)
    return indices[:subset_size]


def normalize_row(row: dict) -> dict[str, float]:
    age = (float(row["age"]) - 35) / 45
    psa_level = float(row["psaLevel"]) / 10
    ipss_score = float(row["ipssScore"]) / 35
    bmi = (float(row["bmi"]) - 18) / 22
    nocturia = float(row["nocturia"]) / 5
    frequency = (float(row["frequency"]) - 4) / 12
    stream_strength = float(row["streamStrength"]) / 3
    family_history = float(row["familyHistory"])
    diabetes = float(row["diabetes"])
    symptom_burden = (ipss_score + nocturia + frequency + stream_strength) / 4
    metabolic_load = (bmi + family_history + diabetes) / 3
    age_ipss_interaction = age * ipss_score
    psa_stream_interaction = psa_level * stream_strength

    return {
        "age": age,
        "psaLevel": psa_level,
        "ipssScore": ipss_score,
        "bmi": bmi,
        "nocturia": nocturia,
        "frequency": frequency,
        "streamStrength": stream_strength,
        "familyHistory": family_history,
        "diabetes": diabetes,
        "symptomBurden": symptom_burden,
        "metabolicLoad": metabolic_load,
        "ageIpssInteraction": age_ipss_interaction,
        "psaStreamInteraction": psa_stream_interaction,
    }


def to_engineered_features(row: dict) -> list[float]:
    normalized = normalize_row(row)
    return [normalized[key] for key in ENGINEERED_FEATURE_ORDER]


def to_logistic_features(row: dict) -> list[float]:
    return [1.0, *to_engineered_features(row)]


def load_real_dataset(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        for line_number, row in enumerate(reader, start=2):
            try:
                normalized = {key.strip().lower(): value for key, value in row.items()}
                parsed = {
                    "age": float(normalized["age"]),
                    "psaLevel": float(normalized["psa_level"]),
                    "ipssScore": float(normalized["ipss_score"]),
                    "bmi": float(normalized["bmi"]),
                    "nocturia": int(float(normalized["nocturia"])),
                    "frequency": int(float(normalized["urinary_frequency"])),
                    "streamStrength": int(float(normalized["weak_stream"])),
                    "familyHistory": int(float(normalized["family_history"])),
                    "diabetes": int(float(normalized["diabetes"])),
                    "label": int(float(normalized["bph_risk"])),
                }
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid row at line {line_number}: {exc}") from exc

            rows.append(parsed)

    if len(rows) < 20:
        raise ValueError("Real dataset must contain at least 20 rows for train/validation split.")

    return rows


def generate_synthetic_dataset(size: int) -> list[dict]:
    rows = []
    seed = 42

    for _ in range(size):
        seed = next_seed(seed)
        age = 40 + math.floor((seed / 233280) * 41)
        seed = next_seed(seed)
        psa_level = 0.8 + ((seed / 233280) * 6.2)
        seed = next_seed(seed)
        ipss_score = 3 + math.floor((seed / 233280) * 32)
        seed = next_seed(seed)
        bmi = 20 + ((seed / 233280) * 18)
        seed = next_seed(seed)
        nocturia = math.floor((seed / 233280) * 5)
        seed = next_seed(seed)
        frequency = 5 + math.floor((seed / 233280) * 11)
        seed = next_seed(seed)
        stream_strength = math.floor((seed / 233280) * 4)
        seed = next_seed(seed)
        family_history = int((seed / 233280) > 0.66)
        seed = next_seed(seed)
        diabetes = int((seed / 233280) > 0.75)

        latent_score = (
            (age - 45) * 0.06
            + (psa_level - 1.5) * 0.55
            + (ipss_score - 8) * 0.12
            + (bmi - 24) * 0.08
            + nocturia * 0.64
            + (frequency - 7) * 0.18
            + stream_strength * 0.82
            + family_history * 0.45
            + diabetes * 0.44
            - 3.7
        )

        seed = next_seed(seed)
        noisy_probability = sigmoid(latent_score + (((seed / 233280) - 0.5) * 0.8))

        rows.append(
            {
                "age": age,
                "psaLevel": psa_level,
                "ipssScore": ipss_score,
                "bmi": bmi,
                "nocturia": nocturia,
                "frequency": frequency,
                "streamStrength": stream_strength,
                "familyHistory": family_history,
                "diabetes": diabetes,
                "label": int(noisy_probability >= 0.5),
            }
        )

    return rows


def calculate_auc(rows: list[dict]) -> float:
    sorted_rows = sorted(rows, key=lambda item: item["probability"], reverse=True)
    positives = sum(1 for row in sorted_rows if row["label"] == 1)
    negatives = len(sorted_rows) - positives

    if not positives or not negatives:
        return 0.5

    tp = 0
    fp = 0
    previous_tpr = 0.0
    previous_fpr = 0.0
    area = 0.0

    for row in sorted_rows:
        if row["label"] == 1:
            tp += 1
        else:
            fp += 1

        tpr = tp / positives
        fpr = fp / negatives
        area += (fpr - previous_fpr) * (tpr + previous_tpr) / 2
        previous_tpr = tpr
        previous_fpr = fpr

    return area


def evaluate_scored_rows(scored: list[dict], threshold: float = 0.5) -> dict:
    correct = 0
    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for row in scored:
        predicted = int(row["probability"] >= threshold)
        if predicted == row["label"]:
            correct += 1
        if predicted == 1 and row["label"] == 1:
            true_positive += 1
        elif predicted == 0 and row["label"] == 0:
            true_negative += 1
        elif predicted == 1 and row["label"] == 0:
            false_positive += 1
        else:
            false_negative += 1

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = correct / len(scored)
    balanced_accuracy = (
        ((true_positive / (true_positive + false_negative)) if (true_positive + false_negative) else 0.0)
        + ((true_negative / (true_negative + false_positive)) if (true_negative + false_positive) else 0.0)
    ) / 2

    return {
        "accuracy": accuracy,
        "auc": calculate_auc(scored),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "threshold": threshold,
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
    }


def make_stratified_folds(rows: list[dict], k_folds: int, seed: int = 42) -> list[list[dict]]:
    positives = shuffled_copy([row for row in rows if row["label"] == 1], seed)
    negatives = shuffled_copy([row for row in rows if row["label"] == 0], seed + 17)
    folds = [[] for _ in range(k_folds)]

    for index, row in enumerate(positives):
        folds[index % k_folds].append(row)

    for index, row in enumerate(negatives):
        folds[index % k_folds].append(row)

    return [shuffled_copy(fold, seed + 100 + index) for index, fold in enumerate(folds)]


def split_dataset(rows: list[dict], train_fraction: float = 0.8) -> tuple[list[dict], list[dict]]:
    folds = make_stratified_folds(rows, 5)
    validation_count = max(1, round(len(rows) * (1 - train_fraction)))
    validation_rows = []
    training_rows = []

    for fold in folds:
        for row in fold:
            if len(validation_rows) < validation_count:
                validation_rows.append(row)
            else:
                training_rows.append(row)

    if not training_rows or not validation_rows:
        raise ValueError("Could not create both training and validation sets.")

    return training_rows, validation_rows


def prepare_rows(rows: list[dict]) -> list[dict]:
    prepared = []

    for row in rows:
        prepared.append(
            {
                "features": to_engineered_features(row),
                "logistic_features": [1.0, *to_engineered_features(row)],
                "label": row["label"],
            }
        )

    return prepared


def train_logistic_regression(rows: list[dict]) -> dict:
    prepared_rows = prepare_rows(rows)
    weights = [0.0] * len(LOGISTIC_FEATURE_ORDER)
    learning_rate = 0.18
    regularization_strength = 0.015

    for epoch in range(1200):
        gradients = [0.0] * len(weights)

        for row in prepared_rows:
            predicted = sigmoid(dot(weights, row["logistic_features"]))
            error = predicted - row["label"]
            for index in range(len(gradients)):
                gradients[index] += error * row["logistic_features"][index]

        for index in range(len(weights)):
            regularization = regularization_strength * weights[index] if index else 0.0
            weights[index] -= (learning_rate * (gradients[index] + regularization)) / len(prepared_rows)

        if epoch and epoch % 300 == 0:
            learning_rate *= 0.82

    return {
        "algorithm": "logistic_regression",
        "weights": weights,
        "feature_order": LOGISTIC_FEATURE_ORDER,
    }


def gini_impurity(rows: list[dict]) -> float:
    if not rows:
        return 0.0

    positives = sum(row["label"] for row in rows)
    proportion = positives / len(rows)
    return 1.0 - (proportion * proportion) - ((1.0 - proportion) * (1.0 - proportion))


def split_rows(rows: list[dict], feature_index: int, threshold: float) -> tuple[list[dict], list[dict]]:
    left = []
    right = []

    for row in rows:
        if row["features"][feature_index] <= threshold:
            left.append(row)
        else:
            right.append(row)

    return left, right


def candidate_thresholds(rows: list[dict], feature_index: int, max_candidates: int = 10) -> list[float]:
    values = sorted({row["features"][feature_index] for row in rows})
    if len(values) < 2:
        return []

    thresholds = []
    gap_count = len(values) - 1

    if gap_count <= max_candidates:
        indices = range(1, len(values))
    else:
        step = gap_count / max_candidates
        indices = {max(1, min(gap_count, round(step * position))) for position in range(1, max_candidates + 1)}

    for index in sorted(indices):
        left_value = values[index - 1]
        right_value = values[index]
        if right_value != left_value:
            thresholds.append((left_value + right_value) / 2)

    return thresholds


def best_tree_split(
    rows: list[dict],
    feature_indices: list[int],
    min_samples_leaf: int,
) -> tuple[int | None, float | None, list[dict], list[dict]]:
    parent_impurity = gini_impurity(rows)
    best_feature_index = None
    best_threshold = None
    best_left = []
    best_right = []
    best_gain = 0.0

    for feature_index in feature_indices:
        for threshold in candidate_thresholds(rows, feature_index):
            left, right = split_rows(rows, feature_index, threshold)
            if len(left) < min_samples_leaf or len(right) < min_samples_leaf:
                continue

            weighted_impurity = (
                (len(left) / len(rows)) * gini_impurity(left)
                + (len(right) / len(rows)) * gini_impurity(right)
            )
            gain = parent_impurity - weighted_impurity

            if gain > best_gain:
                best_gain = gain
                best_feature_index = feature_index
                best_threshold = threshold
                best_left = left
                best_right = right

    return best_feature_index, best_threshold, best_left, best_right


def build_decision_tree(
    rows: list[dict],
    depth: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    feature_subset_size: int,
    seed: int,
) -> dict:
    positive_rate = sum(row["label"] for row in rows) / len(rows)

    if (
        depth >= max_depth
        or len(rows) < min_samples_split
        or positive_rate in (0.0, 1.0)
    ):
        return {"leaf": True, "probability": positive_rate}

    feature_indices = sample_feature_indices(len(ENGINEERED_FEATURE_ORDER), feature_subset_size, seed + depth * 17)
    best_feature_index, best_threshold, left_rows, right_rows = best_tree_split(
        rows,
        feature_indices,
        min_samples_leaf,
    )

    if best_feature_index is None:
        return {"leaf": True, "probability": positive_rate}

    return {
        "leaf": False,
        "feature_index": best_feature_index,
        "threshold": best_threshold,
        "left": build_decision_tree(
            left_rows,
            depth + 1,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            feature_subset_size,
            seed + 101,
        ),
        "right": build_decision_tree(
            right_rows,
            depth + 1,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            feature_subset_size,
            seed + 211,
        ),
    }


def predict_tree_probability(tree: dict, features: list[float]) -> float:
    node = tree

    while not node["leaf"]:
        if features[node["feature_index"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["probability"]


def train_random_forest(rows: list[dict]) -> dict:
    prepared_rows = prepare_rows(rows)
    tree_count = 21
    max_depth = 6
    min_samples_split = 18
    min_samples_leaf = 6
    feature_subset_size = max(1, math.isqrt(len(ENGINEERED_FEATURE_ORDER)))
    trees = []

    for tree_index in range(tree_count):
        seed = 500 + (tree_index * 37)
        sample_rows = bootstrap_sample(prepared_rows, len(prepared_rows), seed)
        trees.append(
            build_decision_tree(
                sample_rows,
                depth=0,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                feature_subset_size=feature_subset_size,
                seed=seed,
            )
        )

    return {
        "algorithm": "random_forest",
        "trees": trees,
        "feature_order": ENGINEERED_FEATURE_ORDER,
        "forest_params": {
            "tree_count": tree_count,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "feature_subset_size": feature_subset_size,
        },
    }


def predict_probability(model: dict, row: dict) -> float:
    if model["algorithm"] == "logistic_regression":
        return sigmoid(dot(model["weights"], to_logistic_features(row)))

    if model["algorithm"] == "random_forest":
        features = to_engineered_features(row)
        return sum(predict_tree_probability(tree, features) for tree in model["trees"]) / len(model["trees"])

    raise ValueError(f"Unsupported model algorithm: {model['algorithm']}")


def evaluate_model(model: dict, rows: list[dict], threshold: float = 0.5) -> dict:
    scored = [{"probability": predict_probability(model, row), "label": row["label"]} for row in rows]
    return evaluate_scored_rows(scored, threshold=threshold)


def average_metric_dicts(metrics_list: list[dict]) -> dict:
    averaged = {
        "accuracy": 0.0,
        "auc": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "balanced_accuracy": 0.0,
    }

    for metrics in metrics_list:
        for key in averaged:
            averaged[key] += metrics[key]

    for key in averaged:
        averaged[key] /= len(metrics_list)

    return averaged


def cross_validate_models(rows: list[dict], k_folds: int = 5) -> list[dict]:
    folds = make_stratified_folds(rows, k_folds)
    algorithms = [
        ("logistic_regression", train_logistic_regression),
        ("random_forest", train_random_forest),
    ]
    summaries = []

    for algorithm_name, trainer in algorithms:
        fold_metrics = []

        for fold_index in range(k_folds):
            validation_rows = folds[fold_index]
            training_rows = []

            for index, fold in enumerate(folds):
                if index != fold_index:
                    training_rows.extend(fold)

            model = trainer(training_rows)
            fold_metrics.append(evaluate_model(model, validation_rows))

        summary = average_metric_dicts(fold_metrics)
        summary["algorithm"] = algorithm_name
        summary["folds"] = k_folds
        summaries.append(summary)

    return sorted(
        summaries,
        key=lambda item: (
            item["accuracy"],
            item["balanced_accuracy"],
            item["auc"],
            item["f1"],
        ),
        reverse=True,
    )


def train_model() -> dict:
    if DATASET_PATH.exists():
        dataset = load_real_dataset(DATASET_PATH)
        training_source = f"real dataset from {DATASET_PATH.relative_to(ROOT)}"
    else:
        dataset = generate_synthetic_dataset(1000)
        training_source = "synthetic clinical profiles generated by the local training script"

    training_rows, validation_rows = split_dataset(dataset)
    comparison = cross_validate_models(training_rows, k_folds=5)
    winning_algorithm = comparison[0]["algorithm"]

    if winning_algorithm == "logistic_regression":
        model = train_logistic_regression(training_rows)
    else:
        model = train_random_forest(training_rows)

    metrics = evaluate_model(model, validation_rows)
    model.update(
        {
            "train_size": len(training_rows),
            "validation_size": len(validation_rows),
            "metrics": metrics,
            "threshold": 0.5,
            "training_source": training_source,
            "cross_validation": {
                "folds": 5,
                "selection_metric": "accuracy",
                "models": comparison,
            },
        }
    )
    return model


def write_evaluation_report(model: dict) -> None:
    metrics = model["metrics"]
    report = {
        "algorithm": model["algorithm"],
        "training_source": model["training_source"],
        "train_size": model["train_size"],
        "validation_size": model["validation_size"],
        "metrics": metrics,
        "feature_order": model["feature_order"],
        "cross_validation": model["cross_validation"],
    }

    with REPORT_JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    cv_lines = []
    for item in model["cross_validation"]["models"]:
        cv_lines.extend(
            [
                f"### {item['algorithm']}",
                "",
                f"- Mean accuracy: `{item['accuracy']:.3f}`",
                f"- Mean balanced accuracy: `{item['balanced_accuracy']:.3f}`",
                f"- Mean AUC: `{item['auc']:.3f}`",
                f"- Mean F1 score: `{item['f1']:.3f}`",
                "",
            ]
        )

    markdown = "\n".join(
        [
            "# Model Evaluation Report",
            "",
            f"- Selected algorithm: `{model['algorithm']}`",
            f"- Training source: `{model['training_source']}`",
            f"- Training rows: `{model['train_size']}`",
            f"- Validation rows: `{model['validation_size']}`",
            f"- Accuracy: `{metrics['accuracy']:.3f}`",
            f"- AUC: `{metrics['auc']:.3f}`",
            f"- Precision: `{metrics['precision']:.3f}`",
            f"- Recall: `{metrics['recall']:.3f}`",
            f"- F1 score: `{metrics['f1']:.3f}`",
            f"- Balanced accuracy: `{metrics['balanced_accuracy']:.3f}`",
            f"- Decision threshold: `{metrics['threshold']:.2f}`",
            "",
            "## Confusion Matrix",
            "",
            f"- True positive: `{metrics['confusion_matrix']['true_positive']}`",
            f"- True negative: `{metrics['confusion_matrix']['true_negative']}`",
            f"- False positive: `{metrics['confusion_matrix']['false_positive']}`",
            f"- False negative: `{metrics['confusion_matrix']['false_negative']}`",
            "",
            "## Cross-Validation Comparison",
            "",
            f"- Folds: `{model['cross_validation']['folds']}`",
            f"- Selection metric: `{model['cross_validation']['selection_metric']}`",
            "",
            *cv_lines,
            "## Feature Order",
            "",
            f"`{', '.join(model['feature_order'])}`",
        ]
    )

    with REPORT_MD_PATH.open("w", encoding="utf-8") as handle:
        handle.write(markdown + "\n")


def main() -> None:
    model = train_model()
    with MODEL_PATH.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2)
    write_evaluation_report(model)
    print(f"Wrote {MODEL_PATH.name}")
    print(f"Wrote {REPORT_JSON_PATH.name}")
    print(f"Wrote {REPORT_MD_PATH.name}")


if __name__ == "__main__":
    main()
