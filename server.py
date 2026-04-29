from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.json"
RECORDS_PATH = ROOT / "data" / "prediction_records.jsonl"
FEATURE_ORDER = [
    "bias",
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


def load_model() -> dict:
    with MODEL_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


MODEL = load_model()
RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
RECORDS_PATH.touch(exist_ok=True)


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def normalize_row(features: dict) -> dict[str, float]:
    age = (float(features["age"]) - 35) / 45
    psa_level = float(features["psaLevel"]) / 10
    ipss_score = float(features["ipssScore"]) / 35
    bmi = (float(features["bmi"]) - 18) / 22
    nocturia = float(features["nocturia"]) / 5
    frequency = (float(features["frequency"]) - 4) / 12
    stream_strength = float(features["streamStrength"]) / 3
    family_history = float(features["familyHistory"])
    diabetes = float(features["diabetes"])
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


def to_feature_vector(features: dict) -> list[float]:
    normalized = normalize_row(features)
    return [1.0, *[normalized[key] for key in FEATURE_ORDER[1:]]]


def to_engineered_feature_vector(features: dict) -> list[float]:
    normalized = normalize_row(features)
    return [normalized[key] for key in FEATURE_ORDER[1:]]


def dot(weights: list[float], features: list[float]) -> float:
    return sum(weight * feature for weight, feature in zip(weights, features))


def predict_tree_probability(tree: dict, features: list[float]) -> float:
    node = tree

    while not node["leaf"]:
        if features[node["feature_index"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["probability"]


def format_feature_name(value: str) -> str:
    output = []
    for index, char in enumerate(value):
        if char.isupper() and index:
            output.append(" ")
        output.append(char)
    return "".join(output).capitalize()


def describe_modifiers(features: dict) -> str:
    labels = []
    if features["familyHistory"]:
        labels.append("family history")
    if features["diabetes"]:
        labels.append("diabetes")
    return ", ".join(labels) if labels else "None detected"


def build_profile(probability: float, flags: dict) -> dict:
    urgent_reasons = []

    if flags.get("hematuria"):
        urgent_reasons.append(
            "Blood in urine can indicate causes other than benign enlargement and needs prompt review."
        )
    if flags.get("fever"):
        urgent_reasons.append("Fever with urinary symptoms raises concern for infection.")
    if flags.get("severePain"):
        urgent_reasons.append(
            "Severe pain is not typical for simple benign enlargement and should be assessed urgently."
        )

    if probability >= 0.7:
        return {
            "label": "High",
            "color": "#9f2d1d",
            "summary": "The structured symptom profile and backend ML model indicate a high likelihood of clinically significant prostate enlargement risk.",
            "management": [
                "Arrange clinician review for prostate examination, urinalysis, renal function assessment, and symptom scoring such as IPSS.",
                "Review medical therapy options such as alpha blockers and, when appropriate, 5-alpha reductase inhibitors.",
                "Limit evening fluids and reduce caffeine or alcohol if they worsen urgency or nocturia.",
                "Monitor closely for retention, recurrent infection, and sleep-disrupting symptoms.",
            ],
            "escalation": urgent_reasons
            or [
                "Urgent care is needed for inability to pass urine, fever, severe pain, or visible blood in urine.",
                "Escalate quickly if symptoms are rapidly worsening or daily functioning is impaired.",
            ],
        }

    if probability >= 0.4:
        return {
            "label": "Moderate",
            "color": "#b46c15",
            "summary": "The structured symptom profile suggests a meaningful possibility of prostate enlargement, though other urinary causes still need exclusion.",
            "management": [
                "Book a routine primary care or urology review.",
                "Track voiding frequency, nocturia, stream strength, and urgency over the next 2 to 4 weeks.",
                "Use bladder-friendly measures such as moderating evening fluids and maintaining physical activity.",
                "Address weight, diabetes, and other metabolic factors that may worsen urinary symptoms.",
            ],
            "escalation": urgent_reasons
            or [
                "Escalate sooner if stream becomes much weaker, nocturia becomes frequent, or infections recur.",
                "Immediate assessment is needed if complete urinary retention develops.",
            ],
        }

    return {
        "label": "Low",
        "color": "#386641",
        "summary": "The structured symptom profile suggests a lower immediate likelihood of major prostate enlargement risk, though monitoring remains reasonable.",
        "management": [
            "Continue healthy fluid timing, regular activity, and routine review if symptoms persist.",
            "Reassess if weak stream, nocturia, urgency, or incomplete emptying become more prominent.",
            "Avoid excess evening caffeine or alcohol when those trigger urinary symptoms.",
        ],
        "escalation": urgent_reasons
        or [
            "Even with low predicted risk, urinary retention, fever, severe pain, or blood in urine needs urgent assessment.",
            "Persistent urinary symptoms still justify clinician review.",
        ],
    }


def predict(payload: dict) -> dict:
    features = payload["features"]
    flags = payload["flags"]
    algorithm = MODEL.get("algorithm", "logistic_regression")
    contributions = []

    if algorithm == "random_forest":
        engineered_features = to_engineered_feature_vector(features)
        probability = sum(
            predict_tree_probability(tree, engineered_features) for tree in MODEL["trees"]
        ) / len(MODEL["trees"])
    else:
        vector = to_feature_vector(features)
        probability = sigmoid(dot(MODEL["weights"], vector))

        for index, key in enumerate(MODEL["feature_order"][1:], start=1):
            contributions.append(
                {
                    "key": key,
                    "label": format_feature_name(key),
                    "impact": MODEL["weights"][index] * vector[index],
                }
            )

        contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)

    profile = build_profile(probability, flags)

    return {
        "prediction": {
            "probability": probability,
            "percent": round(probability * 100),
            "drivers": contributions[:3],
        },
        "profile": profile,
        "features": [
            ["Age", f"{int(features['age'])} years"],
            ["PSA level", f"{float(features['psaLevel']):.1f} ng/mL"],
            ["IPSS score", f"{int(features['ipssScore'])}"],
            ["BMI", f"{float(features['bmi']):.1f}"],
            ["Night-time urination", f"{int(features['nocturia'])} episodes"],
            ["Daytime frequency", f"{int(features['frequency'])} times/day"],
            ["Weak stream", "Present" if int(features["streamStrength"]) else "Absent"],
            ["Risk modifiers", describe_modifiers(features)],
        ],
        "model": [
            ["Algorithm", "Random forest" if algorithm == "random_forest" else "Logistic regression"],
            ["Serving layer", "Python HTTP API"],
            ["Training data", f"{MODEL['train_size']} rows"],
            ["Validation set", f"{MODEL['validation_size']} cases"],
            ["Validation accuracy", f"{round(MODEL['metrics']['accuracy'] * 100)}%"],
            ["Validation AUC", f"{MODEL['metrics']['auc']:.2f}"],
        ],
    }


def save_prediction_record(payload: dict, response: dict) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": payload["features"],
        "flags": payload["flags"],
        "prediction": response["prediction"],
        "profile": {
            "label": response["profile"]["label"],
            "summary": response["profile"]["summary"],
        },
    }

    with RECORDS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def load_recent_records(limit: int = 20) -> list[dict]:
    lines = RECORDS_PATH.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return list(reversed(records[-limit:]))


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._write_json({"status": "ok"})
            return
        if self.path.startswith("/api/records"):
            self._write_json({"records": load_recent_records()})
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
            response = predict(payload)
            save_prediction_record(payload, response)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._write_json({"error": f"Invalid request: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        self._write_json(response)

    def _write_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), AppHandler)
    print("Serving on http://127.0.0.1:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
