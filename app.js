const form = document.getElementById("predict-form");
const emptyState = document.getElementById("empty-state");
const loadingState = document.getElementById("loading-state");
const results = document.getElementById("results");
const riskLabel = document.getElementById("risk-label");
const scorePill = document.getElementById("score-pill");
const riskSummary = document.getElementById("risk-summary");
const featureList = document.getElementById("feature-list");
const managementList = document.getElementById("management-list");
const escalationList = document.getElementById("escalation-list");
const steps = Array.from(document.querySelectorAll(".question-step"));
const progressCopy = document.getElementById("progress-copy");
const progressFill = document.getElementById("progress-fill");
const prevButton = document.getElementById("prev-button");
const nextButton = document.getElementById("next-button");
const submitButton = document.getElementById("submit-button");
const submitLabel = document.getElementById("submit-label");
const submitSpinner = document.getElementById("submit-spinner");

let currentStep = 0;

const featureDefinitions = [
  { key: "age", scale: (value) => (value - 35) / 45 },
  { key: "psaLevel", scale: (value) => value / 10 },
  { key: "ipssScore", scale: (value) => value / 35 },
  { key: "bmi", scale: (value) => (value - 18) / 22 },
  { key: "nocturia", scale: (value) => value / 5 },
  { key: "frequency", scale: (value) => (value - 4) / 12 },
  { key: "streamStrength", scale: (value) => value / 3 },
  { key: "familyHistory", scale: (value) => value },
  { key: "diabetes", scale: (value) => value }
];

updateQuestionnaire();

prevButton.addEventListener("click", () => {
  currentStep = Math.max(0, currentStep - 1);
  updateQuestionnaire();
});

nextButton.addEventListener("click", () => {
  if (!validateStep(currentStep)) {
    return;
  }

  currentStep = Math.min(steps.length - 1, currentStep + 1);
  updateQuestionnaire();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!validateStep(currentStep)) {
    return;
  }

  const input = collectInput();
  setLoadingState(true);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(input)
    });

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.error || "Prediction request failed.");
    }

    renderResults(payload);
  } catch (error) {
    loadingState.classList.add("hidden");
    emptyState.classList.remove("hidden");
    emptyState.textContent = `Prediction failed: ${error.message}`;
    results.classList.add("hidden");
  } finally {
    setLoadingState(false);
  }
});

function collectInput() {
  return {
    text: buildClinicalSummary(),
    flags: {
      hematuria: document.getElementById("hematuria").checked,
      fever: document.getElementById("fever").checked,
      severePain: document.getElementById("severePain").checked
    },
    features: {
      age: Number(document.getElementById("age").value),
      psaLevel: Number(document.getElementById("psaLevel").value),
      ipssScore: Number(document.getElementById("ipssScore").value),
      bmi: Number(document.getElementById("bmi").value),
      nocturia: Number(document.getElementById("nocturia").value),
      frequency: Number(document.getElementById("frequency").value),
      streamStrength: Number(document.getElementById("streamStrength").value),
      familyHistory: Number(document.getElementById("familyHistory").checked),
      diabetes: Number(document.getElementById("diabetes").checked)
    }
  };
}

function buildClinicalSummary() {
  const featureSet = collectInputValues();
  const warningSigns = [];

  if (document.getElementById("hematuria").checked) warningSigns.push("blood in urine");
  if (document.getElementById("fever").checked) warningSigns.push("fever");
  if (document.getElementById("severePain").checked) warningSigns.push("severe pelvic pain");

  return [
    `Patient age ${featureSet.age} with BMI ${featureSet.bmi.toFixed(1)}.`,
    `PSA level ${featureSet.psaLevel.toFixed(1)} and IPSS score ${featureSet.ipssScore}.`,
    `Night-time urination ${featureSet.nocturia} times and daytime frequency ${featureSet.frequency} times per day.`,
    `Weak stream ${featureSet.streamStrength ? "present" : "absent"}.`,
    `Risk modifiers: ${describeModifiers(featureSet)}.`,
    `Warning signs: ${warningSigns.length ? warningSigns.join(", ") : "none reported"}.`
  ].join(" ");
}

function collectInputValues() {
  return {
    age: Number(document.getElementById("age").value),
    psaLevel: Number(document.getElementById("psaLevel").value),
    ipssScore: Number(document.getElementById("ipssScore").value),
    bmi: Number(document.getElementById("bmi").value),
    nocturia: Number(document.getElementById("nocturia").value),
    frequency: Number(document.getElementById("frequency").value),
    streamStrength: Number(document.getElementById("streamStrength").value),
    familyHistory: Number(document.getElementById("familyHistory").checked),
    diabetes: Number(document.getElementById("diabetes").checked)
  };
}

function updateQuestionnaire() {
  steps.forEach((step, index) => {
    step.classList.toggle("active", index === currentStep);
  });

  progressCopy.textContent = `Question ${currentStep + 1} of ${steps.length}`;
  progressFill.style.width = `${((currentStep + 1) / steps.length) * 100}%`;
  prevButton.disabled = currentStep === 0;
  nextButton.classList.toggle("hidden", currentStep === steps.length - 1);
  submitButton.classList.toggle("hidden", currentStep !== steps.length - 1);
}

function validateStep(stepIndex) {
  const activeInputs = Array.from(steps[stepIndex].querySelectorAll("input, select"));

  for (const input of activeInputs) {
    if (typeof input.reportValidity === "function" && !input.reportValidity()) {
      return false;
    }
  }

  return true;
}

function renderResults(payload) {
  loadingState.classList.add("hidden");
  emptyState.classList.add("hidden");
  results.classList.remove("hidden");

  riskLabel.textContent = payload.profile.label;
  scorePill.textContent = `${payload.prediction.percent}%`;
  scorePill.style.backgroundColor = `${payload.profile.color}20`;
  scorePill.style.color = payload.profile.color;
  riskSummary.textContent = payload.profile.summary;

  featureList.innerHTML = payload.features.map(renderMetric).join("");
  managementList.innerHTML = payload.profile.management.map((item) => `<li>${item}</li>`).join("");
  escalationList.innerHTML = payload.profile.escalation.map((item) => `<li>${item}</li>`).join("");
}

function renderMetric([label, value]) {
  return `<div class="metric-item"><span>${label}</span><span>${value}</span></div>`;
}

function describeModifiers(features) {
  const labels = [];

  if (features.familyHistory) labels.push("family history");
  if (features.diabetes) labels.push("diabetes");

  return labels.length ? labels.join(", ") : "None detected";
}

function setLoadingState(isLoading) {
  submitButton.disabled = isLoading;
  submitSpinner.classList.toggle("hidden", !isLoading);
  submitLabel.textContent = isLoading ? "Predicting..." : "Predict Risk";

  if (isLoading) {
    emptyState.classList.add("hidden");
    results.classList.add("hidden");
    loadingState.classList.remove("hidden");
  }
}
