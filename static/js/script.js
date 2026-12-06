
/* ============================================================
   AEROINTEL — Aerospace Engine Health Intelligence Platform
   Complete Dashboard Controller
   ============================================================ */

"use strict";

/* ============================================================
   1. API ROUTES
   ============================================================ */

const API = {
    health: "/api/health",
    overview: "/api/platform/overview",
    statistics: "/api/platform/statistics",

    datasetSummary: "/api/dataset/summary",
    datasetPreview: "/api/dataset/preview",
    datasetSensors: "/api/dataset/sensors",
    datasetQuality: "/api/dataset/quality",
    datasetClasses: "/api/dataset/classes",

    modelStatus: "/api/model/status",
    modelValidation: "/api/model/validation",
    modelTrain: "/api/model/train",

    evaluation: "/api/analytics/evaluation",
    featureImportance: "/api/analytics/feature-importance",
    sensorHealth: "/api/analytics/sensor-health",
    anomalies: "/api/analytics/anomalies",
    correlations: "/api/analytics/correlations",
    trends: "/api/analytics/trends",
    profile: "/api/analytics/profile",
    classMetrics: "/api/analytics/class-metrics",

    predict: "/api/diagnostics/predict",
    diagnosticHistory: "/api/diagnostics/history",

    maintenanceRecommendations: "/api/maintenance/recommendations",
    maintenanceHistory: "/api/maintenance/history",
    maintenanceRecords: "/api/maintenance/records",

    simulationStatus: "/api/simulation/status",
    simulationSample: "/api/simulation/sample",

    logs: "/api/system/logs",
    advancedReport: "/api/reports/advanced",

    voiceSession: "/api/assistant/voice-session",
    assistantChat: "/api/assistant/chat"
};


/* ============================================================
   2. APPLICATION STATE
   ============================================================ */

const state = {
    overview: {},
    statistics: {},
    dataset: {},
    sensors: [],
    model: {},
    modelValidation: {},
    diagnostics: [],
    maintenance: [],
    simulation: {},
    logs: [],
    charts: {},

    engine: {
        scene: null,
        camera: null,
        renderer: null,
        controls: null,
        animationFrame: null,
        initialized: false,
        wireframe: false,
        components: {},
        engineGroup: null,
        resizeObserver: null,
        rotorGroups: [],
        airflowParticles: [],
        exploded: false,
        cutaway: false,
        animationEnabled: true,
        airflowEnabled: true,
        selectedComponent: null,
        combustionLight: null
    },

    voice: {
        pc: null,
        channel: null,
        stream: null,
        audio: null,
        recognition: null,
        active: false,
        muted: false,
        speaking: false
    },

    loading: false
};


/* ============================================================
   3. DOM HELPERS
   ============================================================ */

function getElement(id) {
    return document.getElementById(id);
}

function $(selector, parent = document) {
    return parent.querySelector(selector);
}

function $$(selector, parent = document) {
    return Array.from(parent.querySelectorAll(selector));
}

function setText(id, value) {
    const element = getElement(id);

    if (element) {
        element.textContent =
            value === null || value === undefined || value === ""
                ? "—"
                : String(value);
    }
}

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}

function formatNumber(value, decimals = 0) {
    const number = Number(value);

    if (!Number.isFinite(number)) return "—";

    return number.toLocaleString(undefined, {
        maximumFractionDigits: decimals,
        minimumFractionDigits: decimals
    });
}

function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value);
    }

    return date.toLocaleString();
}

function firstDefined(object, keys, fallback = "—") {
    for (const key of keys) {
        if (
            object &&
            object[key] !== undefined &&
            object[key] !== null
        ) {
            return object[key];
        }
    }

    return fallback;
}

function showToast(message, type = "info") {
    const container = getElement("toastContainer");

    if (!container) {
        console.log(`[${type}] ${message}`);
        return;
    }

    const toast = document.createElement("div");

    const colors = {
        success: "#35d69a",
        error: "#ff6b78",
        warning: "#ffad66",
        info: "#36d9ed"
    };

    toast.style.cssText = `
        min-width:220px;
        max-width:340px;
        padding:13px 16px;
        color:#eaf5ff;
        background:#101f35;
        border:1px solid ${colors[type] || colors.info};
        border-left:3px solid ${colors[type] || colors.info};
        border-radius:9px;
        box-shadow:0 12px 35px rgba(0,0,0,.4);
        font-size:11px;
        line-height:1.6;
        animation:aeroToastIn .25s ease;
    `;

    toast.textContent = message;
    container.appendChild(toast);

    window.setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(15px)";

        window.setTimeout(() => toast.remove(), 250);
    }, 4000);
}


/* ============================================================
   4. API REQUEST HANDLER
   ============================================================ */

async function apiRequest(url, options = {}) {
    const config = {
        method: "GET",
        ...options,
        headers: {
            "Accept": "application/json",
            ...(options.headers || {})
        }
    };

    if (
        config.body &&
        typeof config.body !== "string" &&
        !(config.body instanceof FormData)
    ) {
        config.headers["Content-Type"] = "application/json";
        config.body = JSON.stringify(config.body);
    }

    const response = await fetch(url, config);

    const contentType = response.headers.get("content-type") || "";

    let data;

    if (contentType.includes("application/json")) {
        data = await response.json();
    } else {
        data = await response.text();
    }

    if (!response.ok) {
        const message =
            typeof data === "object"
                ? data.error || data.message || `HTTP ${response.status}`
                : data || `HTTP ${response.status}`;

        throw new Error(message);
    }

    return data;
}

async function safeLoad(label, callback) {
    try {
        return await callback();
    } catch (error) {
        console.error(`${label}:`, error);
        setConnectionStatus(false);
        return null;
    }
}


/* ============================================================
   5. CONNECTION STATUS AND CLOCK
   ============================================================ */

function setConnectionStatus(connected) {
    const container = $(".connection-status");

    if (container) {
        const text = container.querySelector("span:last-child");

        if (text) {
            text.textContent = connected
                ? "SYSTEM ONLINE"
                : "CONNECTION LOST";
        }

        container.style.color = connected
            ? "var(--green)"
            : "var(--red)";
    }

    const dot = container?.querySelector(".status-dot");

    if (dot) {
        dot.style.background = connected
            ? "var(--green)"
            : "var(--red)";
    }
}

function updateClock() {
    const now = new Date();

    setText(
        "liveClock",
        now.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit"
        })
    );

    setText(
        "liveDate",
        now.toLocaleDateString([], {
            weekday: "short",
            year: "numeric",
            month: "short",
            day: "numeric"
        })
    );
}

async function checkBackend() {
    try {
        const result = await apiRequest(API.health);

        setConnectionStatus(true);

        const overview = getElement("platformOverview");

        if (overview) {
            overview.textContent =
                result.status ||
                result.message ||
                "Backend connected";
        }

        return true;

    } catch (error) {
        setConnectionStatus(false);

        const overview = getElement("platformOverview");

        if (overview) {
            overview.textContent = "Backend unavailable";
        }

        return false;
    }
}


/* ============================================================
   6. OVERVIEW
   ============================================================ */

async function loadOverview() {
    const [overview, statistics] = await Promise.all([
        apiRequest(API.overview),
        apiRequest(API.statistics).catch(() => ({}))
    ]);

    state.overview = overview || {};
    state.statistics = statistics || {};

    const data = {
        ...state.statistics,
        ...state.overview
    };

    setText(
        "totalRecords",
        firstDefined(data, [
            "total_records",
            "totalRecords",
            "records",
            "dataset_records"
        ])
    );

    setText(
        "sensorCount",
        firstDefined(data, [
            "sensor_count",
            "sensorCount",
            "total_sensors",
            "features"
        ])
    );

    setText(
        "faultRecords",
        firstDefined(data, [
            "fault_records",
            "faultRecords",
            "fault_count",
            "anomaly_count"
        ])
    );

    renderOverviewSensorHealth(data);
}

function renderOverviewSensorHealth(data) {
    const container = getElement("overviewSensorHealth");

    if (!container) return;

    const health = data.sensor_health || data.health || [];

    if (!Array.isArray(health) || !health.length) {
        container.innerHTML = `
            <div class="empty-state">
                <strong>Sensor health data unavailable</strong>
                <span>Waiting for backend sensor statistics.</span>
            </div>
        `;
        return;
    }

    container.innerHTML = health.map(item => `
        <div class="info-row">
            <span>${escapeHTML(item.name || item.sensor || "Sensor")}</span>
            <strong>${escapeHTML(item.status || item.health || "Unknown")}</strong>
        </div>
    `).join("");
}


/* ============================================================
   7. DATASET
   ============================================================ */


function unwrapApiData(response) {
    if (
        response &&
        typeof response === "object" &&
        !Array.isArray(response) &&
        Object.prototype.hasOwnProperty.call(response, "data")
    ) {
        return response.data;
    }
    return response;
}


async function loadDataset() {
    const responses = await Promise.all([
        apiRequest(API.datasetSummary),
        apiRequest(API.datasetPreview),
        apiRequest(API.datasetSensors),
        apiRequest(API.datasetQuality),
        apiRequest(API.datasetClasses).catch(() => ({}))
    ]);

    const [summaryResponse, previewResponse, sensorsResponse,
        qualityResponse, classesResponse] = responses;

    const summary = unwrapApiData(summaryResponse) || {};
    const preview = unwrapApiData(previewResponse) || {};
    const sensors = unwrapApiData(sensorsResponse) || [];
    const quality = unwrapApiData(qualityResponse) || {};
    const classes = unwrapApiData(classesResponse) || [];

    state.dataset = summary;
    state.sensors = Array.isArray(sensors)
        ? sensors
        : (sensors.sensors || sensors.features || []);

    renderDatasetSummary(summary);
    renderDatasetPreview(preview);
    renderDatasetQuality(quality);
    renderDatasetClasses(classes);
    renderSensorCards(state.sensors);
    renderDiagnosticInputs(state.sensors);
}


function renderDatasetSummary(data = {}) {
    data = unwrapApiData(data) || {};

    setText("datasetName", firstDefined(data, [
        "name", "dataset_name", "filename"
    ]));

    setText("datasetRows", firstDefined(data, [
        "rows", "row_count", "total_rows", "total_records", "records"
    ]));

    setText("datasetColumns", firstDefined(data, [
        "columns", "column_count", "total_columns", "features"
    ]));

    setText("targetVariable", firstDefined(data, [
        "target", "target_column", "target_variable", "label_column"
    ]));

    setText("missingValues", firstDefined(data, [
        "missing_values", "missing", "null_values"
    ]));

    setText("datasetFileName", firstDefined(data, [
        "filename", "name", "dataset_name"
    ]));
}


function renderDatasetPreview(data = {}) {
    data = unwrapApiData(data) || {};

    const head = getElement("datasetPreviewHead");
    const body = getElement("datasetPreviewBody");
    if (!head || !body) return;

    const columns = data.columns || data.headers || [];
    const rows = data.records || data.rows || data.preview || data.data || [];

    if (!Array.isArray(columns) || !columns.length ||
        !Array.isArray(rows) || !rows.length) {
        head.innerHTML = "";
        body.innerHTML =
            '<tr><td class="table-empty">No dataset preview available.</td></tr>';
        return;
    }

    head.innerHTML = `<tr>${columns.map(column =>
        `<th>${escapeHTML(column)}</th>`
    ).join("")}</tr>`;

    body.innerHTML = rows.map(row => {
        const values = Array.isArray(row)
            ? row
            : columns.map(column => row?.[column] ?? "?");

        return `<tr>${values.map(value =>
            `<td>${escapeHTML(value ?? "?")}</td>`
        ).join("")}</tr>`;
    }).join("");
}


function renderDatasetQuality(data = {}) {
    data = unwrapApiData(data) || {};
    const container = getElement("dataQualityContent");
    if (!container) return;

    const entries = Array.isArray(data)
        ? data
        : Object.entries(data).map(([name, value]) => ({ name, value }));

    container.innerHTML = entries.length
        ? entries.map(item => `
            <div class="quality-card">
                <span>${escapeHTML(item.name || item.label || item.metric || "Metric")}</span>
                <strong>${escapeHTML(item.value ?? item.count ?? "?")}</strong>
            </div>
        `).join("")
        : `<div class="empty-state">No data quality information available.</div>`;
}


function renderDatasetClasses(data = {}) {
    data = unwrapApiData(data) || [];
    const container = getElement("datasetProfileBody");
    if (!container) return;

    const items = Array.isArray(data)
        ? data
        : Object.entries(data.classes || {}).map(([name, value]) => ({
            name, value
        }));

    container.innerHTML = items.length
        ? items.map(item => `
            <tr>
                <td>${escapeHTML(item.name || item.class_name || item.class || item.label || "?")}</td>
                <td>${escapeHTML(item.value ?? item.count ?? item.records ?? "?")}</td>
            </tr>
        `).join("")
        : `<tr><td colspan="2" class="table-empty">No class profile available.</td></tr>`;
}

function renderSensorCards(sensors = []) {
    const container = getElement("sensorGrid");
    if (!container) return;

    if (!Array.isArray(sensors) || !sensors.length) {
        container.innerHTML = `
            <div class="empty-state">
                <strong>No sensors detected</strong>
                <span>Dataset sensor information will appear here.</span>
            </div>`;
        return;
    }

    const displayNumber = value =>
        Number.isFinite(Number(value)) ? Number(value).toFixed(2) : "?";

    container.innerHTML = sensors.map(sensor => {
        const name = typeof sensor === "string"
            ? sensor
            : sensor.name || sensor.feature || sensor.sensor || "Sensor";

        if (typeof sensor === "string") {
            return `
                <div class="sensor-card">
                    <strong>${escapeHTML(name)}</strong>
                    <div class="sensor-card-value">?</div>
                    <small>Dataset feature</small>
                </div>`;
        }

        return `
            <div class="sensor-card">
                <strong>${escapeHTML(name)}</strong>
                <div class="sensor-card-value">${displayNumber(sensor.mean)}</div>
                <small>
                    Mean ? Median ${displayNumber(sensor.median)}
                    <br>Min ${displayNumber(sensor.minimum)}
                    ? Max ${displayNumber(sensor.maximum)}
                    <br>Std. dev. ${displayNumber(sensor.standard_deviation)}
                </small>
            </div>`;
    }).join("");
}


/* ============================================================
   8. MODEL STATUS AND TRAINING
   ============================================================ */


async function loadModelStatus() {
    const [statusResponse, validationResponse] = await Promise.all([
        apiRequest(API.modelStatus),
        apiRequest(API.modelValidation).catch(() => ({}))
    ]);

    const status = unwrapApiData(statusResponse) || {};
    const validation = unwrapApiData(validationResponse) || {};

    state.model = status;
    state.modelValidation = validation;

    const isTrue = value =>
        value === true || value === 1 ||
        (typeof value === "string" && value.toLowerCase() === "true");

    const trained =
        isTrue(status.trained) ||
        isTrue(status.is_trained) ||
        isTrue(status.model_file_exists);

    const modelName = firstDefined(status, [
        "algorithm", "model_name", "name", "model"
    ]) || "Random Forest Classifier";

    const statusText = trained ? "TRAINED" : "NOT TRAINED";

    setText("modelStatus", statusText);

    setText("modelPipelineStatus", statusText);
    setText("modelPipelineDescription", modelName);
    setText("modelAlgorithm", modelName);

    setText("trainingSamples", firstDefined(status, [
        "training_samples", "trainingSamples", "train_samples"
    ]));

    setText("testingSamples", firstDefined(status, [
        "testing_samples", "testingSamples", "test_samples"
    ]));

    setText("trainingStatus", statusText);

    setText("modelAccuracy", firstDefined(status, [
        "accuracy", "model_accuracy"
    ]));

    console.info("AEROINTEL model status:", {
        trained,
        model_file_exists: status.model_file_exists,
        algorithm: modelName,
        accuracy: status.accuracy
    });
}

async function trainModel() {
    const button = getElement("trainModelButton");
    if (!button) return;

    setButtonLoading(button, true, "Training...");

    try {
        const target = getElement("trainingTarget")?.value;
        const response = await apiRequest(API.modelTrain, {
            method: "POST",
            body: target ? { target } : {}
        });

        const result = unwrapApiData(response) || response || {};

        showToast(
            response.message || result.message ||
            "Model training request completed.",
            "success"
        );

        try {
            await loadModelStatus();
            await loadAnalytics();
        } catch (refreshError) {
            console.error("Post-training dashboard refresh:", refreshError);
            showToast(
                "Training completed. Some dashboard panels could not refresh.",
                "warning"
            );
        }
    } catch (error) {
        showToast(`Model training failed: ${error.message}`, "error");
    } finally {
        setButtonLoading(button, false);
    }
}

function setButtonLoading(button, loading, label = "Loading...") {
    if (!button) return;

    if (loading) {
        if (!button.dataset.originalText) {
            button.dataset.originalText = button.innerHTML;
        }

        button.disabled = true;
        button.innerHTML = label;

    } else {
        button.disabled = false;

        if (button.dataset.originalText) {
            button.innerHTML = button.dataset.originalText;
            delete button.dataset.originalText;
        }
    }
}


/* ============================================================
   9. DIAGNOSTICS
   ============================================================ */

function renderDiagnosticInputs(sensors = []) {
    const container = getElement("diagnosticInputs");

    if (!container) return;

    if (!sensors.length) {
        container.innerHTML = `
            <div class="empty-state">
                Sensor inputs will appear after the dataset loads.
            </div>
        `;

        return;
    }

    container.innerHTML = sensors.map((sensor, index) => {
        const name = typeof sensor === "string"
            ? sensor
            : sensor.name || sensor.feature || sensor.sensor;

        const label = String(name)
            .replace(/_/g, " ")
            .replace(/\b\w/g, letter => letter.toUpperCase());

        return `
            <div class="sensor-input">
                <label for="diagnosticFeature${index}">
                    ${escapeHTML(label)}
                </label>

                <input
                    id="diagnosticFeature${index}"
                    type="number"
                    step="any"
                    data-feature="${escapeHTML(name)}"
                    placeholder="Enter ${escapeHTML(label)}"
                    required
                >
            </div>
        `;
    }).join("");
}

async function runDiagnostics(event) {
    if (event) event.preventDefault();

    const container = getElement("diagnosticInputs");
    const resultContainer = getElement("predictionResult");

    if (!container || !resultContainer) return;

    const inputs = $$("[data-feature]", container);
    const values = {};

    for (const input of inputs) {
        if (input.value.trim() === "") {
            showToast("Please enter all sensor values.", "warning");
            input.focus();
            return;
        }

        const number = Number(input.value);

        if (!Number.isFinite(number)) {
            showToast("Enter valid numerical sensor values.", "warning");
            input.focus();
            return;
        }

        values[input.dataset.feature] = number;
    }

    const button = getElement("predictButton");

    setButtonLoading(button, true, "Analysing...");

    resultContainer.innerHTML = `
        <div class="empty-state">
            <strong>AI diagnostic analysis running</strong>
            <span>Processing the supplied sensor values...</span>
        </div>
    `;

    try {
        const result = await apiRequest(API.predict, {
            method: "POST",
            body: values
        });

        renderDiagnosticResult(result);
        await loadDiagnosticHistory();

        showToast("Diagnostic analysis completed.", "success");

    } catch (error) {
        resultContainer.innerHTML = `
            <div class="empty-state">
                <strong>Diagnostic request failed</strong>
                <span>${escapeHTML(error.message)}</span>
            </div>
        `;

        showToast(error.message, "error");

    } finally {
        setButtonLoading(button, false);
    }
}

function renderDiagnosticResult(data = {}) {
    const container = getElement("predictionResult");

    if (!container) return;

    const prediction = firstDefined(data, [
        "prediction",
        "predicted_class",
        "result",
        "fault"
    ]);

    const confidence = firstDefined(data, [
        "confidence",
        "probability",
        "score"
    ]);

    const explanation = firstDefined(data, [
        "explanation",
        "message",
        "description",
        "recommendation"
    ], "");

    container.innerHTML = `
        <div style="padding:18px;">
            <div class="eyebrow">DIAGNOSTIC RESULT</div>

            <h2 style="color:var(--cyan);font-size:20px;margin-bottom:12px;">
                ${escapeHTML(prediction)}
            </h2>

            <div class="info-row">
                <span>Confidence / Score</span>
                <strong>${escapeHTML(confidence)}</strong>
            </div>

            <p style="margin-top:14px;color:var(--muted);line-height:1.8;">
                ${escapeHTML(explanation)}
            </p>
        </div>
    `;
}

async function loadDiagnosticHistory() {
    const data = await apiRequest(API.diagnosticHistory);

    state.diagnostics = Array.isArray(data)
        ? data
        : data.history || data.records || [];

    const body = getElement("diagnosticHistoryBody");

    if (!body) return;

    body.innerHTML = state.diagnostics.length
        ? state.diagnostics.map(item => `
            <tr>
                <td>${escapeHTML(formatDate(item.timestamp || item.date))}</td>
                <td>${escapeHTML(item.prediction || item.result || "—")}</td>
                <td>${escapeHTML(item.confidence ?? "—")}</td>
                <td>${escapeHTML(item.status || "Completed")}</td>
            </tr>
        `).join("")
        : `<tr><td colspan="4" class="table-empty">No diagnostic history available.</td></tr>`;
}


/* ============================================================
   10. CHART.JS HELPERS
   ============================================================ */

function createChart(id, config) {
    const canvas = getElement(id);

    if (!canvas || typeof Chart === "undefined") return null;

    if (state.charts[id]) {
        state.charts[id].destroy();
    }

    const context = canvas.getContext("2d");

    state.charts[id] = new Chart(context, {
        ...config,

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: {
                        color: "#a9bfd5",
                        font: { size: 10 }
                    }
                },

                ...(config.options?.plugins || {})
            },

            scales: {
                x: {
                    ticks: { color: "#8293ac" },
                    grid: { color: "rgba(148,177,215,.07)" },
                    ...(config.options?.scales?.x || {})
                },

                y: {
                    ticks: { color: "#8293ac" },
                    grid: { color: "rgba(148,177,215,.07)" },
                    ...(config.options?.scales?.y || {})
                },

                ...(config.options?.scales || {})
            },

            ...(config.options || {})
        }
    });

    return state.charts[id];
}

function extractChartData(data, labelKeys, valueKeys) {
    const items = Array.isArray(data)
        ? data
        : data.items || data.data || data.results || [];

    return {
        labels: items.map(item =>
            firstDefined(item, labelKeys, "Unknown")
        ),

        values: items.map(item =>
            Number(firstDefined(item, valueKeys, 0)) || 0
        )
    };
}


/* ============================================================
   11. ADVANCED ANALYTICS
   ============================================================ */


async function loadAnalytics() {
    const results = await Promise.all([
        apiRequest(API.evaluation).catch(() => ({})),
        apiRequest(API.featureImportance).catch(() => []),
        apiRequest(API.sensorHealth).catch(() => []),
        apiRequest(API.anomalies).catch(() => []),
        apiRequest(API.correlations).catch(() => []),
        apiRequest(API.trends).catch(() => []),
        apiRequest(API.profile).catch(() => []),
        apiRequest(API.classMetrics).catch(() => [])
    ]);

    const [
        evaluationResponse, importanceResponse, healthResponse,
        anomaliesResponse, correlationsResponse, trendsResponse,
        profileResponse, classResponse
    ] = results;

    const evaluation = unwrapApiData(evaluationResponse) || {};
    const importance = unwrapApiData(importanceResponse) || [];
    const health = unwrapApiData(healthResponse) || [];
    const anomalies = unwrapApiData(anomaliesResponse) || {};
    const correlations = unwrapApiData(correlationsResponse) || {};
    const trends = unwrapApiData(trendsResponse) || {};
    const profile = unwrapApiData(profileResponse) || {};
    const classMetrics = unwrapApiData(classResponse) || [];

    renderFeatureImportance(importance);
    renderClassDistribution(classMetrics);
    renderSensorTrends(trends);
    renderSensorHealth(health);
    renderAnomalies(anomalies);
    renderCorrelations(correlations);
    renderEvaluation(evaluation);
    renderProfile(profile);
}

function renderFeatureImportance(data) {
    const chartData = extractChartData(
        data,
        ["feature", "name", "sensor"],
        ["importance", "value", "score"]
    );

    createChart("featureImportanceChart", {
        type: "bar",

        data: {
            labels: chartData.labels,

            datasets: [{
                label: "Feature importance",
                data: chartData.values,
                backgroundColor: "rgba(54,217,237,.65)",
                borderColor: "#36d9ed",
                borderWidth: 1,
                borderRadius: 5
            }]
        },

        options: {
            indexAxis: "y",

            plugins: {
                legend: { display: false }
            }
        }
    });
}


function renderClassDistribution(data) {
    data = unwrapApiData(data) || [];
    const chartData = extractChartData(
        data,
        ["class", "class_name", "label", "name"],
        ["count", "records", "value"]
    );

    createChart("classDistributionChart", {
        type: "doughnut",
        data: {
            labels: chartData.labels,
            datasets: [{
                data: chartData.values,
                backgroundColor: [
                    "#36d9ed", "#4b9eff", "#a78bfa",
                    "#35d69a", "#ffad66", "#ff6b78"
                ],
                borderColor: "#0a1728",
                borderWidth: 3
            }]
        },
        options: {
            plugins: { legend: { position: "bottom" } }
        }
    });
}


function renderSensorTrends(data) {
    data = unwrapApiData(data) || {};

    const labels = Array.isArray(data.labels) ? data.labels : [];
    const palette = [
        "#36d9ed", "#4b9eff", "#a78bfa",
        "#35d69a", "#ffad66"
    ];

    let datasets = [];

    // Current API format: series is an object whose keys are sensor names.
    if (data.series && !Array.isArray(data.series) &&
        typeof data.series === "object") {
        datasets = Object.entries(data.series).slice(0, 5).map(
            ([name, values], index) => ({
                label: name,
                data: Array.isArray(values) ? values : [],
                borderColor: palette[index],
                backgroundColor: palette[index],
                tension: .3,
                pointRadius: 0,
                borderWidth: 2
            })
        );
    } else if (Array.isArray(data.series) && data.series.length) {
        // Compatibility with the earlier array-based API format.
        datasets = data.series.slice(0, 5).map((item, index) => ({
            label: item.name || item.sensor || item.feature || `Sensor ${index + 1}`,
            data: Array.isArray(item.values)
                ? item.values
                : (Array.isArray(item.data) ? item.data : []),
            borderColor: palette[index],
            backgroundColor: palette[index],
            tension: .3,
            pointRadius: 0,
            borderWidth: 2
        }));
    } else {
        const items = Array.isArray(data.trends) ? data.trends : [];
        if (items.length) {
            const keys = Object.keys(items[0]).filter(key =>
                !["timestamp", "time", "date", "label"].includes(key) &&
                typeof items[0][key] === "number"
            );

            datasets = keys.slice(0, 5).map((key, index) => ({
                label: key,
                data: items.map(item => item[key]),
                borderColor: palette[index],
                backgroundColor: palette[index],
                tension: .3,
                pointRadius: 0,
                borderWidth: 2
            }));
        }
    }

    const chartLabels = labels.length
        ? labels
        : (datasets[0]?.data || []).map((_, index) => `Sample ${index + 1}`);

    createChart("sensorTrendsChart", {
        type: "line",
        data: { labels: chartLabels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { title: { display: true, text: "Dataset row number" } },
                y: { title: { display: true, text: "Recorded sensor value" } }
            }
        }
    });
}


function renderSensorHealth(data) {
    data = unwrapApiData(data) || [];
    const container = getElement("sensorHealthAnalytics");
    if (!container) return;

    const items = Array.isArray(data)
        ? data
        : (data.sensors || data.health || []);

    container.innerHTML = items.length
        ? items.map(item => `
            <div class="info-row">
                <span>${escapeHTML(item.sensor || item.name || item.feature || "Sensor")}</span>
                <strong>${escapeHTML(
                    item.status || item.health ||
                    (item.score !== undefined ? `${item.score}` : "?")
                )}</strong>
            </div>
        `).join("")
        : `<div class="empty-state">Sensor health analytics unavailable.</div>`;
}


function renderAnomalies(data) {
    data = unwrapApiData(data) || {};

    const items = Array.isArray(data)
        ? data
        : (data.records || data.anomalies || []);

    const total = Number.isFinite(Number(data.total_anomalies))
        ? Number(data.total_anomalies)
        : items.length;

    setText(
        "anomalySummary",
        `${total} statistical outlier flags ? ${items.length} records displayed`
    );

    const body = getElement("anomalyTableBody");
    if (!body) return;

    body.innerHTML = items.length
        ? items.map(item => {
            const sensors = Array.isArray(item.flagged_sensors)
                ? item.flagged_sensors.join(", ")
                : (item.sensor || item.feature || "?");

            const rowNumber = item.row_number ?? "?";
            const count = item.flagged_sensor_count ?? "?";
            const label = item.recorded_label ?? "?";

            return `
                <tr>
                    <td>${escapeHTML(rowNumber)}</td>
                    <td>${escapeHTML(count)}</td>
                    <td>${escapeHTML(sensors)}</td>
                    <td>${escapeHTML(label)}</td>
                </tr>`;
        }).join("")
        : `<tr><td colspan="4" class="table-empty">No anomaly records returned.</td></tr>`;
}


function renderCorrelations(data) {
    data = unwrapApiData(data) || {};

    const items = Array.isArray(data)
        ? data
        : (data.pairs || data.correlations || data.records || []);

    const body = getElement("correlationTableBody");
    if (!body) return;

    body.innerHTML = items.length
        ? items.map(item => {
            const correlation = Number(item.correlation);
            const correlationText = Number.isFinite(correlation)
                ? correlation.toFixed(4)
                : (item.value ?? "?");

            return `
                <tr>
                    <td>${escapeHTML(item.sensor_a || item.feature_1 || item.sensor_1 || "?")}</td>
                    <td>${escapeHTML(item.sensor_b || item.feature_2 || item.sensor_2 || "?")}</td>
                    <td>${escapeHTML(correlationText)}</td>
                    <td>${escapeHTML(item.strength || "?")}</td>
                </tr>`;
        }).join("")
        : `<tr><td colspan="4" class="table-empty">No correlation data available.</td></tr>`;
}


function renderEvaluation(data = {}) {
    data = unwrapApiData(data) || {};
    const body = getElement("modelComparisonTable");

    if (body) {
        const entries = Object.entries(data).filter(
            ([key, value]) =>
                key !== "confusion_matrix" &&
                key !== "confusionMatrix" &&
                key !== "classification_report" &&
                (typeof value === "number" || typeof value === "string")
        );

        body.innerHTML = entries.length
            ? entries.map(([name, value]) => `
                <tr>
                    <td>${escapeHTML(name.replaceAll("_", " "))}</td>
                    <td>${escapeHTML(value)}</td>
                </tr>
            `).join("")
            : `<tr><td colspan="2" class="table-empty">No evaluation metrics available.</td></tr>`;
    }

    const matrix = data.confusion_matrix || data.confusionMatrix;
    const container = getElement("confusionMatrix");

    if (container && Array.isArray(matrix)) {
        container.innerHTML = `
            <table class="engineering-table">
                <tbody>
                    ${matrix.map(row => `
                        <tr>${row.map(value =>
                            `<td>${escapeHTML(value)}</td>`
                        ).join("")}</tr>
                    `).join("")}
                </tbody>
            </table>
        `;
    }
}


function renderProfile(data) {
    data = unwrapApiData(data) || {};
    const body = getElement("datasetProfileTableBody");
    if (!body) return;

    const profile = Array.isArray(data)
        ? data
        : (data.fields || data.profile || data.columns || []);

    body.innerHTML = profile.length
        ? profile.map(item => `
            <tr>
                <td>${escapeHTML(item.name || item.column || item.feature || "?")}</td>
                <td>${escapeHTML(item.type || item.dtype || item.data_type || "?")}</td>
                <td>${escapeHTML(item.missing ?? item.missing_values ?? 0)}</td>
            </tr>
        `).join("")
        : `<tr><td colspan="3" class="table-empty">No dataset profile available.</td></tr>`;
}

/* ============================================================
   12. MAINTENANCE
   ============================================================ */


async function loadMaintenance() {
    const [recommendationsResponse, historyResponse] = await Promise.all([
        apiRequest(API.maintenanceRecommendations),
        apiRequest(API.maintenanceHistory)
    ]);

    const recommendations = unwrapApiData(recommendationsResponse) || {};
    const history = unwrapApiData(historyResponse) || {};

    renderMaintenanceRecommendations(recommendations);

    state.maintenance = Array.isArray(history)
        ? history
        : (history.records || history.history || []);

    renderMaintenanceHistory(state.maintenance);
}


function renderMaintenanceRecommendations(data) {
    data = unwrapApiData(data) || {};
    const container = getElement("maintenanceRecommendations");
    if (!container) return;

    const items = Array.isArray(data)
        ? data
        : (data.recommendations || data.items || []);

    container.innerHTML = items.length
        ? items.map(item => `
            <div class="sensor-card">
                <strong>${escapeHTML(item.area || item.title || item.component || "Maintenance review")}</strong>
                <small>${escapeHTML(item.action || item.description || item.recommendation || "Review the flagged dataset behaviour.")}</small>
                <small>${escapeHTML(item.reason || "")}</small>
                <small>Priority: ${escapeHTML(item.priority || "Not specified")}</small>
            </div>
        `).join("")
        : `<div class="empty-state">No maintenance recommendations available.</div>`;
}

function renderMaintenanceHistory(items = []) {
    const body = getElement("maintenanceHistoryBody");

    if (!body) return;

    body.innerHTML = items.length
        ? items.map(item => `
            <tr>
                <td>${escapeHTML(formatDate(item.date || item.timestamp || item.created_at))}</td>
                <td>${escapeHTML(item.title || "—")}</td>
                <td>${escapeHTML(item.component || "—")}</td>
                <td>${escapeHTML(item.priority || "—")}</td>
                <td>${escapeHTML(item.status || "—")}</td>
                <td>${escapeHTML(item.id ?? "—")}</td>
            </tr>
        `).join("")
        : `<tr><td colspan="6" class="table-empty">No maintenance records available.</td></tr>`;
}

async function createMaintenance(event) {
    if (event) event.preventDefault();

    const title = getElement("maintenanceTitle")?.value.trim();
    const description = getElement("maintenanceDescription")?.value.trim();
    const priority = getElement("maintenancePriority")?.value;

    if (!title || !description || !priority) {
        showToast("Complete the maintenance form first.", "warning");
        return;
    }

    const button = $("#maintenanceForm button[type='submit']");

    setButtonLoading(button, true, "Saving...");

    try {
        await apiRequest(API.maintenanceRecords, {
            method: "POST",
            body: {
                title,
                description,
                priority
            }
        });

        getElement("maintenanceForm")?.reset();

        await loadMaintenance();

        showToast("Maintenance record saved.", "success");

    } catch (error) {
        showToast(`Maintenance save failed: ${error.message}`, "error");

    } finally {
        setButtonLoading(button, false);
    }
}


/* ============================================================
   13. SIMULATION
   ============================================================ */


async function loadSimulationStatus() {
    const response = await apiRequest(API.simulationStatus);
    const result = unwrapApiData(response) || {};

    state.simulation = result;

    setText("simulationStatus", firstDefined(result, [
        "status", "state", "message"
    ]));
    setText("simulationSampleCount", firstDefined(result, [
        "sample_count", "samples", "count"
    ]));
    setText("simulationLastGenerated", firstDefined(result, [
        "last_generated", "last_run", "timestamp"
    ]));
}


async function generateSimulationSample() {
    const button = getElement("generateSimulationSample");
    setButtonLoading(button, true, "Generating...");

    try {
        const response = await apiRequest(API.simulationSample, {
            method: "POST"
        });
        const result = unwrapApiData(response) || response;
        const output = getElement("simulationSampleOutput");

        if (output) {
            output.textContent = JSON.stringify(result, null, 2);
        }

        await loadSimulationStatus();
        showToast("Simulation sample generated.", "success");
    } catch (error) {
        showToast(`Simulation failed: ${error.message}`, "error");
    } finally {
        setButtonLoading(button, false);
    }
}

/* ============================================================
   14. SYSTEM LOGS
   ============================================================ */


async function loadSystemLogs() {
    const response = await apiRequest(API.logs);
    const result = unwrapApiData(response) || {};

    state.logs = Array.isArray(result)
        ? result
        : (result.logs || result.records || []);

    const body = getElement("systemLogsBody");
    if (!body) return;

    body.innerHTML = state.logs.length
        ? state.logs.map(log => `
            <tr>
                <td>${escapeHTML(formatDate(log.timestamp || log.date))}</td>
                <td>${escapeHTML(log.level || log.type || "INFO")}</td>
                <td>${escapeHTML(log.message || log.description || "?")}</td>
            </tr>
        `).join("")
        : `<tr><td colspan="3" class="table-empty">No system logs available.</td></tr>`;

    setText("systemLogSummary", state.logs.length);
}

/* ============================================================
   15. EXPORTS AND REPORTS
   ============================================================ */

async function downloadEndpoint(url, filename) {
    try {
        const response = await fetch(url);

        if (!response.ok) {
            throw new Error(`Export failed: ${response.status}`);
        }

        const blob = await response.blob();
        const objectURL = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = objectURL;
        link.download = filename;

        document.body.appendChild(link);
        link.click();
        link.remove();

        URL.revokeObjectURL(objectURL);

        showToast(`${filename} download started.`, "success");

    } catch (error) {
        showToast(error.message, "error");
    }
}

async function viewAdvancedReport() {
    try {
        const result = await apiRequest(API.advancedReport);

        const blob = new Blob(
            [JSON.stringify(result, null, 2)],
            { type: "application/json" }
        );

        const objectURL = URL.createObjectURL(blob);
        const link = document.createElement("a");

        link.href = objectURL;
        link.download = "AEROINTEL_Advanced_Report.json";

        document.body.appendChild(link);
        link.click();
        link.remove();

        URL.revokeObjectURL(objectURL);

        showToast("Advanced report exported.", "success");

    } catch (error) {
        showToast(`Report export failed: ${error.message}`, "error");
    }
}

function setupExports() {
    getElement("exportDataset")?.addEventListener("click", () => {
        downloadEndpoint(
            "/api/export/dataset",
            "AEROINTEL_Dataset.csv"
        );
    });

    getElement("exportModel")?.addEventListener("click", () => {
        downloadEndpoint(
            "/api/export/model",
            "AEROINTEL_Model.pkl"
        );
    });

    getElement("exportDiagnostics")?.addEventListener("click", () => {
        downloadEndpoint(
            "/api/export/diagnostics",
            "AEROINTEL_Diagnostics.csv"
        );
    });

    getElement("exportAdvancedReport")?.addEventListener(
        "click",
        viewAdvancedReport
    );
}


/* ============================================================
   16. THREE.JS ENGINE MODEL
   ============================================================ */

function initEngine3D() {
    const container = getElement("engine3dViewer");

    if (
        !container ||
        state.engine.initialized ||
        typeof THREE === "undefined"
    ) {
        return;
    }

    const engine = state.engine;

    const width = container.clientWidth || 700;
    const height = container.clientHeight || 430;

    engine.scene = new THREE.Scene();
    engine.scene.background = new THREE.Color("#091323");

    engine.camera = new THREE.PerspectiveCamera(
        45,
        width / height,
        0.1,
        1000
    );

    engine.camera.position.set(5, 3.5, 7);

    engine.renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true
    });

    engine.renderer.setPixelRatio(
        Math.min(window.devicePixelRatio || 1, 2)
    );

    engine.renderer.setSize(width, height);
    engine.renderer.outputEncoding = THREE.sRGBEncoding;

    container.innerHTML = "";
    container.appendChild(engine.renderer.domElement);

    if (THREE.OrbitControls) {
        engine.controls = new THREE.OrbitControls(
            engine.camera,
            engine.renderer.domElement
        );

        engine.controls.enableDamping = true;
        engine.controls.dampingFactor = .06;
        engine.controls.minDistance = 4;
        engine.controls.maxDistance = 14;
    }

    engine.scene.add(
        new THREE.AmbientLight(0x9bc9ed, 1.5)
    );

    const mainLight = new THREE.PointLight(
        0x36d9ed,
        2.2,
        30
    );

    mainLight.position.set(4, 6, 5);
    engine.scene.add(mainLight);

    const secondaryLight = new THREE.PointLight(
        0x8274ff,
        1.4,
        25
    );

    secondaryLight.position.set(-5, -2, -4);
    engine.scene.add(secondaryLight);

    const engineGroup = new THREE.Group();

    engine.scene.add(engineGroup);

    createEngineComponent(
        engineGroup, "Intake", 0x4b9eff, -2.5, .65, 1
    );

    createEngineComponent(
        engineGroup, "Compressor", 0x36d9ed, -1.2, .9, 1.2
    );

    createEngineComponent(
        engineGroup, "Combustion Chamber", 0xffad66, .25, 1.15, 1.1
    );

    createEngineComponent(
        engineGroup, "Turbine", 0xa78bfa, 1.7, .95, 1.2
    );

    createEngineComponent(
        engineGroup, "Exhaust", 0x35d69a, 3, .65, .95
    );

    const shaftGeometry = new THREE.CylinderGeometry(
        .12,
        .12,
        6.3,
        24
    );

    const shaftMaterial = new THREE.MeshStandardMaterial({
        color: 0xb6c8dc,
        metalness: .85,
        roughness: .25
    });

    const shaft = new THREE.Mesh(
        shaftGeometry,
        shaftMaterial
    );

    shaft.rotation.z = Math.PI / 2;

    engineGroup.add(shaft);

    // Compressor and turbine rotor blade rows.
    engine.rotorGroups = [];

    [
        { x: -1.2, count: 12, color: 0x8be9f4, direction: 1 },
        { x: 1.7, count: 10, color: 0xc4b5fd, direction: -1 }
    ].forEach(spec => {
        const rotor = new THREE.Group();
        rotor.position.x = spec.x;

        for (let i = 0; i < spec.count; i++) {
            const angle = (i / spec.count) * Math.PI * 2;
            const bladeGeometry = new THREE.BoxGeometry(.52, .075, .19);
            const bladeMaterial = new THREE.MeshStandardMaterial({
                color: spec.color,
                metalness: .82,
                roughness: .24
            });

            const blade = new THREE.Mesh(bladeGeometry, bladeMaterial);
            const radius = .56;

            blade.position.y = Math.cos(angle) * radius;
            blade.position.z = Math.sin(angle) * radius;
            blade.rotation.x = angle;

            rotor.add(blade);
        }

        rotor.userData.rotationDirection = spec.direction;
        engineGroup.add(rotor);
        engine.rotorGroups.push(rotor);
    });

    // Conceptual combustion glow inside the combustor stage.
    const combustionGlow = new THREE.Mesh(
        new THREE.SphereGeometry(.43, 24, 16),
        new THREE.MeshBasicMaterial({
            color: 0xff8a32,
            transparent: true,
            opacity: .38,
            depthWrite: false
        })
    );

    combustionGlow.position.x = .25;
    engineGroup.add(combustionGlow);

    engine.combustionGlow = combustionGlow;

    engine.combustionLight = new THREE.PointLight(
        0xff762e,
        1.8,
        3.5
    );

    engine.combustionLight.position.set(.25, 0, 0);
    engineGroup.add(engine.combustionLight);

    // Moving particles represent airflow; they are illustrative, not CFD.
    engine.airflowParticles = [];

    const airflowMaterial = new THREE.MeshBasicMaterial({
        color: 0x53dfff
    });

    for (let i = 0; i < 34; i++) {
        const particle = new THREE.Mesh(
            new THREE.SphereGeometry(.035, 8, 8),
            airflowMaterial
        );

        particle.position.set(
            -3.35 + Math.random() * 6.7,
            (Math.random() - .5) * .42,
            (Math.random() - .5) * .42
        );

        particle.userData.speed = .018 + Math.random() * .025;
        engineGroup.add(particle);
        engine.airflowParticles.push(particle);
    }

    engineGroup.rotation.z = Math.PI / 2;

    engine.scene.add(
        new THREE.GridHelper(12, 24, 0x1d5d80, 0x14283e)
    );

    engine.engineGroup = engineGroup;
    engine.initialized = true;

    const loading = getElement("engine3dLoading");

    if (loading) {
        loading.style.display = "none";
    }

    setupEngineInteractions();
    animateEngine();

    if ("ResizeObserver" in window) {
        const observer = new ResizeObserver(() => {
            resizeEngine();
        });

        observer.observe(container);
        engine.resizeObserver = observer;

    } else {
        window.addEventListener("resize", resizeEngine);
    }
}

function createEngineComponent(
    group,
    name,
    color,
    x,
    radius,
    length
) {
    const geometry = new THREE.CylinderGeometry(
        radius * .65,
        radius,
        length,
        32,
        1,
        false
    );

    const material = new THREE.MeshStandardMaterial({
        color,
        metalness: .72,
        roughness: .3,
        wireframe: false
    });

    const mesh = new THREE.Mesh(geometry, material);

    mesh.position.x = x;
    mesh.rotation.z = Math.PI / 2;

    mesh.userData.baseX = x;
    mesh.userData.componentName = name;
    mesh.userData.originalColor = color;

    group.add(mesh);

    state.engine.components[name] = mesh;

    return mesh;
}

function animateEngine() {
    const engine = state.engine;

    if (!engine.initialized) return;

    engine.animationFrame = requestAnimationFrame(animateEngine);

    if (engine.controls) {
        engine.controls.update();
    }

    if (engine.animationEnabled) {
        engine.rotorGroups.forEach(rotor => {
            rotor.rotation.x += .035 * rotor.userData.rotationDirection;
        });

        if (engine.combustionGlow) {
            const pulse = 0.34 + Math.sin(performance.now() * .004) * .08;
            engine.combustionGlow.material.opacity = pulse;
        }

        if (engine.combustionLight) {
            engine.combustionLight.intensity =
                1.6 + Math.sin(performance.now() * .004) * .25;
        }
    }

    engine.airflowParticles.forEach(particle => {
        particle.visible = engine.airflowEnabled;

        if (engine.airflowEnabled && engine.animationEnabled) {
            particle.position.x += particle.userData.speed;

            if (particle.position.x > 3.45) {
                particle.position.x = -3.45;
                particle.position.y = (Math.random() - .5) * .42;
                particle.position.z = (Math.random() - .5) * .42;
            }
        }
    });

    engine.renderer.render(
        engine.scene,
        engine.camera
    );
}

function toggleEngineExploded() {
    const engine = state.engine;
    if (!engine.initialized) return;

    engine.exploded = !engine.exploded;

    const offsets = {
        "Intake": -0.38,
        "Compressor": -0.18,
        "Combustion Chamber": 0,
        "Turbine": 0.18,
        "Exhaust": 0.38
    };

    Object.entries(engine.components).forEach(([name, component]) => {
        component.position.x =
            component.userData.baseX +
            (engine.exploded ? (offsets[name] || 0) : 0);
    });

    const button = getElement("engine3dExploded");
    if (button) {
        button.innerHTML = engine.exploded
            ? '<i class="fa-solid fa-compress"></i> Assemble View'
            : '<i class="fa-solid fa-expand"></i> Exploded View';
    }

    showToast(
        engine.exploded
            ? "Exploded assembly view enabled."
            : "Engine assembly restored.",
        "info"
    );
}

function toggleEngineCutaway() {
    const engine = state.engine;
    if (!engine.initialized) return;

    engine.cutaway = !engine.cutaway;

    Object.values(engine.components).forEach(component => {
        component.material.transparent = engine.cutaway;
        component.material.opacity = engine.cutaway ? 0.24 : 1;
        component.material.depthWrite = !engine.cutaway;
        component.material.needsUpdate = true;
    });

    const button = getElement("engine3dCutaway");
    if (button) {
        button.innerHTML = engine.cutaway
            ? '<i class="fa-solid fa-eye-slash"></i> Solid Casing'
            : '<i class="fa-solid fa-eye"></i> Cutaway';
    }

    showToast(
        engine.cutaway
            ? "Conceptual cutaway mode enabled."
            : "Solid casing restored.",
        "info"
    );
}

function toggleEngineAnimation() {
    const engine = state.engine;
    if (!engine.initialized) return;

    engine.animationEnabled = !engine.animationEnabled;

    const button = getElement("engine3dAnimation");
    if (button) {
        button.innerHTML = engine.animationEnabled
            ? '<i class="fa-solid fa-pause"></i> Pause Animation'
            : '<i class="fa-solid fa-play"></i> Resume Animation';
    }

    showToast(
        engine.animationEnabled ? "Engine animation resumed." : "Engine animation paused.",
        "info"
    );
}

function toggleEngineAirflow() {
    const engine = state.engine;
    if (!engine.initialized) return;

    engine.airflowEnabled = !engine.airflowEnabled;

    engine.airflowParticles.forEach(particle => {
        particle.visible = engine.airflowEnabled;
    });

    const button = getElement("engine3dAirflow");
    if (button) {
        button.innerHTML = engine.airflowEnabled
            ? '<i class="fa-solid fa-wind"></i> Airflow: On'
            : '<i class="fa-solid fa-wind"></i> Airflow: Off';
    }

    showToast(
        engine.airflowEnabled ? "Illustrative airflow enabled." : "Illustrative airflow hidden.",
        "info"
    );
}

function resizeEngine() {
    const engine = state.engine;
    const container = getElement("engine3dViewer");

    if (!engine.initialized || !container) return;

    const width = container.clientWidth;
    const height = container.clientHeight;

    if (!width || !height) return;

    engine.camera.aspect = width / height;
    engine.camera.updateProjectionMatrix();

    engine.renderer.setSize(width, height);
}

function resetEngineView() {
    const engine = state.engine;

    if (!engine.initialized) return;

    engine.camera.position.set(5, 3.5, 7);

    if (engine.controls) {
        engine.controls.target.set(0, 0, 0);
        engine.controls.update();
    }

    showToast("3D engine view reset.", "success");
}

function toggleEngineWireframe() {
    const engine = state.engine;

    if (!engine.initialized) return;

    engine.wireframe = !engine.wireframe;

    Object.values(engine.components).forEach(component => {
        component.material.wireframe = engine.wireframe;
    });

    engine.rotorGroups.forEach(rotor => {
        rotor.traverse(object => {
            if (object.isMesh && object.material) {
                object.material.wireframe = engine.wireframe;
            }
        });
    });

    showToast(
        engine.wireframe
            ? "Wireframe mode enabled."
            : "Solid model mode enabled.",
        "info"
    );
}

function setupEngineInteractions() {
    const engine = state.engine;
    const container = getElement("engine3dViewer");

    if (!container) return;

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    container.addEventListener("click", event => {
        const rect = container.getBoundingClientRect();

        pointer.x =
            ((event.clientX - rect.left) / rect.width) * 2 - 1;

        pointer.y =
            -((event.clientY - rect.top) / rect.height) * 2 + 1;

        raycaster.setFromCamera(pointer, engine.camera);

        const objects = Object.values(engine.components);
        const hits = raycaster.intersectObjects(objects);

        if (!hits.length) return;

        const selected = hits[0].object;

        showEngineComponent(selected.userData.componentName);
    });

    const select = getElement("engineComponentSelect");

    if (select) {
        select.innerHTML = `
            <option value="">Select engine component</option>
            ${Object.keys(engine.components).map(name => `
                <option value="${escapeHTML(name)}">${escapeHTML(name)}</option>
            `).join("")}
        `;

        select.addEventListener("change", () => {
            if (select.value) {
                showEngineComponent(select.value);
            }
        });
    }
}

function showEngineComponent(name) {
    const engine = state.engine;
    const component = engine.components[name];

    if (!component) return;

    const componentDetails = {
        "Intake": {
            title: "Air Intake",
            purpose: "Guides incoming atmospheric air into the engine with controlled flow and minimal inlet losses.",
            principle: "The inlet captures and conditions the incoming airflow before it reaches the compressor. Inlet geometry and operating conditions influence pressure recovery and flow uniformity.",
            engineering: "Important considerations include inlet pressure recovery, distortion, separation, and foreign-object damage."
        },
        "Compressor": {
            title: "Compressor",
            purpose: "Raises the pressure of incoming air before combustion.",
            principle: "Rotating blades add energy to the airflow. Successive compressor stages increase air pressure, while stator vanes redirect the flow between rotor stages.",
            engineering: "Important considerations include pressure ratio, compressor efficiency, surge margin, stall, blade loading, and vibration."
        },
        "Combustion Chamber": {
            title: "Combustion Chamber",
            purpose: "Mixes compressed air with fuel and releases chemical energy through controlled combustion.",
            principle: "Fuel is injected and mixed with a portion of the compressed air. A stable flame releases heat, raising the temperature and energy of the gas stream.",
            engineering: "Important considerations include flame stability, fuel-air mixing, pressure loss, combustion efficiency, and turbine-inlet temperature limits."
        },
        "Turbine": {
            title: "Turbine",
            purpose: "Extracts energy from hot combustion gases to drive the compressor and other engine systems.",
            principle: "Hot gases expand through stationary nozzle guide vanes and rotating turbine blades. The rotor converts part of the gas energy into shaft power.",
            engineering: "Important considerations include blade cooling, thermal stress, creep, material limits, aerodynamic efficiency, and rotor vibration."
        },
        "Exhaust": {
            title: "Exhaust",
            purpose: "Directs the remaining gas flow out of the engine.",
            principle: "The exhaust system guides the turbine discharge. In a turbofan, the nozzle arrangement also interacts with the bypass stream and contributes to thrust generation.",
            engineering: "Important considerations include nozzle pressure ratio, exhaust temperature, flow losses, noise, and thrust performance."
        }
    };

    const detail = componentDetails[name] || {
        title: name,
        purpose: "This is an engine component represented in the current conceptual 3D visualization.",
        principle: "Its exact design and operating characteristics depend on the specific engine architecture.",
        engineering: "Consult the relevant engine design documentation for verified component specifications."
    };

    Object.values(engine.components).forEach(item => {
        if (item.material && item.material.emissive) {
            item.material.emissive.setHex(0x000000);
        }
    });

    if (component.material && component.material.emissive) {
        component.material.emissive.setHex(0x164d65);
    }

    engine.selectedComponent = name;

    const select = getElement("engineComponentSelect");
    if (select) select.value = name;

    const panel = getElement("engineComponentInfo");

    if (panel) {
        const safe = value => typeof escapeHTML === "function"
            ? escapeHTML(value)
            : String(value).replace(/[&<>"']/g, char => ({
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;"
            }[char]));

        panel.innerHTML = `
            <div class="engine-inspector-card">
                <div class="engine-inspector-eyebrow">ENGINE COMPONENT INSPECTOR</div>
                <h3>${safe(detail.title)}</h3>

                <div class="engine-inspector-block">
                    <span class="engine-inspector-label">FUNCTION</span>
                    <p>${safe(detail.purpose)}</p>
                </div>

                <div class="engine-inspector-block">
                    <span class="engine-inspector-label">WORKING PRINCIPLE</span>
                    <p>${safe(detail.principle)}</p>
                </div>

                <div class="engine-inspector-block">
                    <span class="engine-inspector-label">ENGINEERING CONSIDERATIONS</span>
                    <p>${safe(detail.engineering)}</p>
                </div>

                <div class="engine-inspector-disclaimer">
                    Conceptual engineering overview. Values and descriptions are not
                    specific to a certified engine model.
                </div>
            </div>
        `;
    }

    showToast(`${detail.title} selected.`, "info");
}


/* ============================================================
   17. NAVIGATION
   ============================================================ */

function setupNavigation() {
    const links = $$(".nav-link");

    links.forEach(link => {
        link.addEventListener("click", () => {
            links.forEach(item => item.classList.remove("active"));
            link.classList.add("active");
        });
    });

    const sections = $$("main section[id], .main-content section[id]");

    if (!("IntersectionObserver" in window)) return;

    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            if (!entry.isIntersecting) return;

            const id = entry.target.id;

            links.forEach(link => {
                link.classList.toggle(
                    "active",
                    link.getAttribute("href") === `#${id}`
                );
            });
        });
    }, {
        rootMargin: "-25% 0px -65% 0px"
    });

    sections.forEach(section => observer.observe(section));
}


/* ============================================================
   18. EVENT LISTENERS
   ============================================================ */

function setupEventListeners() {
    getElement("refreshButton")?.addEventListener(
        "click",
        refreshDashboard
    );

    getElement("trainModelButton")?.addEventListener(
        "click",
        trainModel
    );

    getElement("diagnosticForm")?.addEventListener(
        "submit",
        runDiagnostics
    );

    getElement("maintenanceForm")?.addEventListener(
        "submit",
        createMaintenance
    );

    getElement("generateSimulationSample")?.addEventListener(
        "click",
        generateSimulationSample
    );

    getElement("refreshLogsButton")?.addEventListener(
        "click",
        loadSystemLogs
    );

    getElement("engine3dReset")?.addEventListener(
        "click",
        resetEngineView
    );

    getElement("engine3dWireframe")?.addEventListener(
        "click",
        toggleEngineWireframe
    );

    getElement("engine3dExploded")?.addEventListener(
        "click",
        toggleEngineExploded
    );

    getElement("engine3dCutaway")?.addEventListener(
        "click",
        toggleEngineCutaway
    );

    getElement("engine3dAnimation")?.addEventListener(
        "click",
        toggleEngineAnimation
    );

    getElement("engine3dAirflow")?.addEventListener(
        "click",
        toggleEngineAirflow
    );

    getElement("clearLogsButton")?.addEventListener(
        "click",
        async () => {
            showToast(
                "Log clearing requires a backend clear-logs endpoint.",
                "warning"
            );
        }
    );

    setupExports();
}


/* ============================================================
   19. DASHBOARD REFRESH
   ============================================================ */

async function refreshDashboard() {
    showToast("Refreshing AEROINTEL dashboard...", "info");

    const tasks = [
        ["Overview", loadOverview],
        ["Dataset", loadDataset],
        ["Model", loadModelStatus],
        ["Diagnostics", loadDiagnosticHistory],
        ["Analytics", loadAnalytics],
        ["Maintenance", loadMaintenance],
        ["Simulation", loadSimulationStatus],
        ["Logs", loadSystemLogs]
    ];

    const results = await Promise.allSettled(
        tasks.map(async ([name, callback]) => {
            try {
                await callback();
                return name;
            } catch (error) {
                console.error(`${name} refresh failed:`, error);
                return null;
            }
        })
    );

    const successful = results.filter(
        result =>
            result.status === "fulfilled" &&
            result.value
    ).length;

    showToast(
        `Dashboard refresh completed: ${successful}/${tasks.length} sections loaded.`,
        successful ? "success" : "warning"
    );
}


/* ============================================================
   20. VOICE ASSISTANT — WEBRTC CONNECTION
   ============================================================ */


/* AEROINTEL_BROWSER_VOICE_PATCH
   Browser speech recognition + Gemini chat + browser speech synthesis.
   The Flask Gemini chat route remains the response engine.
*/

function setVoiceStatus(message) {
    setText("aiVoiceStatus", message);
    setText("aiConnectionStatus", message);
}

function setVoiceActive(active) {
    state.voice.active = active;
    getElement("aeroAssistant")?.classList.toggle("voice-active", active);
}

function getSpeechRecognitionConstructor() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function startBrowserRecognition(voice) {
    const recognition = voice.recognition;

    if (!recognition || !voice.active || voice.muted || voice.speaking || voice.processing) {
        return;
    }

    try {
        recognition.start();
    } catch (error) {
        if (error.name !== "InvalidStateError") {
            console.warn("Speech recognition start failed:", error);
            setVoiceStatus("MICROPHONE START FAILED");
        }
    }
}

async function startVoiceAssistant() {
    const voice = state.voice;

    if (voice.active) return;

    const Recognition = getSpeechRecognitionConstructor();

    if (!Recognition) {
        setVoiceStatus("SPEECH RECOGNITION UNSUPPORTED");
        showToast("Use the latest Chrome or Edge browser for voice input.", "error");
        return;
    }

    if (!("speechSynthesis" in window)) {
        setVoiceStatus("VOICE OUTPUT UNSUPPORTED");
        showToast("Your browser does not support speech synthesis.", "error");
        return;
    }

    const button = getElement("aiVoiceStart");

    try {
        voice.active = true;
        voice.muted = false;
        voice.speaking = false;
        voice.processing = false;

        setVoiceActive(true);
        setVoiceStatus("INITIALIZING AEROINTEL VOICE...");

        if (button) {
            button.disabled = true;
            button.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Initializing';
        }

        const recognition = new Recognition();
        voice.recognition = recognition;

        recognition.lang = "en-IN";
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.maxAlternatives = 1;

        recognition.onstart = () => {
            if (!voice.active) return;
            setVoiceStatus("LISTENING ? SPEAK NOW");
        };

        recognition.onresult = event => {
            if (!voice.active || voice.muted) return;

            const result = event.results?.[event.resultIndex];
            const transcript = String(result?.[0]?.transcript || "").trim();

            if (!transcript) return;

            voice.processing = true;
            setText("aiTranscript", transcript);
            setVoiceStatus("PROCESSING WITH GEMINI...");

            sendAssistantMessage(transcript, true);
        };

        recognition.onerror = event => {
            console.error("Browser speech recognition error:", event.error);

            if (event.error === "not-allowed" || event.error === "service-not-allowed") {
                setVoiceStatus("MICROPHONE PERMISSION DENIED");
                showToast("Allow microphone access in your browser settings.", "error");
                stopVoiceAssistant();
                return;
            }

            if (event.error === "network") {
                setVoiceStatus("SPEECH SERVICE NETWORK ERROR");
                showToast("Browser speech recognition network service is unavailable.", "error");
                return;
            }

            if (event.error !== "no-speech" && event.error !== "aborted") {
                setVoiceStatus("SPEECH RECOGNITION ERROR");
                showToast(`Speech recognition: ${event.error}`, "warning");
            }
        };

        recognition.onend = () => {
            if (!voice.active || voice.muted) return;

            if (!voice.speaking && !voice.processing) {
                window.setTimeout(() => {
                    startBrowserRecognition(voice);
                }, 350);
            }
        };

        if (button) {
            button.disabled = false;
            button.innerHTML = '<i class="fa-solid fa-microphone"></i> Connected';
        }

        setVoiceStatus("AEROINTEL VOICE READY");
        showToast("Gemini-powered voice assistant initialized.", "success");

        startBrowserRecognition(voice);

    } catch (error) {
        console.error("AEROINTEL browser voice startup:", error);
        await stopVoiceAssistant();
        setVoiceStatus("VOICE UNAVAILABLE");
        showToast(`Voice initialization failed: ${error.message}`, "error");
    }
}

function handleRealtimeEvent(event) {
    if (!event?.type) return;

    switch (event.type) {
        case "input_audio_buffer.speech_started":
            setVoiceStatus("LISTENING ? SPEAK NOW");
            break;

        case "input_audio_buffer.speech_stopped":
            setVoiceStatus("PROCESSING QUESTION...");
            break;

        case "conversation.item.input_audio_transcription.completed": {
            const transcript = String(event.transcript || "").trim();
            if (transcript) {
                setText("aiTranscript", transcript);
                appendAIMessage(transcript, "user");
            }
            break;
        }

        case "response.output_audio_transcript.done":
        case "response.audio_transcript.done": {
            const transcript = String(event.transcript || "").trim();
            if (transcript) appendAIMessage(transcript, "assistant");
            setVoiceStatus("AEROINTEL VOICE CONNECTED");
            break;
        }

        case "response.created":
            setVoiceStatus("AEROINTEL IS RESPONDING...");
            break;

        case "response.done":
            setVoiceStatus("AEROINTEL VOICE CONNECTED");
            break;

        case "error": {
            const detail = event.error?.message || event.message || "Realtime service error.";
            console.error("Realtime service error:", event);
            setVoiceStatus("VOICE SERVICE ERROR");
            showToast(detail, "error");
            break;
        }
    }
}

function speakAssistantReply(message) {
    const voice = state.voice;

    if (!voice.active || voice.muted || !("speechSynthesis" in window)) {
        return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(
        String(message || "").slice(0, 4000)
    );

    utterance.lang = "en-IN";
    utterance.rate = 1;
    utterance.pitch = 1;

    utterance.onstart = () => {
        voice.speaking = true;
        try {
            voice.recognition?.stop();
        } catch (_) {}
        setVoiceStatus("AEROINTEL AI SPEAKING");
    };

    utterance.onend = () => {
        voice.speaking = false;
        voice.processing = false;

        if (voice.active && !voice.muted) {
            setVoiceStatus("LISTENING ? SPEAK NOW");
            window.setTimeout(() => startBrowserRecognition(voice), 350);
        }
    };

    utterance.onerror = event => {
        voice.speaking = false;
        voice.processing = false;
        console.warn("Speech synthesis error:", event.error);

        if (voice.active && !voice.muted) {
            setVoiceStatus("VOICE OUTPUT UNAVAILABLE ? LISTENING");
            window.setTimeout(() => startBrowserRecognition(voice), 350);
        }
    };

    window.speechSynthesis.speak(utterance);
}

function toggleVoiceMute() {
    const voice = state.voice;

    if (!voice.active || !voice.recognition) {
        showToast("Start the voice assistant first.", "warning");
        return;
    }

    voice.muted = !voice.muted;

    if (voice.muted) {
        try { voice.recognition.stop(); } catch (_) {}
        try { window.speechSynthesis.cancel(); } catch (_) {}
        voice.speaking = false;
        setVoiceStatus("MICROPHONE MUTED");
    } else {
        voice.processing = false;
        setVoiceStatus("RESUMING VOICE...");
        startBrowserRecognition(voice);
    }

    const button = getElement("aiVoiceMute");

    if (button) {
        button.innerHTML = voice.muted
            ? '<i class="fa-solid fa-microphone-slash"></i> Unmute'
            : '<i class="fa-solid fa-volume-high"></i> Mute';
    }
}

async function stopVoiceAssistant() {
    const voice = state.voice;

    voice.active = false;
    voice.muted = false;
    voice.speaking = false;
    voice.processing = false;

    if (voice.recognition) {
        try {
            voice.recognition.onstart = null;
            voice.recognition.onend = null;
            voice.recognition.onerror = null;
            voice.recognition.onresult = null;
            voice.recognition.stop();
        } catch (_) {}

        voice.recognition = null;
    }

    try { window.speechSynthesis?.cancel(); } catch (_) {}

    if (voice.channel) {
        try { voice.channel.close(); } catch (_) {}
        voice.channel = null;
    }

    if (voice.pc) {
        try { voice.pc.close(); } catch (_) {}
        voice.pc = null;
    }

    if (voice.stream) {
        voice.stream.getTracks().forEach(track => {
            try { track.stop(); } catch (_) {}
        });
        voice.stream = null;
    }

    if (voice.audio) {
        try {
            voice.audio.pause();
            voice.audio.srcObject = null;
            voice.audio.remove();
        } catch (_) {}
        voice.audio = null;
    }

    setVoiceActive(false);
    setVoiceStatus("VOICE DISCONNECTED");

    const muteButton = getElement("aiVoiceMute");
    if (muteButton) {
        muteButton.innerHTML = '<i class="fa-solid fa-volume-high"></i> Mute';
    }

    const startButton = getElement("aiVoiceStart");
    if (startButton) {
        startButton.disabled = false;
        startButton.innerHTML = '<i class="fa-solid fa-microphone"></i> Start Voice';
    }
}

/* ============================================================
   21. AEROINTEL AI CHAT
   ============================================================ */

function appendAIMessage(message, role = "assistant") {
    const container = getElement("aiChatMessages");

    if (!container || !message) return;

    const item = document.createElement("div");

    item.className = `ai-message ${role === "user" ? "user" : ""}`;

    const avatar = document.createElement("div");

    avatar.className = "ai-message-avatar";
    avatar.textContent = role === "user" ? "U" : "AI";

    const content = document.createElement("div");

    content.className = "ai-message-content";

    const title = document.createElement("strong");

    title.textContent = role === "user"
        ? "OPERATOR"
        : "AEROINTEL AI";

    const paragraph = document.createElement("p");

    paragraph.textContent = message;

    content.appendChild(title);
    content.appendChild(paragraph);

    item.appendChild(avatar);
    item.appendChild(content);

    container.appendChild(item);

    container.scrollTop = container.scrollHeight;
}

/*
   Creates a compact snapshot of the loaded dashboard.
   The AI receives useful summaries rather than the entire dataset.
*/

function buildAssistantContext() {
    const overview = {
        ...(state.statistics || {}),
        ...(state.overview || {})
    };

    const dataset = state.dataset || {};
    const model = state.model || {};
    const validation = state.modelValidation || {};

    const recentDiagnostics = (state.diagnostics || [])
        .slice(0, 5)
        .map(item => ({
            timestamp: item.timestamp || item.date || null,
            prediction: item.prediction || item.result || null,
            confidence: item.confidence ?? null,
            status: item.status || null
        }));

    const maintenanceRecords = (state.maintenance || [])
        .slice(0, 5)
        .map(item => ({
            title: item.title || null,
            component: item.component || null,
            priority: item.priority || null,
            status: item.status || null
        }));

    const sensorNames = (state.sensors || [])
        .slice(0, 30)
        .map(sensor => {
            if (typeof sensor === "string") {
                return sensor;
            }

            return sensor.name ||
                sensor.feature ||
                sensor.sensor ||
                "Unknown sensor";
        });

    return {
        platform: "AEROINTEL Aerospace Engine Health Intelligence Platform",

        overview: {
            totalRecords: firstDefined(overview, [
                "total_records",
                "totalRecords",
                "records",
                "dataset_records"
            ]),

            sensorCount: firstDefined(overview, [
                "sensor_count",
                "sensorCount",
                "total_sensors",
                "features"
            ]),

            faultRecords: firstDefined(overview, [
                "fault_records",
                "faultRecords",
                "fault_count",
                "anomaly_count"
            ]),

            modelAccuracy: firstDefined(overview, [
                "accuracy",
                "model_accuracy",
                "modelAccuracy"
            ])
        },

        dataset: {
            name: firstDefined(dataset, [
                "name",
                "dataset_name",
                "filename"
            ]),

            rows: firstDefined(dataset, [
                "rows",
                "total_rows",
                "records"
            ]),

            columns: firstDefined(dataset, [
                "columns",
                "total_columns",
                "features"
            ]),

            targetVariable: firstDefined(dataset, [
                "target",
                "target_variable",
                "label_column"
            ]),

            missingValues: firstDefined(dataset, [
                "missing_values",
                "missing",
                "null_values"
            ]),

            sensors: sensorNames
        },

        model: {
            name: firstDefined(model, [
                "algorithm",
                "model_name",
                "name",
                "model"
            ]),

            status: firstDefined(model, [
                "status",
                "state",
                "message"
            ]),

            accuracy: firstDefined(model, [
                "accuracy",
                "model_accuracy"
            ]),

            trainingSamples: firstDefined(model, [
                "training_samples",
                "trainingSamples",
                "train_samples"
            ]),

            testingSamples: firstDefined(model, [
                "testing_samples",
                "testingSamples",
                "test_samples"
            ]),

            validation: {
                status: firstDefined(validation, [
                    "status",
                    "state"
                ]),

                accuracy: firstDefined(validation, [
                    "accuracy",
                    "validation_accuracy"
                ])
            }
        },

        recentDiagnostics,

        maintenance: maintenanceRecords,

        simulation: {
            status: firstDefined(state.simulation || {}, [
                "status",
                "state",
                "message"
            ]),

            sampleCount: firstDefined(state.simulation || {}, [
                "sample_count",
                "samples",
                "count"
            ])
        },

        contextNote:
            "This is the currently loaded AEROINTEL dashboard snapshot. " +
            "Use only supplied information when describing current platform " +
            "status. A value shown as — means information is unavailable. " +
            "Never invent sensor readings, aircraft operating conditions, " +
            "fault probabilities, or maintenance approvals."
    };
}


/* ============================================================
   SEND MESSAGE TO FLASK AI CHAT ENDPOINT
   ============================================================ */


async function sendAssistantMessage(messageOverride = null, speakReply = false) {
    const input = getElement("aiChatInput");
    const button = getElement("aiSendButton");

    if (!input || !button || button.disabled) return;

    const message = (
        typeof messageOverride === "string"
            ? messageOverride
            : input.value
    ).trim();

    if (!message) return;

    appendAIMessage(message, "user");

    if (typeof messageOverride !== "string") {
        input.value = "";
    }

    setButtonLoading(button, true, "Sending...");

    try {
        const context = buildAssistantContext();

        const result = await apiRequest(API.assistantChat, {
            method: "POST",
            body: {
                message,
                context
            }
        });

        if (!result || result.success !== true || !result.reply) {
            throw new Error(
                result?.error || "The assistant returned no response."
            );
        }

        appendAIMessage(result.reply, "assistant");

        if (speakReply) {
            speakAssistantReply(result.reply);
        }

    } catch (error) {
        console.error("AEROINTEL chat error:", error);

        appendAIMessage(
            `I couldn't process that request: ${error.message}`,
            "assistant"
        );

        showToast(error.message, "error");

        if (speakReply) {
            speakAssistantReply(
                "I could not process that request. Please check the assistant connection and try again."
            );
        }

    } finally {
        setButtonLoading(button, false);
    }
}

/* ============================================================
   ASSISTANT EVENT LISTENERS
   ============================================================ */

function setupAssistant() {
    getElement("aiSendButton")?.addEventListener(
        "click",
        sendAssistantMessage
    );

    getElement("aiChatInput")?.addEventListener(
        "keydown",
        event => {
            if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                sendAssistantMessage();
            }
        }
    );

    getElement("aiVoiceStart")?.addEventListener(
        "click",
        startVoiceAssistant
    );

    getElement("aiVoiceMute")?.addEventListener(
        "click",
        toggleVoiceMute
    );

    getElement("aiVoiceStop")?.addEventListener(
        "click",
        stopVoiceAssistant
    );

    getElement("aeroAssistantLauncher")?.addEventListener("click", () => {
        const section = getElement("aeroAssistantSection");

        if (!section) return;

        section.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

        section.classList.add("assistant-highlight");
        window.setTimeout(
            () => section.classList.remove("assistant-highlight"),
            1400
        );
    });

}


/* ============================================================
   22. APPLICATION INITIALIZATION
   ============================================================ */

async function initializeAEROINTEL() {
    console.log("AEROINTEL initializing...");

    updateClock();

    window.setInterval(updateClock, 1000);

    setupNavigation();
    setupEventListeners();
    setupAssistant();

    const connected = await checkBackend();

    if (!connected) {
        showToast(
            "Flask backend is not responding. Start the backend and refresh.",
            "error"
        );

        return;
    }

    await refreshDashboard();

    /*
       Initialize the 3D model after the engine section
       has a measurable width.
    */

    window.setTimeout(() => {
        initEngine3D();
        initEnginePhotoViewer();
    }, 300);

    console.log("AEROINTEL initialization complete.");
}


/* ============================================================
   DOM READY
   ============================================================ */

document.addEventListener(
    "DOMContentLoaded",
    initializeAEROINTEL
);


/* ============================================================
   END OF AEROINTEL FRONTEND CONTROLLER
   ============================================================ */


/* ============================================================
   XF9 PHOTOGRAPHIC INSPECTION VIEWER
   Two verified reference photographs; not a 360-degree scan.
   ============================================================ */

function initEnginePhotoViewer() {
    const stage = document.getElementById("xf9PhotoStage");
    const image = document.getElementById("xf9PhotoImage");

    if (!stage || !image || stage.dataset.initialized === "true") return;

    const leftButton = document.getElementById("xf9LeftView");
    const rightButton = document.getElementById("xf9RightView");
    const zoomInButton = document.getElementById("xf9ZoomIn");
    const zoomOutButton = document.getElementById("xf9ZoomOut");
    const zoomResetButton = document.getElementById("xf9ZoomReset");
    const viewLabel = document.getElementById("xf9PhotoViewLabel");

    const views = {
        left: {
            src: "/static/images/engine-xf9/xf9-full-left.jpg",
            label: "LEFT-SIDE REFERENCE VIEW",
            alt: "IHI XF9-1 cutaway display model, left-side view"
        },
        right: {
            src: "/static/images/engine-xf9/xf9-full-right.jpg",
            label: "RIGHT-SIDE REFERENCE VIEW",
            alt: "IHI XF9-1 cutaway display model, right-side view"
        }
    };

    let scale = 1;
    let offsetX = 0;
    let offsetY = 0;
    let dragging = false;
    let startX = 0;
    let startY = 0;

    function renderTransform() {
        image.style.transform =
            `translate(${offsetX}px, ${offsetY}px) scale(${scale})`;
    }

    function resetView() {
        scale = 1;
        offsetX = 0;
        offsetY = 0;
        renderTransform();
    }

    function setPhotoView(viewName) {
        const view = views[viewName];
        if (!view) return;

        image.src = view.src;
        image.alt = view.alt;
        viewLabel.textContent = view.label;
        resetView();
    }

    function changeZoom(amount) {
        scale = Math.min(4, Math.max(1, scale + amount));

        if (scale === 1) {
            offsetX = 0;
            offsetY = 0;
        }

        renderTransform();
    }

    leftButton?.addEventListener("click", () => setPhotoView("left"));
    rightButton?.addEventListener("click", () => setPhotoView("right"));
    zoomInButton?.addEventListener("click", () => changeZoom(0.25));
    zoomOutButton?.addEventListener("click", () => changeZoom(-0.25));
    zoomResetButton?.addEventListener("click", resetView);

    stage.addEventListener("wheel", event => {
        event.preventDefault();
        changeZoom(event.deltaY < 0 ? 0.15 : -0.15);
    }, { passive: false });

    stage.addEventListener("pointerdown", event => {
        if (scale <= 1) return;

        dragging = true;
        startX = event.clientX - offsetX;
        startY = event.clientY - offsetY;
        stage.classList.add("is-dragging");
        stage.setPointerCapture(event.pointerId);
    });

    stage.addEventListener("pointermove", event => {
        if (!dragging) return;

        offsetX = event.clientX - startX;
        offsetY = event.clientY - startY;
        renderTransform();
    });

    function stopDragging() {
        dragging = false;
        stage.classList.remove("is-dragging");
    }

    stage.addEventListener("pointerup", stopDragging);
    stage.addEventListener("pointercancel", stopDragging);
    stage.addEventListener("lostpointercapture", stopDragging);

    stage.dataset.initialized = "true";
    renderTransform();

    console.log("XF9 photographic inspection viewer initialized.");
}
