// ========================================
// EMOTION COLORS & CONFIGURATION
// ========================================
const emotionColors = {
    "Surprise": "#f59e0b",
    "Fear": "#8b5cf6",
    "Disgust": "#10b981",
    "Happiness": "#fbbf24",
    "Sadness": "#3b82f6",
    "Anger": "#ef4444",
    "Neutral": "#94a3b8"
};

// ========================================
// DOM ELEMENTS
// ========================================
const sidebar = document.querySelector('.sidebar');
const navItems = document.querySelectorAll('.nav-item');
const mobileMenuToggle = document.getElementById('mobile-menu-toggle');
const views = document.querySelectorAll('.view');

const modelSelect = document.getElementById('model-select');
const sidebarBadge = document.getElementById('sidebar-badge');
const themeToggleBtn = document.getElementById('theme-toggle');
const themeIcon = document.getElementById('theme-icon');

const dropZoneElement = document.getElementById("drop-zone");
const inputElement = document.getElementById("file-input");
const resultsContainer = document.getElementById("results-container");
const faceResultTemplate = document.getElementById("face-result-template");

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const overlayCanvas = document.getElementById('overlay-canvas');
const btnStartCamera = document.getElementById('btn-start-camera');
const btnCapture = document.getElementById('btn-capture');
const btnLiveMode = document.getElementById('btn-live-mode');
const btnStopCamera = document.getElementById('btn-stop-camera');
const liveStatus = document.getElementById('live-status');

const videoDropZone = document.getElementById("video-drop-zone");
const videoInput = document.getElementById("video-input");
const videoProgress = document.getElementById("video-progress");
const videoProgressFill = document.getElementById("video-progress-fill");
const videoProgressText = document.getElementById("video-progress-text");
const videoResult = document.getElementById("video-result");
const resultVideo = document.getElementById("result-video");
const videoDownloadLink = document.getElementById("video-download-link");

const loading = document.getElementById("loading");
const errorMsg = document.getElementById("error-message");

// ========================================
// STATE MANAGEMENT
// ========================================
let stream = null;
let liveModeInterval = null;
let isLive = false;
let liveInFlight = false;
let currentView = 'home';

// ========================================
// INITIALIZATION
// ========================================
function init() {
    initTheme();
    initCheckpoints();
    setupNavigation();
    setupEventListeners();
}

async function initCheckpoints() {
    if (!modelSelect) return;
    try {
        const res = await fetch("/api/info");
        if (!res.ok) return;
        const info = await res.json();
        modelSelect.innerHTML = "";
        (info.checkpoints || []).forEach((ck) => {
            const opt = document.createElement("option");
            opt.value = ck.id;
            opt.textContent = ck.label;
            if (info.active && ck.id === info.active.id) opt.selected = true;
            modelSelect.appendChild(opt);
        });
        modelSelect.addEventListener("change", async () => {
            const prevBadge = sidebarBadge.textContent;
            sidebarBadge.textContent = "Switching checkpoint...";
            try {
                const r = await fetch("/api/model", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ checkpoint_id: modelSelect.value }),
                });
                const d = await r.json();
                if (!r.ok) throw new Error(d.detail || "Checkpoint switch failed");
                sidebarBadge.textContent = `${d.active.device.toUpperCase()} · ${d.active.id}`;
            } catch (err) {
                sidebarBadge.textContent = prevBadge;
                showError(err.message);
            }
        });
    } catch (_e) {
        // Keep default badge if /api/info is not available
    }
}

// ========================================
// THEME MANAGEMENT
// ========================================
function initTheme() {
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme === "light") {
        document.body.classList.add("light-theme");
        updateThemeIcon();
    }
}

function updateThemeIcon() {
    const isLight = document.body.classList.contains("light-theme");
    themeIcon.textContent = isLight ? "☀️" : "🌙";
}

themeToggleBtn.addEventListener("click", () => {
    document.body.classList.toggle("light-theme");
    const isLight = document.body.classList.contains("light-theme");
    localStorage.setItem("theme", isLight ? "light" : "dark");
    updateThemeIcon();
});

// ========================================
// NAVIGATION
// ========================================
function setupNavigation() {
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const viewName = item.dataset.view;
            switchView(viewName);
            navItems.forEach(i => i.classList.remove('active'));
            item.classList.add('active');
            closeMobileMenu();
        });
    });

    if (mobileMenuToggle) {
        mobileMenuToggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
        });
    }
}

function closeMobileMenu() {
    sidebar.classList.remove('open');
}

function switchView(viewName) {
    views.forEach(view => view.classList.remove('active'));
    const view = document.getElementById(`view-${viewName}`);
    if (view) {
        view.classList.add('active');
        currentView = viewName;
        hideResults();
        if (viewName !== 'live') {
            stopCamera();
        }
    }
}

// ========================================
// EVENT LISTENERS SETUP
// ========================================
function setupEventListeners() {
    dropZoneElement.addEventListener("click", () => inputElement.click());
    inputElement.addEventListener("change", () => {
        if (inputElement.files.length) handleImageFile(inputElement.files[0]);
    });
    setupDropZone(dropZoneElement, handleImageFile);

    videoDropZone.addEventListener("click", () => videoInput.click());
    videoInput.addEventListener("change", () => {
        if (videoInput.files.length) handleVideoFile(videoInput.files[0]);
    });
    setupDropZone(videoDropZone, handleVideoFile);

    btnStartCamera.addEventListener("click", startCamera);
    btnCapture.addEventListener("click", captureFrame);
    btnLiveMode.addEventListener("click", toggleLiveMode);
    btnStopCamera.addEventListener("click", stopCamera);

    document.getElementById('btn-download-csv').addEventListener("click", downloadCSV);
}

// ========================================
// FILE UPLOAD HELPERS
// ========================================
function setupDropZone(zone, handler) {
    zone.addEventListener("dragover", (e) => {
        e.preventDefault();
        zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
        e.preventDefault();
        zone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            handler(e.dataTransfer.files[0]);
        }
    });
}

function handleImageFile(file) {
    if (!file.type.startsWith("image/")) {
        showError("Please upload an image file.");
        return;
    }
    hideError();
    hideResults();
    uploadAndPredict(file);
}

async function uploadAndPredict(file) {
    const formData = new FormData();
    formData.append("file", file);
    loading.style.display = "flex";

    try {
        const response = await fetch("/predict-multi", { method: "POST", body: formData });
        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || "Prediction failed");
        }
        displayResults(data);
    } catch (err) {
        showError(err.message);
    } finally {
        loading.style.display = "none";
    }
}

// ========================================
// RESULTS DISPLAY
// ========================================
function displayResults(data) {
    hideResults();
    resultsContainer.innerHTML = '';

    if (!data.faces || data.faces.length === 0) {
        showError("No faces detected.");
        return;
    }

    data.faces.forEach((face, idx) => {
        const templateNode = faceResultTemplate.content.cloneNode(true);
        const card = templateNode.querySelector('.results-card');

        templateNode.querySelector('.face-id-placeholder').textContent = idx + 1;

        const predClassSpan = templateNode.querySelector('.pred-class-placeholder');
        predClassSpan.textContent = `${face.prediction} (${(face.confidence * 100).toFixed(1)}%)`;
        predClassSpan.style.color = emotionColors[face.prediction] || "#fff";

        if (face.raw_face_b64) {
            templateNode.querySelector('.orig-img-placeholder').src = "data:image/jpeg;base64," + face.raw_face_b64;
        }
        if (face.cropped_face_b64) {
            templateNode.querySelector('.cropped-img-placeholder').src = "data:image/jpeg;base64," + face.cropped_face_b64;
        }
        if (face.gradcam_b64) {
            templateNode.querySelector('.gradcam-img-placeholder').src = "data:image/jpeg;base64," + face.gradcam_b64;
        }

        templateNode.querySelector('.latency-text-placeholder').textContent =
            face.inference_time_ms ? `Inference time: ${face.inference_time_ms} ms` : "";

        const metaInfoP = templateNode.querySelector('.head-pose-text-placeholder');
        if (face.reliability) {
            const r = face.reliability;
            metaInfoP.textContent =
                `Gate r\u0302: Jaw ${(r.jaw * 100).toFixed(0)}% | Brows ${(r.brows * 100).toFixed(0)}% | ` +
                `Eyes ${(r.eyes_nose * 100).toFixed(0)}% | Mouth ${(r.mouth * 100).toFixed(0)}%`;
            metaInfoP.style.display = 'block';
        }

        const progressBarsDiv = templateNode.querySelector('.progress-bars-placeholder');
        const sortedProbs = Object.entries(face.probabilities).sort((a, b) => b[1] - a[1]);

        sortedProbs.forEach(([emotion, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const color = emotionColors[emotion] || "#fff";

            const itemHTML = `
                <div class="probability-item">
                    <div class="probability-header">
                        <span class="probability-label">${emotion}</span>
                        <span class="probability-percentage">${pct}%</span>
                    </div>
                    <div class="probability-bar">
                        <div class="probability-fill" style="background-color: ${color}; width: 0%;" data-target-width="${pct}%"></div>
                    </div>
                </div>
            `;
            progressBarsDiv.insertAdjacentHTML('beforeend', itemHTML);
        });

        const dlBtn = templateNode.querySelector('.btn-download-face');
        dlBtn.addEventListener('click', () => downloadResults(face, card));

        resultsContainer.appendChild(templateNode);
    });

    setTimeout(() => {
        const fills = resultsContainer.querySelectorAll('.probability-fill');
        fills.forEach((fill) => {
            fill.style.width = fill.getAttribute('data-target-width');
        });
    }, 50);

    resultsContainer.style.display = "flex";
}

// ========================================
// CAMERA & LIVE MODE
// ========================================
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user' }
        });
        video.srcObject = stream;

        video.onloadedmetadata = () => {
            overlayCanvas.width = video.videoWidth;
            overlayCanvas.height = video.videoHeight;
        };

        btnStartCamera.style.display = 'none';
        btnCapture.style.display = 'inline-flex';
        btnLiveMode.style.display = 'inline-flex';
        btnStopCamera.style.display = 'inline-flex';
        hideError();
    } catch (_err) {
        showError("Unable to access camera. Please ensure permissions are granted.");
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        video.srcObject = null;
    }
    stopLiveMode();
    btnStartCamera.style.display = 'inline-flex';
    btnCapture.style.display = 'none';
    btnLiveMode.style.display = 'none';
    btnStopCamera.style.display = 'none';
    clearOverlay();
    liveStatus.classList.remove('active');
}

function captureFrame() {
    if (isLive) stopLiveMode();
    if (!video.videoWidth) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob((blob) => {
        if (!blob) return;
        const file = new File([blob], "snapshot.jpg", { type: "image/jpeg" });
        uploadAndPredict(file);
    }, 'image/jpeg', 0.95);
}

function toggleLiveMode() {
    if (isLive) {
        stopLiveMode();
    } else {
        startLiveMode();
    }
}

function startLiveMode() {
    isLive = true;
    btnLiveMode.classList.add("active");
    btnLiveMode.innerHTML = `<span class="live-indicator"></span> Stop Live`;
    liveStatus.classList.add('active');
    liveStatus.textContent = '🔴 Live Mode Active - Real-time emotion detection running...';
    liveModeInterval = setInterval(processLiveFrame, 150);
}

function stopLiveMode() {
    isLive = false;
    btnLiveMode.classList.remove("active");
    btnLiveMode.innerHTML = `<span class="live-indicator"></span> Live Mode`;
    liveStatus.classList.remove('active');
    clearInterval(liveModeInterval);
    clearOverlay();
}

function clearOverlay() {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

async function processLiveFrame() {
    if (!video.videoWidth || !isLive || liveInFlight) return;

    liveInFlight = true;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
        try {
            if (!blob || !isLive) return;
            const formData = new FormData();
            formData.append("file", blob, "live.jpg");
            const response = await fetch("/predict-multi?live=true", { method: "POST", body: formData });
            const data = await response.json();
            if (response.ok && data.faces) {
                drawLiveOverlay(data.faces);
            }
        } catch (_e) {
            // Silently ignore transient network frames
        } finally {
            liveInFlight = false;
        }
    }, 'image/jpeg', 0.8);
}

function drawLiveOverlay(faces) {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    faces.forEach(face => {
        const [x1, y1, x2, y2] = face.bbox;
        const color = emotionColors[face.prediction] || "#ffffff";

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${face.prediction} ${(face.confidence * 100).toFixed(0)}%`;
        ctx.font = "bold 14px 'Inter', sans-serif";
        const textWidth = ctx.measureText(label).width;

        ctx.fillStyle = color;
        ctx.fillRect(x1, y1 - 28, textWidth + 12, 28);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x1 + 6, y1 - 8);
    });
}

// ========================================
// VIDEO UPLOAD & PROCESSING
// ========================================
function handleVideoFile(file) {
    if (!file.type.startsWith("video/")) {
        showError("Please upload a video file.");
        return;
    }

    hideError();
    videoResult.style.display = "none";
    videoProgress.style.display = "block";
    videoDropZone.style.display = "none";

    videoProgressFill.style.width = "50%";
    videoProgressText.textContent = "Uploading and processing video... (This may take a while)";

    const formData = new FormData();
    formData.append("file", file);

    fetch("/predict-video", { method: "POST", body: formData })
        .then(response => response.json())
        .then(data => {
            if (!data.video_url || data.error) {
                throw new Error(data.error || "Video processing failed");
            }

            resultVideo.src = data.video_url;
            videoDownloadLink.href = data.video_url;
            videoDownloadLink.download = "cmrgnet_annotated_video.mp4";
            window.videoFrameStats = data.frame_stats || [];

            const summaryContainer = document.getElementById('video-summary-content');
            if (data.emotion_distribution && Object.keys(data.emotion_distribution).length > 0) {
                const emotionStats = Object.entries(data.emotion_distribution)
                    .sort((a, b) => b[1] - a[1])
                    .map(([emotion, pct]) => {
                        const color = emotionColors[emotion] || '#fff';
                        return `
                            <div class="emotion-stat" style="border-left-color: ${color};">
                                <div class="emotion-stat-info">
                                    <div class="emotion-stat-name">${emotion}</div>
                                    <div class="emotion-stat-pct">${pct}%</div>
                                </div>
                            </div>
                        `;
                    })
                    .join('');
                summaryContainer.innerHTML = emotionStats;
            } else {
                summaryContainer.innerHTML = "<p>No faces detected in video.</p>";
            }

            videoProgress.style.display = "none";
            videoResult.style.display = "block";
            videoDropZone.style.display = "flex";
        })
        .catch(err => {
            showError(err.message);
            videoProgress.style.display = "none";
            videoDropZone.style.display = "flex";
        });
}

function downloadCSV() {
    const stats = window.videoFrameStats || [];
    let csv = "Frame,TimeSec,FaceID,Prediction,Confidence\r\n";
    stats.forEach(stat => {
        csv += `${stat.frame},${stat.time_sec},${stat.face_id},${stat.prediction},${stat.confidence}\r\n`;
    });

    const link = document.createElement('a');
    link.href = 'data:text/csv;charset=utf-8,' + encodeURIComponent('\uFEFF' + csv);
    link.download = 'cmrgnet_video_stats.csv';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

// ========================================
// DOWNLOAD RESULTS
// ========================================
function downloadResults(face, card) {
    const origImage = card.querySelector('.orig-img-placeholder');
    const croppedImage = card.querySelector('.cropped-img-placeholder');
    const gradcamImage = card.querySelector('.gradcam-img-placeholder');
    const predText = card.querySelector('.pred-class-placeholder').textContent;

    const dlCanvas = document.createElement('canvas');
    const ctx = dlCanvas.getContext('2d');
    const panelW = 300;
    const panelH = 300;
    const padding = 20;
    dlCanvas.width = (panelW * 3) + 300 + (padding * 5);
    dlCanvas.height = panelH + (padding * 2) + 50;

    ctx.fillStyle = '#21293a';
    ctx.fillRect(0, 0, dlCanvas.width, dlCanvas.height);

    const drawPanel = (img, idx, label) => {
        const x = padding + idx * (panelW + padding);
        const y = padding;
        if (img && img.src && img.src.startsWith('data:')) {
            ctx.drawImage(img, x, y, panelW, panelH);
        }
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 16px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(label, x + panelW / 2, y + panelH + 25);
    };

    drawPanel(origImage, 0, 'ORIGINAL');
    drawPanel(croppedImage, 1, 'LANDMARKS');
    drawPanel(gradcamImage, 2, 'ATTENTION MAP');

    const startX = padding + 3 * (panelW + padding);
    ctx.textAlign = 'left';
    ctx.font = 'bold 24px Inter, sans-serif';
    ctx.fillStyle = '#ffffff';
    ctx.fillText(`Prediction: ${predText}`, startX, padding + 30);

    const progressBars = card.querySelector('.progress-bars-placeholder').children;
    let currentY = padding + 80;
    for (let i = 0; i < progressBars.length; i++) {
        const bar = progressBars[i];
        const emotion = bar.querySelector('.probability-label').textContent;
        const pct = bar.querySelector('.probability-percentage').textContent;
        const fill = bar.querySelector('.probability-fill');
        const color = fill.style.backgroundColor || '#ffffff';
        const widthPct = parseFloat(pct) / 100;

        ctx.font = '14px Inter, sans-serif';
        ctx.fillStyle = '#a0aec0';
        ctx.fillText(`${emotion}  ${pct}`, startX, currentY);
        currentY += 10;

        ctx.fillStyle = '#334155';
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(startX, currentY, 250, 8, 4);
        else ctx.rect(startX, currentY, 250, 8);
        ctx.fill();

        ctx.fillStyle = color;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(startX, currentY, Math.max(10, 250 * widthPct), 8, 4);
        else ctx.rect(startX, currentY, Math.max(10, 250 * widthPct), 8);
        ctx.fill();
        currentY += 35;
    }

    const link = document.createElement('a');
    link.href = dlCanvas.toDataURL('image/png');
    link.download = 'cmrgnet_composite_result.png';
    link.click();
}

// ========================================
// UI HELPERS
// ========================================
function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.style.display = "block";
    loading.style.display = "none";
}

function hideError() {
    errorMsg.style.display = "none";
}

function hideResults() {
    resultsContainer.style.display = "none";
    resultsContainer.innerHTML = "";
}

document.addEventListener('DOMContentLoaded', init);
