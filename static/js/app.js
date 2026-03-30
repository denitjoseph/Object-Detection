/* ── ObjectDetect AI — Frontend ─────────────────────── */

const fileInput     = document.getElementById('file-input');
const dropZone      = document.getElementById('drop-zone');
const dropInner     = document.getElementById('drop-inner');
const resultImg     = document.getElementById('result-img');
const webcamStream  = document.getElementById('webcam-stream');
const overlay       = document.getElementById('processing-overlay');
const confSlider    = document.getElementById('conf-slider');
const confVal       = document.getElementById('conf-val');
const resultsList   = document.getElementById('results-list');
const countBadge    = document.getElementById('count-badge');
const statusTag     = document.getElementById('status-tag');
const fpsTag        = document.getElementById('fps-tag');
const clearBtn      = document.getElementById('clear-btn');
const webcamBtn     = document.getElementById('webcam-btn');

const statCount = document.getElementById('stat-count');
const statConf  = document.getElementById('stat-conf');
const statMs    = document.getElementById('stat-ms');

let webcamActive = false;
let fpsInterval  = null;
let statsInterval = null;
let frameCount   = 0;

// ── Confidence slider ──────────────────────────────
confSlider.addEventListener('input', () => {
  confVal.textContent = confSlider.value + '%';
});

// ── File input ────────────────────────────────────
fileInput.addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

// ── Drag & Drop ───────────────────────────────────
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFile(file);
});

// ── Clear button ──────────────────────────────────
clearBtn.addEventListener('click', resetUI);

// ── Webcam toggle ─────────────────────────────────
webcamBtn.addEventListener('click', () => {
  if (webcamActive) stopWebcam();
  else startWebcam();
});

// ── Upload & detect ───────────────────────────────
async function handleFile(file) {
  if (webcamActive) stopWebcam();

  const conf = parseInt(confSlider.value) / 100;
  const formData = new FormData();
  formData.append('file', file);
  formData.append('confidence', conf);

  setStatus('processing');
  showOverlay(true);

  try {
    const res = await fetch('/detect', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.error) {
      setStatus('error', data.error);
      showOverlay(false);
      return;
    }

    // Show annotated image
    dropZone.style.display = 'none';
    webcamStream.style.display = 'none';
    resultImg.src = 'data:image/jpeg;base64,' + data.image;
    resultImg.style.display = 'block';

    showOverlay(false);
    clearBtn.style.display = 'flex';
    setStatus('ready');

    // Update stats
    statCount.textContent = data.count;
    statConf.textContent  = data.count ? data.avg_confidence + '%' : '—';
    statMs.textContent    = data.inference_ms;

    // Render detection list
    renderDetections(data.summary);

  } catch (err) {
    setStatus('error', 'Server error');
    showOverlay(false);
  }
}

// ── Render detection items ────────────────────────
function renderDetections(summary) {
  countBadge.textContent = summary.length;
  countBadge.classList.toggle('has-items', summary.length > 0);

  if (!summary.length) {
    resultsList.innerHTML = '<div class="empty-state"><p>No objects detected.</p><p>Try lowering the confidence threshold.</p></div>';
    return;
  }

  // Sort by confidence descending
  summary.sort((a, b) => b.max_conf - a.max_conf);

  resultsList.innerHTML = '';
  summary.forEach((item, i) => {
    const div = document.createElement('div');
    div.className = 'detection-item';
    div.style.borderLeftColor = item.color;
    div.style.animationDelay = (i * 0.05) + 's';

    div.innerHTML = `
      <div class="det-top">
        <span class="det-label">
          ${capitalise(item.label)}
          ${item.count > 1 ? `<span class="det-count">×${item.count}</span>` : ''}
        </span>
        <span class="det-conf">${item.max_conf}%</span>
      </div>
      <div class="conf-bar-bg">
        <div class="conf-bar-fill" style="width:${item.max_conf}%; background:${item.color}"></div>
      </div>
    `;
    resultsList.appendChild(div);
  });
}

// ── Webcam ────────────────────────────────────────
function startWebcam() {
  webcamActive = true;
  webcamBtn.textContent = 'Stop Webcam';
  webcamBtn.style.borderColor = 'rgba(239,68,68,0.5)';
  webcamBtn.style.color = '#ef4444';

  dropZone.style.display = 'none';
  resultImg.style.display = 'none';
  clearBtn.style.display = 'flex';

  const conf = parseInt(confSlider.value) / 100;
  webcamStream.src = `/webcam_feed?conf=${conf}&t=${Date.now()}`;
  webcamStream.style.display = 'block';

  setStatus('ready', 'Webcam');
  fpsTag.textContent = 'FPS: Live';

  // Simple FPS counter using image load events
  frameCount = 0;
  const start = Date.now();
  fpsInterval = setInterval(() => {
    const elapsed = (Date.now() - start) / 1000;
    fpsTag.textContent = 'FPS: ' + Math.round(frameCount / elapsed);
  }, 1000);

  webcamStream.addEventListener('load', () => frameCount++);
  
  statsInterval = setInterval(async () => {
    try {
      const res = await fetch('/webcam_stats');
      if (res.ok) {
        const data = await res.json();
        statCount.textContent = data.count;
        statConf.textContent  = data.count ? data.avg_confidence + '%' : '—';
        statMs.textContent    = data.inference_ms;
        renderDetections(data.summary);
      }
    } catch (e) {
      console.error('Error fetching webcam stats', e);
    }
  }, 1000);
}

async function stopWebcam() {
  webcamActive = false;
  webcamStream.src = '';
  webcamStream.style.display = 'none';
  webcamBtn.innerHTML = `
    <svg width="14" height="14" viewBox="0 0 14 14" fill="none"><circle cx="7" cy="7" r="3" stroke="currentColor" stroke-width="1.5"/><circle cx="7" cy="7" r="6" stroke="currentColor" stroke-width="1"/></svg>
    Use Webcam`;
  webcamBtn.style.borderColor = '';
  webcamBtn.style.color = '';
  clearInterval(fpsInterval);
  clearInterval(statsInterval);
  fpsTag.textContent = 'FPS: —';
  await fetch('/stop_webcam', { method: 'POST' });
  resetUI(false);
}

// ── Helpers ───────────────────────────────────────
function resetUI(stopCam = true) {
  if (stopCam && webcamActive) stopWebcam();
  resultImg.style.display = 'none';
  resultImg.src = '';
  dropZone.style.display = 'flex';
  clearBtn.style.display = 'none';
  resultsList.innerHTML = '<div class="empty-state"><p>No detections yet.</p><p>Upload an image or start webcam.</p></div>';
  countBadge.textContent = '0';
  countBadge.classList.remove('has-items');
  statCount.textContent = '—';
  statConf.textContent  = '—';
  statMs.textContent    = '—';
  setStatus('ready');
  fileInput.value = '';
}

function showOverlay(show) {
  overlay.style.display = show ? 'flex' : 'none';
}

function setStatus(state, label) {
  statusTag.className = 'tag status-tag';
  if (state === 'processing') {
    statusTag.classList.add('processing');
    statusTag.textContent = 'Processing…';
  } else if (state === 'error') {
    statusTag.classList.add('error');
    statusTag.textContent = label || 'Error';
  } else {
    statusTag.textContent = label || 'Ready';
  }
}

function capitalise(str) {
  return str.charAt(0).toUpperCase() + str.slice(1);
}
