/* ═══════════════════════════════════════════════════════════════
   FotoSnoop — Multi-Image Upload & Analysis Controller
   ═══════════════════════════════════════════════════════════════ */

// ─── DOM Elements ───
const dropArea = document.getElementById('drop-area');
const fileElem = document.getElementById('fileElem');
const uploadSection = document.getElementById('upload-section');
const loadingSection = document.getElementById('loading-section');
const batchResults = document.getElementById('batch-results');
const previewStrip = document.getElementById('preview-strip');
const previewList = document.getElementById('preview-list');
const previewCount = document.getElementById('preview-count');
const analyzeBtn = document.getElementById('analyze-btn');
const clearAllBtn = document.getElementById('clear-all-btn');
const loadingText = document.getElementById('loading-text');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const resultsContainer = document.getElementById('results-container');
const resetBtn = document.getElementById('reset-btn');

// ─── State ───
let selectedFiles = []; // Array of File objects

// ─── Signal Labels ───
const SIGNAL_LABELS = {
  'multi_ela': { name: 'Compression Analysis', icon: 'fa-layer-group' },
  'noise_inconsistency': { name: 'Noise Pattern', icon: 'fa-wave-square' },
  'block_artifact': { name: 'Block Artifacts', icon: 'fa-border-all' },
  'color_consistency': { name: 'Color Consistency', icon: 'fa-palette' },
  'metadata': { name: 'Metadata Forensics', icon: 'fa-fingerprint' },
};

function getSignalColor(value) {
  if (value <= 15) return '#10b981';
  if (value <= 40) return '#f59e0b';
  return '#ef4444';
}

// ═══════════════════════════════════════════════════════════════
// Drag & Drop
// ═══════════════════════════════════════════════════════════════

['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
  dropArea.addEventListener(eventName, e => {
    e.preventDefault();
    e.stopPropagation();
  }, false);
});

['dragenter', 'dragover'].forEach(eventName => {
  dropArea.addEventListener(eventName, () => dropArea.classList.add('highlight'), false);
});

['dragleave', 'drop'].forEach(eventName => {
  dropArea.addEventListener(eventName, () => dropArea.classList.remove('highlight'), false);
});

dropArea.addEventListener('drop', e => {
  const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('image/'));
  addFiles(files);
}, false);

dropArea.addEventListener('click', () => fileElem.click());

fileElem.addEventListener('change', function () {
  addFiles(Array.from(this.files));
  this.value = ''; // allow re-selecting the same files
});

// ═══════════════════════════════════════════════════════════════
// File Selection & Preview
// ═══════════════════════════════════════════════════════════════

function addFiles(newFiles) {
  // Prevent duplicates by name+size
  for (const file of newFiles) {
    const isDuplicate = selectedFiles.some(
      f => f.name === file.name && f.size === file.size
    );
    if (!isDuplicate) {
      selectedFiles.push(file);
    }
  }
  renderPreview();
}

function removeFile(index) {
  selectedFiles.splice(index, 1);
  renderPreview();
}

function renderPreview() {
  if (selectedFiles.length === 0) {
    previewStrip.classList.add('hidden');
    return;
  }

  previewStrip.classList.remove('hidden');
  previewCount.textContent = selectedFiles.length;
  previewList.innerHTML = '';

  selectedFiles.forEach((file, idx) => {
    const item = document.createElement('div');
    item.className = 'preview-item';

    const img = document.createElement('img');
    img.src = URL.createObjectURL(file);
    img.alt = file.name;
    img.onload = () => URL.revokeObjectURL(img.src);

    const nameSpan = document.createElement('div');
    nameSpan.className = 'preview-name';
    nameSpan.textContent = file.name;
    nameSpan.title = file.name;

    const removeBtn = document.createElement('button');
    removeBtn.className = 'preview-remove';
    removeBtn.innerHTML = '<i class="fa-solid fa-xmark"></i>';
    removeBtn.title = 'Remove';
    removeBtn.addEventListener('click', e => {
      e.stopPropagation();
      removeFile(idx);
    });

    item.appendChild(img);
    item.appendChild(nameSpan);
    item.appendChild(removeBtn);
    previewList.appendChild(item);
  });
}

clearAllBtn.addEventListener('click', () => {
  selectedFiles = [];
  renderPreview();
});

// ═══════════════════════════════════════════════════════════════
// Batch Upload
// ═══════════════════════════════════════════════════════════════

analyzeBtn.addEventListener('click', () => {
  if (selectedFiles.length === 0) return;
  uploadBatch();
});

async function uploadBatch() {
  const total = selectedFiles.length;

  // Show loading
  uploadSection.classList.add('hidden');
  batchResults.classList.add('hidden');
  loadingSection.classList.remove('hidden');
  loadingText.textContent = `Analyzing ${total} image${total > 1 ? 's' : ''}…`;
  progressFill.style.width = '0%';
  progressText.textContent = `0 / ${total} completed`;

  const formData = new FormData();
  for (const file of selectedFiles) {
    formData.append('files', file);
  }

  try {
    // Start a simple progress animation while waiting
    let fakeProgress = 0;
    const progressInterval = setInterval(() => {
      fakeProgress = Math.min(fakeProgress + (90 - fakeProgress) * 0.05, 90);
      progressFill.style.width = fakeProgress + '%';
    }, 200);

    const response = await fetch('/api/upload-batch', {
      method: 'POST',
      body: formData,
    });

    clearInterval(progressInterval);
    progressFill.style.width = '100%';

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error || 'Upload failed');
    }

    const data = await response.json();
    progressText.textContent = `${total} / ${total} completed`;

    // Brief pause to show 100%
    await new Promise(r => setTimeout(r, 400));

    showBatchResults(data.results);
  } catch (error) {
    alert('Error uploading files: ' + error.message);
    loadingSection.classList.add('hidden');
    uploadSection.classList.remove('hidden');
  }
}

// ═══════════════════════════════════════════════════════════════
// Batch Results Rendering
// ═══════════════════════════════════════════════════════════════

function showBatchResults(results) {
  loadingSection.classList.add('hidden');
  batchResults.classList.remove('hidden');

  // Counts
  let cleanCount = 0;
  let suspiciousCount = 0;
  let errorCount = 0;

  results.forEach(r => {
    if (r.error) errorCount++;
    else if (r.is_suspicious) suspiciousCount++;
    else cleanCount++;
  });

  document.getElementById('summary-total').textContent = results.length;
  document.getElementById('summary-clean').textContent = cleanCount;
  document.getElementById('summary-suspicious').textContent = suspiciousCount;
  document.getElementById('summary-errors').textContent = errorCount;

  // Hide error stat if none
  const errorStat = document.querySelector('.summary-error');
  errorStat.style.display = errorCount > 0 ? 'flex' : 'none';

  // Render cards
  resultsContainer.innerHTML = '';
  results.forEach((result, idx) => {
    const card = createResultCard(result, idx);
    resultsContainer.appendChild(card);
  });
}

function createResultCard(result, index) {
  const card = document.createElement('div');
  card.className = 'result-card';
  card.style.animationDelay = `${index * 0.08}s`;

  if (result.error) {
    card.classList.add('card-error');
    card.innerHTML = `
      <div class="card-header">
        <div class="card-filename">
          <i class="fa-solid fa-image"></i>
          ${escapeHtml(result.filename || result.original_name || 'Unknown')}
        </div>
        <span class="verdict-badge badge-error">
          <i class="fa-solid fa-circle-exclamation"></i> Error
        </span>
      </div>
      <div class="error-message">
        <i class="fa-solid fa-triangle-exclamation"></i>
        ${escapeHtml(result.error)}
      </div>
    `;
    return card;
  }

  const score = parseFloat(result.fake_score);
  const isSuspicious = result.is_suspicious;
  card.classList.add(isSuspicious ? 'card-suspicious' : 'card-clean');

  const displayName = result.original_name || result.filename;
  const verdictClass = isSuspicious ? 'badge-suspicious' : 'badge-clean';
  const verdictIcon = isSuspicious ? 'fa-triangle-exclamation' : 'fa-check-circle';
  const verdictLabel = isSuspicious
    ? `Suspicious — ${score.toFixed(1)}%`
    : `Authentic — ${Math.max(0, 100 - score).toFixed(1)}%`;
  const scoreClass = isSuspicious ? 'score-suspicious' : 'score-clean';
  const scoreValue = isSuspicious ? score.toFixed(1) : Math.max(0, 100 - score).toFixed(1);
  const scoreLabel = isSuspicious ? 'Suspicion Score' : 'Authenticity Score';

  const bodyId = `card-body-${index}`;
  const toggleId = `card-toggle-${index}`;

  card.innerHTML = `
    <div class="card-header">
      <div class="card-filename">
        <i class="fa-solid fa-image"></i>
        ${escapeHtml(displayName)}
      </div>
      <div style="display:flex;align-items:center;gap:0.6rem;">
        <span class="verdict-badge ${verdictClass}">
          <i class="fa-solid ${verdictIcon}"></i> ${verdictLabel}
        </span>
        <button class="card-toggle" id="${toggleId}" data-target="${bodyId}">
          <i class="fa-solid fa-chevron-down"></i> Details
        </button>
      </div>
    </div>
    <div class="card-body" id="${bodyId}">
      <div class="score-display">
        <div class="score-number ${scoreClass}">${scoreValue}%</div>
        <div class="score-label">${scoreLabel}</div>
      </div>
      <div class="comparison-grid">
        <div class="image-card">
          <h4>Original Image</h4>
          <div class="img-wrapper">
            <img src="${result.original_url}" alt="Original">
          </div>
        </div>
        <div class="image-card">
          <h4>Error Level Analysis (ELA)</h4>
          <div class="img-wrapper">
            <img src="${result.ela_url}" alt="ELA">
          </div>
          <p class="caption">Bright white patches may indicate manipulation.</p>
        </div>
      </div>
      ${renderSignals(result.signal_details)}
      ${renderMetadata(result.metadata)}
    </div>
  `;

  // Wire up toggle after insertion
  requestAnimationFrame(() => {
    const toggle = document.getElementById(toggleId);
    if (toggle) {
      toggle.addEventListener('click', () => {
        const body = document.getElementById(bodyId);
        body.classList.toggle('expanded');
        toggle.classList.toggle('toggled');
        toggle.querySelector('span, .fa-chevron-down');
      });
    }
  });

  return card;
}

function renderSignals(signalDetails) {
  if (!signalDetails) return '';

  let items = '';
  for (const [key, value] of Object.entries(signalDetails)) {
    const info = SIGNAL_LABELS[key] || { name: key, icon: 'fa-circle-question' };
    const color = getSignalColor(value);
    items += `
      <div class="signal-item">
        <div class="signal-header">
          <span class="signal-icon"><i class="fa-solid ${info.icon}"></i></span>
          <span class="signal-name">${info.name}</span>
          <span class="signal-value" style="color: ${color}">${value}%</span>
        </div>
        <div class="signal-bar-bg">
          <div class="signal-bar-fill" style="width: ${Math.min(100, value)}%; background: ${color}"></div>
        </div>
      </div>
    `;
  }

  return `
    <div class="signals-panel">
      <h4><i class="fa-solid fa-chart-bar"></i> Forensic Signal Breakdown</h4>
      <div class="signals-grid">${items}</div>
    </div>
  `;
}

function renderMetadata(metadata) {
  const metaObj = typeof metadata === 'string' ? JSON.parse(metadata) : metadata;
  const keys = Object.keys(metaObj || {});

  if (keys.length === 0) {
    return `
      <div class="metadata-panel">
        <h4><i class="fa-solid fa-circle-info"></i> Metadata Insights</h4>
        <p style="color:#94a3b8;font-size:0.85rem">No EXIF metadata found.</p>
      </div>
    `;
  }

  let items = '';
  for (const [key, value] of Object.entries(metaObj)) {
    items += `
      <div class="meta-item">
        <span class="meta-label">${escapeHtml(key)}</span>
        <span class="meta-value">${escapeHtml(String(value))}</span>
      </div>
    `;
  }

  return `
    <div class="metadata-panel">
      <h4><i class="fa-solid fa-circle-info"></i> Metadata Insights</h4>
      <div class="metadata-grid">${items}</div>
    </div>
  `;
}

// ─── Utilities ───
function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ─── Reset ───
resetBtn.addEventListener('click', () => {
  batchResults.classList.add('hidden');
  uploadSection.classList.remove('hidden');
  selectedFiles = [];
  renderPreview();
  resultsContainer.innerHTML = '';
});
