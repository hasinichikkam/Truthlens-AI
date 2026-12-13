/* ===== TruthLens AI – script.js (connected to the FastAPI backend) =====
   Every prediction shown on the page comes from the backend's /predict endpoint.
   Nothing is generated in the browser. Images are read to text in the browser (OCR),
   then the text is analysed like pasted text. */
(function () {
  'use strict';

  /* ---------- Config ---------- */
  const CONFIG = {
    API_URL: (location.hostname === '127.0.0.1' || location.hostname === 'localhost')
  ? 'http://127.0.0.1:8080'
  : 'https://truthlens-ai-c8um.onrender.com',   // change this if your uvicorn port changes
    MIN_CHARS: 20,
    MAX_CHARS: 10000,
    UNCERTAIN_BELOW: 60,                // below this confidence the page says UNCERTAIN
    PREDICT_TIMEOUT_MS: 120000,   // the first transformer request loads a 268 MB model
    HEALTH_TIMEOUT_MS: 45000      // a sleeping free server can take about 30 seconds to wake up
  };
  const OCR = {
    SCRIPT_URL: 'https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js',
    LANG: 'eng',                        // the models were trained on English text
    MAX_BYTES: 8 * 1024 * 1024,         // 8 MB
    TYPES: ['image/png', 'image/jpeg', 'image/webp', 'image/bmp']
  };
  const MODEL_NAMES = { baseline: 'Baseline (TF-IDF + Logistic Regression)', transformer: 'Transformer (DistilBERT)' };
  const DEFAULT_EXPLANATION = 'This estimate is based on word patterns the model learned from its training articles. It does not check whether the claims in the text are true.';
  const TRANSFORMER_EXPLANATION = 'Word-level explanation is not available for the transformer model. It reads the whole text in context, and its estimate reflects writing patterns it learned, not whether the claims are true.';
  const SAMPLES = [
    'City council approves new budget for road repairs after a public hearing held on Tuesday, officials said in a statement.',
    'SHOCKING video shows what they do not want you to see! Watch this before it gets deleted and share it now!'
  ];

  /* ---------- Helpers ---------- */
  const $ = (id) => document.getElementById(id);
  const el = {
    nav: $('navLinks'), menuBtn: $('menuBtn'), input: $('newsInput'), counter: $('counter'), msg: $('inputMsg'),
    analyze: $('analyzeBtn'), clear: $('clearBtn'), sample: $('sampleBtn'), loading: $('loading'), result: $('result'),
    verdict: $('verdict'), pct: $('pctText'), fill: $('barFill'), explain: $('explain'), modelUsed: $('modelUsed'),
    model: $('modelSel'), status: $('apiStatus')
  };
  let busy = false, sampleIdx = 0, backendReady = true;
  let tesseractPromise = null, previewUrl = null;
  const img = {};   // elements of the image-upload box, filled in by initImage()

  /* ---------- Messages ---------- */
  function showMessage(text, type) {
    el.msg.textContent = text;
    el.msg.className = 'msg ' + type;
    el.msg.hidden = false;
    el.input.classList.toggle('invalid', type === 'error');
  }
  function hideMessage() { el.msg.hidden = true; el.input.classList.remove('invalid'); }
  function setStatus(text, kind) { el.status.textContent = text; el.status.className = 'status ' + (kind || ''); }

  /* ---------- Navigation ---------- */
  function setMenu(open) {
    el.nav.classList.toggle('open', open);
    el.menuBtn.setAttribute('aria-expanded', String(open));
  }
  function initNav() {
    el.menuBtn.addEventListener('click', () => setMenu(!el.nav.classList.contains('open')));
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setMenu(false); });
    document.querySelectorAll('a[href^="#"]').forEach((a) => {
      a.addEventListener('click', (e) => {
        const target = document.querySelector(a.getAttribute('href'));
        if (!target) return;
        e.preventDefault();
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        target.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
        setMenu(false);
        if (a.getAttribute('href') === '#detect') setTimeout(() => el.input.focus({ preventScroll: true }), 500);
      });
    });
  }

  /* ---------- Input ---------- */
  function updateCounter() {
    const n = el.input.value.length;
    el.counter.textContent = n.toLocaleString() + ' / ' + CONFIG.MAX_CHARS.toLocaleString() + ' characters';
  }
  function validate(raw) {
    if (typeof raw !== 'string') return { ok: false, type: 'error', text: 'Invalid input. Please paste text only.' };
    const text = raw.trim();
    if (!text) return { ok: false, type: 'error', text: 'Please paste a headline or article, or upload an image, before analysing.' };
    if (text.length < CONFIG.MIN_CHARS) return { ok: false, type: 'warn', text: 'This text is very short (' + text.length + ' characters). Add at least ' + CONFIG.MIN_CHARS + ' characters for a meaningful result.' };
    if (!/[a-zA-Z\u00C0-\u024F\u0900-\u0C7F]{3}/.test(text)) return { ok: false, type: 'error', text: 'The text has too few readable words. Please paste real news text.' };
    return { ok: true, text };
  }
  function clearAll() {
    if (busy) return;
    el.input.value = '';
    hideMessage();
    el.result.hidden = true;
    clearImagePreview();
    updateCounter();
    el.input.focus();
  }
  function fillSample() {
    if (busy) return;
    el.input.value = SAMPLES[sampleIdx++ % SAMPLES.length];
    hideMessage(); updateCounter();
  }

  /* ---------- Image upload (OCR in the browser) ---------- */
  function setImgStatus(text, kind) {
    img.status.textContent = text || '';
    img.status.style.color = kind === 'err' ? '#c0392b' : 'inherit';
  }
  function clearImagePreview() {
    if (!img.preview) return;
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    img.preview.removeAttribute('src');
    img.preview.hidden = true;
    setImgStatus('');
  }
  // Loads Tesseract.js once, only when an image is first used.
  function loadTesseract() {
    if (window.Tesseract) return Promise.resolve(window.Tesseract);
    if (!tesseractPromise) {
      tesseractPromise = new Promise((resolve, reject) => {
        const s = document.createElement('script');
        s.src = OCR.SCRIPT_URL;
        s.onload = () => window.Tesseract ? resolve(window.Tesseract) : reject(new Error('The image reader did not start.'));
        s.onerror = () => { tesseractPromise = null; reject(new Error('Could not load the image reader. Check your internet connection and try again.')); };
        document.head.appendChild(s);
      });
    }
    return tesseractPromise;
  }
  async function handleImage(file) {
    if (busy || !file) return;
    hideMessage();
    if (OCR.TYPES.indexOf(file.type) === -1) { setImgStatus('Please choose a PNG, JPG, WEBP or BMP image.', 'err'); return; }
    if (file.size > OCR.MAX_BYTES) { setImgStatus('This image is larger than 8 MB. Please choose a smaller one.', 'err'); return; }

    busy = true;
    el.analyze.disabled = el.clear.disabled = el.sample.disabled = img.pick.disabled = true;
    el.result.hidden = true;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    img.preview.src = previewUrl;
    img.preview.hidden = false;
    setImgStatus('Loading the image reader… (the first time can take a little while)');

    let worker = null;
    try {
      const T = await loadTesseract();
      worker = await T.createWorker(OCR.LANG, 1, {
        logger: (m) => {
          if (m && m.status === 'recognizing text') setImgStatus('Reading text from the image… ' + Math.round(m.progress * 100) + '%');
        }
      });
      const out = await worker.recognize(file);
      let text = (out && out.data && out.data.text ? out.data.text : '')
        .replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
      if (text.length > CONFIG.MAX_CHARS) text = text.slice(0, CONFIG.MAX_CHARS);

      if (text.length < CONFIG.MIN_CHARS) {
        setImgStatus('Could not read enough text from this image. Try a clearer, larger image of English text.', 'err');
      } else {
        el.input.value = text;
        updateCounter();
        setImgStatus('Text read from the image. Please check it for mistakes, then click Analyze News.');
      }
    } catch (err) {
      console.error(err);
      setImgStatus(err && err.message ? err.message : 'Something went wrong while reading the image.', 'err');
    } finally {
      if (worker) { try { await worker.terminate(); } catch (_) { /* ignore */ } }
      busy = false;
      el.analyze.disabled = !backendReady;
      el.clear.disabled = el.sample.disabled = img.pick.disabled = false;
    }
  }
  function initImage() {
    const style = document.createElement('style');
    style.textContent =
      '#imageBox{margin:0 0 12px;padding:12px;border:1px dashed rgba(128,128,128,.7);border-radius:10px;text-align:center}' +
      '#imageBox button{padding:8px 14px;border:1px solid rgba(128,128,128,.8);border-radius:8px;background:transparent;color:inherit;font:inherit;cursor:pointer}' +
      '#imageBox button:disabled{opacity:.5;cursor:not-allowed}' +
      '#imageBox .hint{margin:8px 0 0;font-size:.85em;opacity:.8}' +
      '#imageBox img{display:block;margin:10px auto 0;max-width:100%;max-height:160px;border-radius:6px}' +
      '#imageBox.drag{background:rgba(128,128,128,.15)}';
    document.head.appendChild(style);

    const box = document.createElement('div');
    box.id = 'imageBox';
    box.innerHTML =
      '<input type="file" id="imageFile" accept="image/png,image/jpeg,image/webp,image/bmp" hidden>' +
      '<button type="button" id="imagePick">📷 Upload a news image</button>' +
      '<p class="hint">Or drop an image here, or paste a screenshot into the text box. The text is read in your browser, and the image is not sent to the server.</p>' +
      '<img id="imagePreview" alt="Preview of the uploaded news image" hidden>' +
      '<p class="hint" id="imageStatus" role="status" aria-live="polite"></p>';
    el.input.parentNode.insertBefore(box, el.input);

    img.box = box;
    img.file = $('imageFile');
    img.pick = $('imagePick');
    img.preview = $('imagePreview');
    img.status = $('imageStatus');

    img.pick.addEventListener('click', () => img.file.click());
    img.file.addEventListener('change', () => {
      const f = img.file.files && img.file.files[0];
      img.file.value = '';                 // lets the same file be chosen again
      if (f) handleImage(f);
    });
    box.addEventListener('dragover', (e) => { e.preventDefault(); box.classList.add('drag'); });
    box.addEventListener('dragleave', () => box.classList.remove('drag'));
    box.addEventListener('drop', (e) => {
      e.preventDefault(); box.classList.remove('drag');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handleImage(f);
    });
    el.input.addEventListener('paste', (e) => {
      const items = (e.clipboardData && e.clipboardData.items) || [];
      for (let i = 0; i < items.length; i++) {
        if (items[i].type && items[i].type.indexOf('image/') === 0) {
          const f = items[i].getAsFile();
          if (f) { e.preventDefault(); handleImage(f); return; }
        }
      }
    });
  }

  /* ---------- API layer ---------- */
  // Sends a request and turns every failure into a readable Error message.
  async function apiRequest(path, options, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let response;
    try {
      response = await fetch(CONFIG.API_URL + path, Object.assign({}, options, { signal: controller.signal }));
    } catch (err) {
      if (err && err.name === 'AbortError') throw new Error('The server took too long to respond. Please try again.');
      throw new Error('Cannot reach the TruthLens backend at ' + CONFIG.API_URL + '. Make sure the server is running, and open this page through Live Server.');
    } finally {
      clearTimeout(timer);
    }

    let data = null;
    try { data = await response.json(); } catch (_) { /* body was not JSON */ }

    if (!response.ok) {
      const detail = data && typeof data.detail === 'string' ? data.detail : '';
      if (response.status === 422) throw new Error('The server rejected this text. It must be between ' + CONFIG.MIN_CHARS + ' and ' + CONFIG.MAX_CHARS.toLocaleString() + ' characters.');
      if (response.status === 501) throw new Error(detail || 'That model is not available yet. Please choose another model.');
      if (response.status === 503) throw new Error('The prediction model is not ready on the server. ' + detail);
      throw new Error('The server hit an error while analysing. Please try again, or check the backend terminal.');
    }
    return data;
  }

  async function analyzeNews(text, model) {
    const data = await apiRequest('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text, model: model })
    }, CONFIG.PREDICT_TIMEOUT_MS);
    const valid = data && (data.label === 'REAL' || data.label === 'FAKE') &&
      typeof data.confidence === 'number' && isFinite(data.confidence);
    if (!valid) throw new Error('The server sent an unexpected response. Please try again.');
    return data;
  }

  // Asks the backend which models really exist and disables the others.
  async function checkBackend() {
    try {
      const health = await apiRequest('/health', { method: 'GET' }, CONFIG.HEALTH_TIMEOUT_MS);
      const available = (health && health.available_models) || {};
      Array.from(el.model.options).forEach((opt) => {
        const ok = available[opt.value] === true;
        opt.disabled = !ok;
        opt.textContent = (opt.dataset.label || opt.value) + (ok ? '' : ' – not available');
      });
      const usable = Array.from(el.model.options).find((o) => !o.disabled);
      if (!usable) {
        backendReady = false;
        el.analyze.disabled = true;
        setStatus('Backend connected, but no trained model was found. Train the model first.', 'err');
        return;
      }
      if (el.model.selectedOptions[0] && el.model.selectedOptions[0].disabled) el.model.value = usable.value;
      backendReady = true;
      el.analyze.disabled = false;
      setStatus('Backend connected. Predictions come from your trained model.', 'ok');
    } catch (err) {
      backendReady = true; // still allow a retry; the click shows the real error
      setStatus(err.message, 'err');
    }
  }

  /* ---------- Rendering ---------- */
  function showResult(r) {
    const unsure = r.confidence < CONFIG.UNCERTAIN_BELOW;
    const pct = Math.max(0, Math.min(100, r.confidence));
    el.verdict.textContent = unsure ? 'UNCERTAIN' : r.label;
    el.verdict.className = 'verdict ' + (unsure ? 'unsure' : r.label.toLowerCase());
    el.pct.textContent = pct.toFixed(1) + '%';
    el.fill.style.width = '0';
    el.result.hidden = false;
    requestAnimationFrame(() => requestAnimationFrame(() => { el.fill.style.width = pct + '%'; }));
    el.fill.parentElement.setAttribute('aria-valuenow', String(Math.round(pct)));
    el.modelUsed.textContent = 'Model used: ' + (MODEL_NAMES[r.model] || r.model || 'unknown') +
      (unsure ? ' · leaning ' + r.label + ', but confidence is low' : '') + (r.demo === true ? ' · DEMO OUTPUT' : '');
    el.explain.textContent = r.explanation ||
      (r.model === 'transformer' ? TRANSFORMER_EXPLANATION : DEFAULT_EXPLANATION);
    el.result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function handleAnalyze() {
    if (busy) return;                       // block repeat clicks
    hideMessage();
    const v = validate(el.input.value);
    if (!v.ok) { showMessage(v.text, v.type); el.input.focus(); return; }
    busy = true;
    el.analyze.disabled = el.clear.disabled = el.sample.disabled = true;
    if (img.pick) img.pick.disabled = true;
    el.analyze.textContent = 'Analysing…';
    el.result.hidden = true; el.loading.hidden = false;
    try {
      showResult(await analyzeNews(v.text, el.model.value));
    } catch (err) {
      console.error(err);
      showMessage(err && err.message ? err.message : 'Something went wrong while analysing. Please try again.', 'error');
    } finally {
      busy = false; el.loading.hidden = true;
      el.analyze.disabled = !backendReady; el.clear.disabled = el.sample.disabled = false;
      if (img.pick) img.pick.disabled = false;
      el.analyze.textContent = 'Analyze News';
    }
  }

  /* ---------- Init ---------- */
  function init() {
    initNav();
    initImage();
    el.input.addEventListener('input', () => { updateCounter(); if (!el.msg.hidden) hideMessage(); });
    el.analyze.addEventListener('click', handleAnalyze);
    el.clear.addEventListener('click', clearAll);
    el.sample.addEventListener('click', fillSample);
    updateCounter();
    checkBackend();
  }
  window.addEventListener('error', () => { if (el.msg) showMessage('An unexpected error occurred. Please refresh the page.', 'error'); });
  window.addEventListener('unhandledrejection', () => { if (el.msg) showMessage('An unexpected error occurred. Please try again.', 'error'); });
  document.addEventListener('DOMContentLoaded', init);
})();