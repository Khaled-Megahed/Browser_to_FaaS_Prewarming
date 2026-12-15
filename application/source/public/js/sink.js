// وجهة الحفظ. الافتراضي في كل النطاقات: نفس الأصل (/api/*) عبر tools/serve.js. Firebase اختياري فقط: ?firebase=1.
import { CONFIG } from './config.js';
import * as store from './store.js';

const V = '10.12.2';

// true = الحفظ عبر الخادم (نفس الأصل). false = Firebase (يُفعَّل صراحةً بـ?firebase=1 فقط).
export function isLocal() {
  return store.flag('firebase') !== '1';
}

// إعادة المحاولة بتراجع أُسّي مع jitter لأخطاء الشبكة و408/425/429/5xx. غيرها من 4xx لا تُعاد.
const RETRY = { maxRetries: 3, baseMs: 400, maxMs: 8000 };
export function configureSink(o = {}) { Object.assign(RETRY, o); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const retryable = s => s === 408 || s === 425 || s === 429 || s >= 500;

// عند إخفاء التبويب نرسل بـkeepalive كي يكتمل الطلب حتى لو أُغلقت الصفحة. غير ذلك: fetch عادي بلا keepalive.
let keepaliveMode = false;
export function setKeepalive(v) { keepaliveMode = !!v; }

async function post(url, body, { retries = RETRY.maxRetries } = {}) {
  let attempt = 0;
  for (;;) {
    let err;
    try {
      const r = await fetch(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        ...(keepaliveMode ? { keepalive: true } : {}),
      });
      if (r.ok) return;
      err = new Error('HTTP ' + r.status); err.status = r.status;
      const ra = Number(r.headers?.get?.('retry-after'));
      if (Number.isFinite(ra) && ra > 0) err.retryAfterMs = ra * 1000;
    } catch (e) { err = e; if (!err.status) err.network = true; }
    if (!(err.network || retryable(err.status)) || attempt >= retries) throw err;
    const backoff = Math.min(RETRY.maxMs, RETRY.baseMs * 2 ** attempt) * (0.75 + Math.random() * 0.5);
    await sleep(Math.min(RETRY.maxMs, Math.max(err.retryAfterMs || 0, backoff)));
    attempt++;
  }
}

const DOC = id => 'bs_sessdoc_' + id;
const PK_PREFIX = 'bs_pending_';

export function clearSessionDoc(id) {
  try { localStorage.removeItem(DOC(id)); } catch { /* تجاهل */ }
}

function getStoredDoc(id) {
  try { return JSON.parse(localStorage.getItem(DOC(id)) || 'null'); } catch { return null; }
}

// دفعة يرفضها الخادم نهائياً (400/413) لا تفيد إعادتها وقد تسدّ الطابور للأبد: نسجّلها ظاهرةً ونتخطاها.
// ويكشف التصدير الفجوة لاحقاً (missing_chunks في sessions.csv).
function recordDropped(id, chunk, status) {
  (globalThis.__droppedChunks ||= []).push({ sid: id, seq: chunk.seq, status });
  console.warn(`chunk ${chunk.seq} rejected by server (HTTP ${status}) and skipped`);
}

async function writeLocalChunkWithRecovery(id, chunk) {
  try {
    await post('/api/chunk', { sid: id, ...chunk });
  } catch (e) {
    if (e.status === 400 || e.status === 413) { recordDropped(id, chunk, e.status); return 'dropped'; }
    // 404: ملف الجلسة غير موجود (مثلاً حُذف مجلد data). نعيد إنشاءه ببيانات الجلسة ثم نكرر.
    if (e.status !== 404) throw e;
    const doc = getStoredDoc(id);
    if (!doc) throw e;
    await post('/api/session', doc);
    try { await post('/api/chunk', { sid: id, ...chunk }); }
    catch (e2) { if (e2.status === 400 || e2.status === 413) { recordDropped(id, chunk, e2.status); return 'dropped'; } throw e2; }
  }
  return 'ok';
}

export async function drainOrphanedPending(activeSid = '') {
  if (!isLocal()) return 0;
  let drained = 0;
  let keys = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(PK_PREFIX)) keys.push(k);
    }
  } catch { return 0; }
  for (const k of keys) {
    const sid = k.slice(PK_PREFIX.length);
    if (!sid || sid === activeSid) continue;
    let items;
    try { items = JSON.parse(localStorage.getItem(k) || '[]'); } catch { items = []; }
    if (!Array.isArray(items) || !items.length) {
      try { localStorage.removeItem(k); clearSessionDoc(sid); } catch { /* تجاهل */ }
      continue;
    }
    try {
      while (items.length) {
        await writeLocalChunkWithRecovery(sid, items[0]);
        items.shift();
        drained++;
      }
      localStorage.removeItem(k);
      clearSessionDoc(sid);
    } catch {
      try { localStorage.setItem(k, JSON.stringify(items)); } catch { /* تجاهل */ }
    }
  }
  return drained;
}

export async function createSink() {
  if (isLocal()) {
    globalThis.__chunks = []; globalThis.__sessionDoc = null;
    globalThis.__dump = () => ({ session: globalThis.__sessionDoc, chunks: globalThis.__chunks });
    return {
      local: true,
      setKeepalive,
      async createSession(id, doc) {
        const full = { id, ...doc };
        globalThis.__sessionDoc = full;
        try { localStorage.setItem(DOC(id), JSON.stringify(full)); } catch { /* تجاهل */ }
        await post('/api/session', full, { retries: 4 });
      },
      async writeChunk(id, chunk) {
        await writeLocalChunkWithRecovery(id, chunk);
        globalThis.__chunks.push({ sid: id, ...chunk });
      },
      // عند إغلاق الصفحة: sendBeacon أولاً. لو رفضه المتصفح (حصة 64KB) نطلق fetch(keepalive) ونُرجع false،
      // فتبقى الدفعة محفوظة في localStorage وتُعاد عند الفتح القادم (الخادم يتجاهل التكرار حسب sid+seq).
      sendBeacon(id, chunk) {
        const payload = JSON.stringify({ sid: id, ...chunk });
        let ok = false;
        try {
          ok = typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function'
            && navigator.sendBeacon('/api/chunk', new Blob([payload], { type: 'application/json' }));
        } catch { ok = false; }
        if (ok) { globalThis.__chunks.push({ sid: id, ...chunk }); return true; }
        try {
          fetch('/api/chunk', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: payload, keepalive: true }).catch(() => {});
        } catch { /* تجاهل */ }
        return false;
      },
    };
  }
  const app = await import(`https://www.gstatic.com/firebasejs/${V}/firebase-app.js`);
  const fs = await import(`https://www.gstatic.com/firebasejs/${V}/firebase-firestore.js`);
  const db = fs.getFirestore(app.initializeApp(CONFIG.firebase));
  return {
    local: false,
    async createSession(id, doc) { await fs.setDoc(fs.doc(db, 'sessions', id), { ...doc, createdAt: fs.serverTimestamp() }); },
    async writeChunk(id, c) { await fs.setDoc(fs.doc(db, 'sessions', id, 'chunks', String(c.seq).padStart(5, '0')), c); },
    sendBeacon() { return false; },
  };
}
