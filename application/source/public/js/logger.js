// طبقة التسجيل: عينات 40 Hz (25ms)، أحداث، توقعات، تقسيم دفعات حسب الحجم، ورفع آمن بدون فقدان.
import { CONFIG } from './config.js';
import * as store from './store.js';
import { rectDistance, decide, newPredictorState } from './lib/predictor.js';
import { syncScrollHover } from './lib/hover.js';
import { createChunkQueue, estimateBufBytes } from './lib/queue.js';
import { prewarm, setOnCall, setOnPrewarm } from './api.js';
import { mouseLikeEvent } from './lib/wheel.js';

let S = null, sink = null, queue = null, onStatus = () => {};
let perfBase = 0; // Date.now() - S.startEpoch - performance.now()
let getPageContext = () => ({ cn: 0, ct: 0, fr: null, sl: 0, sf: 0 });
let onUnload = () => {};
let onFnCall = () => {};

const pNow = () => performance.now();
const r0 = v => Math.round(v);
const r1 = v => Math.round(v * 10) / 10;

export function safeRoute(raw = location.pathname + location.search) {
  const s = String(raw || '/');
  const qi = s.indexOf('?');
  const path = qi >= 0 ? s.slice(0, qi) : s;
  if (path !== '/search') return s;
  const q = qi >= 0 ? new URLSearchParams(s.slice(qi + 1)).get('q') : '';
  return q && q.trim() ? '/search?has_q=1' : '/search';
}
const fullRoute = () => safeRoute();

export const tNow = () => (S ? Math.max(0, r1(perfBase + pNow())) : 0);
const perfToSessionMs = p => (S ? Math.max(0, r1(perfBase + p)) : 0);

// كل نداء دالة فعلي: يُسجَّل بوقت بدء الطلب، ويُعلَّم الـpod دافئاً في المتنبئ.
setOnCall((fn, ms, mode, params, perfAt) => {
  if (!S) return;
  const t = perfToSessionMs(perfAt);
  const act = params?.action || (params?.create ? 'create' : '');
  logEvent('fn_call', {
    fn,
    t,
    extra: {
      ms,
      mode,
      act,
      dedup_hint: params?._dedupHint || 0,
    },
  });
  pstate.warm.set(fn, t + CONFIG.keepAliveMs);
  onFnCall({ fn, act, params: params || {}, t });
});

setOnPrewarm((fn, rttMs, meta, perfAt) => {
  if (!S) return;
  logEvent('prewarm_done', {
    fn,
    t: perfToSessionMs(perfAt + rttMs),
    extra: { rtt_ms: rttMs, cold: meta?.cold ?? null, uptime_ms: meta?.uptime_ms ?? null, init_ms: meta?.init_ms ?? null },
  });
});

export function setPageContextProvider(fn) { getPageContext = fn || getPageContext; }
export function setOnUnload(fn) { onUnload = fn || (() => {}); }
export function setOnFnCall(fn) { onFnCall = fn || (() => {}); }

const cur = { x: 0, y: 0, lastX: 0, lastY: 0, lastT: 0, moved: false, seen: false, pt: '' };
const hover = { id: '', fn: '', start: 0 };
let lastScrollX = 0, lastScrollY = 0, lastSampleAt = 0, timers = [];
let pstate = newPredictorState(), lastPredFn = '';
let lastWheelTs = null, lastWheelLogAt = 0, wheelSamp = [];
let touchSeen = false, touchCount = 0, wheelN = 0, wheelNotch = 0, lastSampleT = 0;
let lastTouchMoveLog = -Infinity, lastDownPt = '';
let resizeTimer = null, unloading = false;
const inputTypes = new Set();
const lastFieldInput = new Map();

const PK = () => 'bs_pending_' + (S ? S.sid : '');
const savePending = items => {
  if (!S) return;
  try {
    if (items.length) localStorage.setItem(PK(), JSON.stringify(items));
    else localStorage.removeItem(PK());
  } catch (err) {
    onStatus(false, err);
  }
};
const loadPending = () => {
  if (!S) return [];
  try { return JSON.parse(localStorage.getItem(PK()) || '[]'); } catch { return []; }
};

function maybeFlush() {
  if (!queue) return;
  if (queue.buf.s.length >= CONFIG.maxSamplesPerChunk || estimateBufBytes(queue.buf.s, queue.buf.e) >= CONFIG.maxChunkBytes) {
    queue.flush();
  }
}

export function logEvent(type, fields = {}, skipFlush = false) {
  if (!S || !queue) return;
  queue.buf.e.push({ t: tNow(), type, r: fullRoute(), ...fields });
  if (!skipFlush) maybeFlush();
}

function collectTargets() {
  const vw = innerWidth, vh = innerHeight, out = [];
  for (const el of document.querySelectorAll('[data-fn]')) {
    if (el.disabled) continue;
    const b = el.getBoundingClientRect();
    if (b.width === 0 || b.height === 0 || b.bottom < 0 || b.top > vh || b.right < 0 || b.left > vw) continue;
    out.push({ id: el.dataset.target, fn: el.dataset.fn, l: b.left, t: b.top, r: b.right, b: b.bottom });
  }
  return out;
}

function nearest5(targets, x, y, vx, vy) {
  const speed = Math.hypot(vx, vy);
  return targets.map(t => {
    const d = rectDistance(t, x, y);
    let cos = 0;
    if (speed > 5 && d > 0) {
      const dx = (t.l + t.r) / 2 - x, dy = (t.t + t.b) / 2 - y;
      cos = (vx * dx + vy * dy) / (speed * (Math.hypot(dx, dy) || 1));
    }
    return [t.id, r0(d), Math.round(cos * 100) / 100];
  }).sort((a, b) => a[1] - b[1]).slice(0, 5);
}

function tick() {
  if (!S || !queue || !cur.seen || document.hidden) return;
  const n = pNow();
  const sx = scrollX, sy = scrollY;
  const scrolled = sy !== lastScrollY || sx !== lastScrollX;
  if (!cur.moved && !scrolled && n - lastSampleAt < CONFIG.idleSampleMs) return;

  const isFirst = lastSampleT === 0;
  let vx = 0, vy = 0, svy = 0;
  if (!isFirst) {
    const dt = Math.max((n - (cur.lastT || n - CONFIG.sampleMs)) / 1000, 0.001);
    vx = (cur.x - cur.lastX) / dt;
    vy = (cur.y - cur.lastY) / dt;
    svy = (sy - lastScrollY) / dt;
  }
  cur.lastX = cur.x; cur.lastY = cur.y; cur.lastT = n; cur.moved = false;
  lastScrollX = sx; lastScrollY = sy; lastSampleAt = n;

  const targets = collectTargets();
  if (scrolled) {
    syncScrollHover(hover, targets, cur.x, cur.y, n, {
      onLeave: why => leaveHover(why),
      onEnter: (id, fn) => logEvent('hover_enter', { target_id: id, fn, extra: { via: 'scroll' } }),
    });
  }
  const hd = hover.id ? Math.max(0, r0(n - hover.start)) : 0;
  const tn = tNow(), dtMs = isFirst ? 0 : r1(tn - lastSampleT); lastSampleT = tn;
  const maxScroll = Math.max(0, (document.documentElement?.scrollHeight || 0) - innerHeight);
  const sd = maxScroll > 0 ? Math.min(1, Math.max(0, Math.round((sy / maxScroll) * 100) / 100)) : 0;
  const ctx = getPageContext();

  const smp = {
    t: tn, dt: dtMs, x: r0(cur.x), y: r0(cur.y), vx: r0(vx), vy: r0(vy),
    sx: r0(sx), sy: r0(sy), svy: r0(svy), sd, pt: cur.pt || 'mouse',
    h: hover.id, hd, nn: nearest5(targets, cur.x, cur.y, vx, vy), r: fullRoute(),
    cn: ctx.cn ?? 0, sl: ctx.sl ?? 0, sf: ctx.sf ?? 0,
  };
  if (ctx.fr !== null && ctx.fr !== undefined) smp.fr = ctx.fr;
  queue.buf.s.push(smp);

  // Predict only on fine/mouse pointer samples (do not mix touch coordinates into mouse intent model).
  if (cur.pt === 'mouse' || !cur.pt) {
    const res = decide({ x: cur.x, y: cur.y, vx, vy, svy, hoverId: hover.id, hoverMs: hd, targets },
      pstate, CONFIG.predictor, CONFIG.coldStartMs, CONFIG.keepAliveMs, tn);
    if (res.cand && (res.issue || (res.cand.fn !== lastPredFn && res.cand.s >= 0.3))) {
      lastPredFn = res.cand.fn;
      logEvent('prediction', {
        fn: res.cand.fn,
        target_id: res.cand.id,
        pt: cur.pt || 'mouse',
        extra: { s: Math.round(res.cand.s * 100) / 100, tHat: r0(res.cand.tHat), issue: res.issue, why: res.reason, mode: CONFIG.mode, model: 'rule' },
      });
      if (res.issue) prewarm(res.cand.fn);
    }
  }
  maybeFlush();
}

export async function flush() {
  if (!S || !queue) return true;
  return queue.flush();
}

export const pendingCount = () => (queue ? queue.pendingCount() : 0);

function leaveHover(why = 'switch') {
  if (!hover.id) return;
  logEvent('hover_leave', {
    target_id: hover.id,
    fn: hover.fn,
    extra: { ms: Math.max(0, r0(pNow() - hover.start)), why },
  });
  hover.id = '';
  hover.fn = '';
  hover.start = 0;
}

function fieldState(el) {
  const field = el.dataset?.field || (el.dataset?.target === 'search-box' ? 'search' : '');
  if (!field) return null;
  let filled = 0, len = 0;
  if (el.type === 'checkbox') {
    filled = el.checked ? 1 : 0;
    len = filled;
  } else if (el.type === 'radio') {
    const grp = document.querySelectorAll(`input[name="${CSS.escape(el.name)}"]`);
    filled = [...grp].some(r => r.checked) ? 1 : 0;
    len = filled;
  } else {
    const v = el.value || '';
    len = v.trim().length;
    filled = len > 0 ? 1 : 0;
  }
  return { field, filled, len, fr: getPageContext().fr };
}

function bind() {
  document.addEventListener('pointermove', e => {
    const pt = e.pointerType || '';
    if (pt) inputTypes.add(pt);
    cur.x = e.clientX; cur.y = e.clientY; cur.pt = pt; cur.moved = true;
    if (!cur.seen) { cur.seen = true; cur.lastX = e.clientX; cur.lastY = e.clientY; cur.lastT = pNow(); }
    if (pt && pt !== 'mouse') {
      const n = pNow();
      if (n - lastTouchMoveLog >= 200 && touchCount < 50) {
        lastTouchMoveLog = n;
        touchSeen = true; touchCount++;
        logEvent('touch_detected', { pt, extra: { type: pt, via: 'move' } });
      }
    }
  }, { passive: true });

  document.addEventListener('pointerdown', e => {
    const pt = e.pointerType || '';
    if (pt) inputTypes.add(pt);
    lastDownPt = pt;
    if (pt && pt !== 'mouse' && touchCount < 50) {
      touchSeen = true; touchCount++;
      logEvent('touch_detected', { pt, extra: { type: pt, via: 'down' } });
    }
    const el = e.target.closest?.('[data-target]');
    if (el) logEvent('pointerdown', { target_id: el.dataset.target, fn: el.dataset.fn || '', x: r0(e.clientX), y: r0(e.clientY), pt });
  }, { passive: true, capture: true });

  for (const type of ['pointerup', 'pointercancel']) {
    document.addEventListener(type, e => {
      const pt = e.pointerType || lastDownPt || '';
      const el = e.target.closest?.('[data-target]');
      if (el) logEvent(type, { target_id: el.dataset.target, fn: el.dataset.fn || '', x: r0(e.clientX), y: r0(e.clientY), pt });
    }, { passive: true, capture: true });
  }

  // فحص العجلة أثناء الجلسة + تسجيل أحداث التمرير المختصرة.
  document.addEventListener('wheel', e => {
    const gap = lastWheelTs === null ? null : e.timeStamp - lastWheelTs; lastWheelTs = e.timeStamp;
    const ml = mouseLikeEvent(e, gap) ? 1 : 0;
    wheelN++; if (ml) wheelNotch++;
    if (wheelSamp.length < 20) wheelSamp.push(`${r0(e.deltaY)}/${e.deltaMode}/${e.wheelDeltaY}/${gap === null ? '' : r0(gap)}`);
    const n = pNow();
    if (n - lastWheelLogAt >= 50) {
      lastWheelLogAt = n;
      logEvent('wheel', { extra: { dy: r0(e.deltaY), dx: r0(e.deltaX), sx: r0(scrollX), sy: r0(scrollY), ml } });
    }
  }, { passive: true, capture: true });

  document.addEventListener('mouseover', e => {
    const el = e.target.closest?.('[data-target]');
    const id = el ? el.dataset.target : '';
    if (id === hover.id) return;
    leaveHover('switch');
    if (id) {
      hover.id = id;
      hover.fn = el.dataset.fn || '';
      hover.start = pNow();
      logEvent('hover_enter', { target_id: id, fn: hover.fn });
    }
  }, { passive: true });

  document.addEventListener('mouseleave', () => leaveHover('viewport_leave'), { passive: true });

  document.addEventListener('click', e => {
    const el = e.target.closest?.('[data-target]');
    if (el) {
      const pt = e.pointerType || (e.detail === 0 ? 'keyboard' : lastDownPt || 'mouse');
      logEvent('click', { target_id: el.dataset.target, fn: el.dataset.fn || '', x: r0(e.clientX), y: r0(e.clientY), via: e.detail === 0 ? 'key' : 'ptr', pt });
    }
  }, true);

  document.addEventListener('focusin', e => {
    const st = fieldState(e.target);
    if (st) logEvent('field_focus', { target_id: e.target.dataset.target || '', fn: e.target.dataset.fn || '', extra: st });
  }, { passive: true, capture: true });

  document.addEventListener('focusout', e => {
    const st = fieldState(e.target);
    if (st) logEvent('field_blur', { target_id: e.target.dataset.target || '', fn: e.target.dataset.fn || '', extra: st });
  }, { passive: true, capture: true });

  const onFieldChange = e => {
    const el = e.target;
    const st = fieldState(el);
    if (!st) return;
    const discrete = el.tagName === 'SELECT' || el.type === 'checkbox' || el.type === 'radio';
    if (e.type === 'input' && discrete) return;
    if (e.type === 'change' && !discrete) return;
    const n = pNow();
    if (!discrete && n - (lastFieldInput.get(st.field) || -Infinity) < 200) return;
    lastFieldInput.set(st.field, n);
    logEvent('field_input', { target_id: el.dataset.target || '', fn: el.dataset.fn || '', extra: st });
  };
  document.addEventListener('input', onFieldChange, { passive: true, capture: true });
  document.addEventListener('change', onFieldChange, { passive: true, capture: true });

  addEventListener('resize', () => {
    if (!S) return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!S) return;
      logEvent('resize', { extra: { vw: innerWidth, vh: innerHeight, dpr: devicePixelRatio, sh: document.documentElement?.scrollHeight || 0 } });
      logLayout('resize');
    }, 150);
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) leaveHover('hidden');
    else unloading = false;
    logEvent('visibility', { extra: { v: document.visibilityState } }, unloading);
    // عند الإخفاء قد يُغلق التبويب: نرفع بـkeepalive إلا إذا كان pagehide قد بدأ التفريغ التزامني بالفعل (منع سبق seq).
    sink?.setKeepalive?.(!!document.hidden);
    if (document.hidden && !unloading) flush();
  });

  addEventListener('pageshow', () => {
    unloading = false;
    sink?.setKeepalive?.(false);
  });

  addEventListener('pagehide', () => {
    if (!S || !queue) return;
    unloading = true;
    onUnload();
    logEvent('pagehide', { extra: { pending: pendingCount() } }, true);
    queue.flushOnUnload();
  });
}

let bound = false;
export async function startLogger(session, theSink, statusCb) {
  const resume = S && S.sid === session.sid;
  S = session; sink = theSink; onStatus = statusCb || onStatus;
  perfBase = Date.now() - S.startEpoch - pNow();
  if (!resume) resetState();
  queue = createChunkQueue({
    maxBytes: CONFIG.maxChunkBytes,
    writeChunk: chunk => sink.writeChunk(S.sid, chunk),
    sendBeacon: chunk => sink.sendBeacon(S.sid, chunk),
    loadPending,
    savePending,
    nextSeq: () => {
      S.seq = (S.seq || 0) + 1;
      store.update(s => { s.seq = S.seq; });
      return S.seq;
    },
    onStatus,
  });
  if (queue.getPending().length) queue.flush();
  if (!bound) { bind(); bound = true; }
  timers.forEach(clearInterval);
  timers = [setInterval(tick, CONFIG.sampleMs), setInterval(() => flush(), CONFIG.flushMs)];
}

export function resetHover(why = 'nav') { leaveHover(why); }
export function resetScroll() { lastScrollX = scrollX; lastScrollY = scrollY; }
export function stopSampling() { if (timers[0]) { clearInterval(timers[0]); timers[0] = null; } clearTimeout(resizeTimer); }
export function resumeFlushTimer() { if (S && !timers[1]) timers[1] = setInterval(() => flush(), CONFIG.flushMs); }
export function stopLogger() { timers.forEach(clearInterval); timers = []; clearTimeout(resizeTimer); }
// بعد التأكد من تفريغ كل الدفعات: ننهي الجلسة في المسجّل كي لا تتسرب أحداث شاشة الختام إلى جلسة المشارك التالي.
export function endLogger() { queue?.clear(); queue = null; S = null; resetState(); }
function resetState() {
  unloading = false;
  pstate = newPredictorState(); lastPredFn = ''; touchSeen = false; touchCount = 0;
  wheelN = 0; wheelNotch = 0; lastWheelTs = null; lastWheelLogAt = 0; wheelSamp = [];
  lastSampleT = 0; lastSampleAt = 0; lastScrollX = 0; lastScrollY = 0; lastTouchMoveLog = -Infinity; lastDownPt = '';
  cur.seen = false; cur.moved = false; cur.pt = '';
  hover.id = ''; hover.fn = ''; hover.start = 0;
  inputTypes.clear(); lastFieldInput.clear();
}
export const isTouchSeen = () => touchSeen;
export const wheelStats = () => ({ wheel_n: wheelN, wheel_notch: wheelNotch, wheel_sample: wheelSamp.join(';') });
export const inputSummary = () => ({ input_types: [...inputTypes] });

function isFixedEl(el) {
  for (let node = el; node && node.nodeType === 1; node = node.parentElement) {
    const pos = getComputedStyle(node).position;
    if (pos === 'fixed' || pos === 'sticky') return 1;
  }
  return 0;
}

// مواضع الأهداف (للإعادة والتطبيع): تُسجَّل عند pageview وresize وتغيّر حالة الأزرار.
export function logLayout(reason = 'pageview') {
  const out = [];
  for (const el of document.querySelectorAll('[data-target]')) {
    const b = el.getBoundingClientRect();
    if (b.width === 0 || b.height === 0) continue;
    const fixed = isFixedEl(el);
    const l = fixed ? r0(b.left) : r0(b.left + scrollX);
    const t = fixed ? r0(b.top) : r0(b.top + scrollY);
    const r = fixed ? r0(b.right) : r0(b.right + scrollX);
    const bt = fixed ? r0(b.bottom) : r0(b.bottom + scrollY);
    out.push([el.dataset.target, el.dataset.fn || '', l, t, r, bt, fixed, el.disabled ? 1 : 0]);
  }
  logEvent('layout', {
    extra: {
      vw: innerWidth,
      vh: innerHeight,
      dpr: devicePixelRatio,
      sw: document.documentElement?.scrollWidth || innerWidth,
      sh: document.documentElement?.scrollHeight || innerHeight,
      reason,
      targets: out,
    },
  });
}
