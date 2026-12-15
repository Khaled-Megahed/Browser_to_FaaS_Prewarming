// تحويل بيانات الجلسات إلى ملفات CSV وحساب الـlabel. دوال نقية، تعمل بلا اتصال.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CONFIG, FUNCTIONS } from '../public/js/config.js';
import { predict } from '../public/js/lib/predictor.js';

export const DEFAULT_EXCLUDE_FILE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'data', 'exclude_sessions.json');
const TASK_UI_IDS = new Set(['task-done', 'free-go', 'free-skip', 'free-end']);
const TASKBAR_BANNER_ID = 'taskbar-banner';
const VEL_WINDOW_MS = 125;
const ZERO_MOTION_WINDOW_MS = 500;
const ZERO_MOTION_PX = 5;
const esc = v => {
  if (v === undefined || v === null) return '';
  const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
  return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
};
export const toCsv = (cols, rows) => [cols.join(','), ...rows.map(r => cols.map(c => esc(r[c])).join(','))].join('\n') + '\n';

export const SESSION_COLS = [
  'session_id', 'participant_code', 'input_type', 'wheel_check', 'wheel_why', 'platform',
  'viewport_w', 'viewport_h', 'dpr', 'browser_family', 'consent_version', 'consent_hash',
  'app_version', 'protocol_version', 'study_version', 'declared_device', 'input_device', 'device_reclassified', 'pointer_type', 'user_agent_coarse',
  'initial_credit', 'task_order', 'created_at', 'start_epoch_ms', 'duration_ms', 'task_time_ms',
  'tasks_completed', 'samples_per_min', 'max_hidden_ms', 'touch_events', 'wheel_n', 'wheel_notch',
  'effective_hz', 'chunk_count', 'missing_chunks', 'corrupt_chunks', 'upload_complete',
  'pilot', 'valid', 'exclude_reason',
];
export const EVENT_COLS = [
  'session_id', 'participant_code', 'seq', 't_ms', 'epoch_ms', 'type', 'route', 'route_tpl',
  'target_id', 'target_fn', 'x', 'y', 'via', 'pointer_type', 'is_zero_motion_click', 'extra', 'phase', 'task', 'trial_id',
];
export const SAMPLE_COLS = [
  'session_id', 'participant_code', 't_ms', 'epoch_ms', 'dt_ms', 'x', 'y', 'vx', 'vy',
  'speed', 'heading_deg', 'scroll_x', 'scroll_y', 'scroll_v', 'scroll_depth', 'pointer_type',
  'hover_id', 'hover_ms', 'dom_hover_id', 'dom_hover_ms', 'route', 'cart_count', 'form_filled_ratio', 'search_len', 'search_focused',
  'd1', 'd2', 'd3', 'd4', 'd5', 'id1', 'id2', 'id3', 'id4', 'id5', 'cos1', 'cos2', 'cos3', 'cos4', 'cos5',
  'phase', 'task', 'trial_id', 'is_task_ui',
];
export const LABELED_COLS = [...SAMPLE_COLS, 'next_target_fn', 'time_to_click_ms', 'label_valid', 'session_valid'];
export const HIT_COLS = ['session_id', 'participant_code', 'trial_id', 'request_t_ms', 'fn', 'predicted_top1', 'issued', 'lead_ms', 'cold_start_ms', 'already_warm', 'potentially_useful', 'useful', 'is_zero_motion_click'];
export const ISSUE_COLS = ['session_id', 'participant_code', 'trial_id', 't_ms', 'fn', 'hit', 'lead_ms', 'wasted'];
export const FNCALL_COLS = ['session_id', 'participant_code', 'trial_id', 't_ms', 'epoch_ms', 'fn', 'mode', 'ms', 'act', 'route', 'route_tpl', 'is_deduped', 'is_zero_motion_click', 'task', 'phase'];
export const RULE_HIT_COLS = [
  'session_id', 'participant_code', 'trial_id', 'request_t_ms', 'fn', 'issued',
  'lead_ms', 'cold_start_ms', 'already_warm', 'hit_type', 'saved_ms',
  'reactive_latency_ms', 'rule_latency_ms', 'is_zero_motion_click',
];
export const RULE_ISSUE_COLS = ['session_id', 'participant_code', 'trial_id', 't_ms', 'fn', 'target_id', 'score', 't_hat_ms', 'hit', 'lead_ms', 'saved_ms', 'wasted'];
export const TARGETMAP_COLS = ['session_id', 'participant_code', 't_ms', 'route', 'vw', 'vh', 'dpr', 'scroll_h', 'reason', 'target_id', 'target_fn', 'left', 'top', 'right', 'bottom', 'is_fixed', 'disabled'];

export function loadDiskSessions(dir, { warn = true } = {}) {
  const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter(f => f.endsWith('.jsonl')).sort() : [];
  return files.map(f => {
    let badLines = 0;
    const lines = fs.readFileSync(path.join(dir, f), 'utf8').split('\n').filter(Boolean).map(l => {
      try { return JSON.parse(l); } catch { badLines++; return null; }
    }).filter(Boolean);
    const meta = lines.find(l => l.type === 'session');
    if (!meta) return null;
    const bySeq = new Map();
    for (const l of lines) if (l.type === 'chunk') bySeq.set(l.seq, { seq: l.seq, tStart: l.tStart, data: l.data });
    if (badLines && warn) console.warn('تحذير: ' + badLines + ' سطر تالف تم تخطيه في ' + f);
    return { id: meta.id, meta, chunks: [...bySeq.values()].sort((x, y) => x.seq - y.seq), badLines };
  }).filter(Boolean);
}

export function routeTemplate(route = '') {
  const p = String(route).split('?')[0] || '/';
  if (/^\/book\/[^/]+\/reviews$/.test(p)) return '/book/:id/reviews';
  if (p.startsWith('/book/')) return '/book/:id';
  if (p.startsWith('/order/')) return '/order/:id';
  return p;
}

export function startEpochOf(session, events = []) {
  return session?.meta?.device?.startEpoch ?? events.find(e => e.type === 'session_start')?.extra?.startEpoch ?? '';
}

export function protocolVersionOf(session, events = []) {
  return session?.meta?.protocol_version
    || events.find(e => e.type === 'session_start')?.extra?.cfg?.protocol_version
    || 'v1_manual';
}

const r1 = v => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 10) / 10 : '');

// session: {id, meta:{participant,device,consent,appVersion,taskOrder,createdAt}, chunks:[{seq,data}]}
export function parseSession(session) {
  const samples = [], events = [];
  let bad = 0;
  for (const c of [...session.chunks].sort((a, b) => a.seq - b.seq)) {
    let d; try { d = JSON.parse(c.data); } catch { bad++; continue; }
    samples.push(...(d.s || [])); events.push(...(d.e || []));
  }
  samples.sort((a, b) => a.t - b.t); events.sort((a, b) => a.t - b.t);
  return { samples, events, bad };
}

// طلب دالة فعلي = حدث fn_call (وليس مجرد click). نداءان لنفس الدالة خلال 300ms يُدمجان في trial_id واحد.
export const isTargetEvent = e => e.type === 'fn_call' && !!e.fn;

export function annotateFnCalls(events, sid = '') {
  const prefix = String(sid || 'session').slice(0, 8);
  const sorted = events.filter(isTargetEvent).sort((a, b) => a.t - b.t);
  const callsByRef = new Map();
  const requests = [];
  const lastByFn = new Map();
  let idx = 0;
  for (const e of sorted) {
    const prev = lastByFn.get(e.fn);
    if (prev && e.t - prev.t <= 300) {
      callsByRef.set(e, { trial_id: prev.trial_id, is_deduped: 0 });
    } else {
      idx++;
      const trial_id = `${prefix}-T${String(idx).padStart(3, '0')}`;
      const tagged = { ...e, trial_id };
      lastByFn.set(e.fn, { t: e.t, trial_id });
      callsByRef.set(e, { trial_id, is_deduped: 1 });
      requests.push(tagged);
    }
  }
  return { callsByRef, requests };
}

export function requestsOf(events) {
  return annotateFnCalls(events).requests;
}

function visibilitySpansOf(events, endT) {
  const hiddenStarts = [];
  const hiddenSpans = [];
  let hOpen = null;
  for (const e of events) {
    if (e.type !== 'visibility') continue;
    if (e.extra?.v === 'hidden') {
      hiddenStarts.push(e.t);
      if (hOpen === null) hOpen = e.t;
    } else if (e.extra?.v === 'visible' && hOpen !== null) {
      hiddenSpans.push([hOpen, e.t]);
      hOpen = null;
    }
  }
  if (hOpen !== null) hiddenSpans.push([hOpen, endT]);
  return { hiddenStarts, hiddenSpans };
}

function spansOverlap(spans, tA, tB) {
  for (const [a, b] of spans) if (b > tA && a < tB) return true;
  return false;
}

// تحديد النقرات الساكنة (zero-motion repeat clicks): إزاحة المسار < 5px خلال آخر 500ms.
export function isZeroMotionAt(samples, t, eventX = null, eventY = null, windowMs = ZERO_MOTION_WINDOW_MS, minDispPx = ZERO_MOTION_PX) {
  if (!samples.length) return 0;
  let lo = 0, hi = samples.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t) lo = mid + 1; else hi = mid - 1;
  }
  const endIdx = hi;
  if (endIdx < 0 || t - samples[endIdx].t > windowMs * 3) return 0;
  let startIdx = endIdx;
  while (startIdx > 0 && t - samples[startIdx - 1].t <= windowMs) startIdx--;
  // نبض السكون في logger.js يكتب عينة كل ~525ms، لذا نضمن شمول العينة السابقة إذا وقعت عينة واحدة فقط داخل النافذة.
  if (startIdx === endIdx && startIdx > 0 && t - samples[startIdx - 1].t <= windowMs * 3) startIdx--;
  if (startIdx === endIdx) {
    if (typeof eventX === 'number' && typeof eventY === 'number') {
      return Math.hypot(eventX - samples[endIdx].x, eventY - samples[endIdx].y) < minDispPx ? 1 : 0;
    }
    return 0;
  }
  let dist = 0;
  for (let i = startIdx + 1; i <= endIdx; i++) {
    dist += Math.hypot(samples[i].x - samples[i - 1].x, samples[i].y - samples[i - 1].y);
    if (dist >= minDispPx) return 0;
  }
  if (typeof eventX === 'number' && typeof eventY === 'number') {
    dist += Math.hypot(eventX - samples[endIdx].x, eventY - samples[endIdx].y);
  }
  return dist < minDispPx ? 1 : 0;
}

// استخراج عناصر layout النشطة وقمة شريط المهام السفلي وقيم الإزاحة المتزامنة مع التمرير.
function buildLayoutTimeline(samples, events) {
  const layouts = events.filter(e => e.type === 'layout');
  let sPtr = 0;
  return layouts.map(le => {
    while (sPtr + 1 < samples.length && Math.abs(samples[sPtr + 1].t - le.t) <= Math.abs(samples[sPtr].t - le.t)) sPtr++;
    const syAtLayout = samples.length ? (samples[sPtr].sy ?? 0) : 0;
    const rawTargets = le.extra?.targets || [];
    const byId = new Map();
    let minTaskUiTop = Infinity;
    for (const row of rawTargets) {
      const tObj = {
        id: row[0], fn: row[1] || '', l: row[2], t: row[3], r: row[4], b: row[5],
        isFixed: row[6] ? 1 : 0, disabled: row[7] ? 1 : 0,
      };
      byId.set(tObj.id, tObj);
      if (TASK_UI_IDS.has(tObj.id) && tObj.t < minTaskUiTop) minTaskUiTop = tObj.t;
    }
    // شريط المهام السفلي ثابت وله padding علوي 10px في v1_manual؛ وفي v2_auto نستخدم صندوق taskbar-banner الفعلي.
    const taskbarTop = Number.isFinite(minTaskUiTop) ? Math.max(0, minTaskUiTop - 10) : null;
    const banner = byId.get(TASKBAR_BANNER_ID);
    const taskbarRect = banner ? { l: banner.l, t: banner.t, r: banner.r, b: banner.b } : null;
    return { t: le.t, route: le.r, syAtLayout, taskbarTop, taskbarRect, byId, rawTargets: [...byId.values()] };
  });
}

function visibleTargetsAt(layout, smp, protocolVersion = 'v1_manual') {
  if (!layout) return [];
  const dSy = (smp.sy ?? 0) - layout.syAtLayout;
  const maxBottom = layout.taskbarTop;
  const rect = layout.taskbarRect;
  const out = [];
  for (const trg of layout.rawTargets) {
    if (TASK_UI_IDS.has(trg.id) || trg.id === TASKBAR_BANNER_ID || trg.disabled || !trg.fn) continue;
    const t = trg.isFixed ? trg.t : trg.t - dSy;
    const b = trg.isFixed ? trg.b : trg.b - dSy;
    if (protocolVersion === 'v2_auto') {
      if (rect && !trg.isFixed && trg.l < rect.r && trg.r > rect.l && b > rect.t && t < rect.b) {
        if (t >= rect.t) continue;
        const clippedB = Math.min(b, rect.t);
        if (clippedB <= t) continue;
        out.push({ id: trg.id, fn: trg.fn, l: trg.l, t, r: trg.r, b: clippedB });
      } else {
        out.push({ id: trg.id, fn: trg.fn, l: trg.l, t, r: trg.r, b });
      }
    } else if (maxBottom !== null && !trg.isFixed) {
      if (t >= maxBottom) continue;
      const clippedB = Math.min(b, maxBottom);
      if (clippedB <= t) continue;
      out.push({ id: trg.id, fn: trg.fn, l: trg.l, t, r: trg.r, b: clippedB });
    } else {
      out.push({ id: trg.id, fn: trg.fn, l: trg.l, t, r: trg.r, b });
    }
  }
  return out;
}

// معالجة مسبقة للجلسة: تنعيم السرعة (125ms)، حجب شريط المهام السفلي (v1_manual وv2_auto)، والـ hover الهندسي أثناء التمرير.
export function preprocessSession(samples, events, opts = {}) {
  const protocolVersion = opts.protocolVersion || protocolVersionOf(null, events);
  const isV2 = protocolVersion === 'v2_auto';
  const endEv = events.find(e => e.type === 'session_end');
  const endT = opts.endT ?? (endEv ? endEv.t : Math.max(samples.at(-1)?.t ?? 0, events.at(-1)?.t ?? 0));
  const { hiddenStarts, hiddenSpans } = visibilitySpansOf(events, endT);
  const taskUiClicks = events.filter(e => e.type === 'click' && TASK_UI_IDS.has(e.target_id)).map(e => e.t);
  const layouts = buildLayoutTimeline(samples, events);

  let lIdx = -1;
  let velWinStart = 0;
  let tuPtr = 0;
  let geoHoverId = '';
  let geoHoverStart = 0;
  let prevRoute = null;
  let prevT = null;

  const processed = samples.map((s, i) => {
    while (lIdx + 1 < layouts.length && layouts[lIdx + 1].t <= s.t) lIdx++;
    const activeLayout = lIdx >= 0 ? layouts[lIdx] : null;
    const taskbarTop = activeLayout ? activeLayout.taskbarTop : null;
    const taskbarRect = activeLayout ? activeLayout.taskbarRect : null;
    const overBannerRect = !!(taskbarRect && s.x >= taskbarRect.l && s.x <= taskbarRect.r && s.y >= taskbarRect.t && s.y <= taskbarRect.b);
    const overTaskbar = isV2
      ? (taskbarRect ? overBannerRect : (taskbarTop !== null && s.y >= taskbarTop))
      : (taskbarTop !== null && s.y >= taskbarTop);

    while (tuPtr < taskUiClicks.length && taskUiClicks[tuPtr] < s.t) tuPtr++;
    let nearTaskUiClick = false;
    for (let k = tuPtr; k < taskUiClicks.length && taskUiClicks[k] <= s.t + 2000; k++) {
      nearTaskUiClick = true; break;
    }
    const isTaskUi = (TASK_UI_IDS.has(s.h) || overTaskbar || nearTaskUiClick) ? 1 : 0;

    // 1. نافذة زمنية منزلقة (125ms) لتنعيم vx, vy, svy
    while (velWinStart < i && s.t - samples[velWinStart].t > VEL_WINDOW_MS) velWinStart++;
    let k = velWinStart;
    while (k < i && (s.t <= samples[k].t || spansOverlap(hiddenSpans, samples[k].t, s.t))) k++;
    let vx = 0, vy = 0, svy = 0;
    if (k < i) {
      const dtSec = (s.t - samples[k].t) / 1000;
      if (dtSec > 0) {
        vx = Math.round((s.x - samples[k].x) / dtSec);
        vy = Math.round((s.y - samples[k].y) / dtSec);
      }
      let ks = k;
      while (ks < i && samples[ks].r !== s.r) ks++;
      if (ks < i && s.t > samples[ks].t) {
        svy = Math.round(((s.sy ?? 0) - (samples[ks].sy ?? 0)) / ((s.t - samples[ks].t) / 1000));
      }
    }

    // 2. حجب شريط المهام السفلي في nn لمنع دلالات d=0 الوهمية تحت الشريط
    const dSy = activeLayout ? (s.sy ?? 0) - activeLayout.syAtLayout : 0;
    const maskTop = isV2 ? (taskbarRect ? taskbarRect.t : taskbarTop) : taskbarTop;
    let effNn = [];
    if (Array.isArray(s.nn)) {
      effNn = s.nn.filter(n => n && !TASK_UI_IDS.has(n[0]) && n[0] !== TASKBAR_BANNER_ID).map(n => {
        const [id, d, cos] = n;
        if (maskTop !== null && overTaskbar) {
          const info = activeLayout.byId.get(id);
          if (!info || !info.isFixed) {
            const clippedFloor = Math.max(1, r1(s.y - maskTop));
            return [id, Math.max(d, clippedFloor), cos];
          }
        } else if (!isV2 && taskbarTop !== null) {
          const info = activeLayout.byId.get(id);
          if (info && !info.isFixed && info.t - dSy >= taskbarTop) {
            const clippedFloor = Math.max(1, r1(taskbarTop - s.y));
            return [id, Math.max(d, clippedFloor), cos];
          }
        }
        return [id, d, cos];
      }).sort((a, b) => a[1] - b[1]);
    }

    // 3. حساب hover الهندسي (geo_h / geo_hd) من أقرب هدف بمسافة 0 خارج شريط المهام
    const hiddenSincePrev = prevT !== null && spansOverlap(hiddenSpans, prevT, s.t);
    const routeChanged = prevRoute !== null && s.r !== prevRoute;
    const cand = (!isTaskUi && effNn[0] && effNn[0][1] === 0) ? effNn[0][0] : '';
    let geoHd = 0;
    if (!cand) {
      geoHoverId = '';
      geoHoverStart = s.t;
    } else if (cand !== geoHoverId || routeChanged || hiddenSincePrev || prevT === null) {
      geoHoverId = cand;
      geoHoverStart = s.t;
    } else {
      geoHd = r1(s.t - geoHoverStart);
    }
    prevRoute = s.r;
    prevT = s.t;

    const visibleTargets = (!isTaskUi && !spansOverlap(hiddenSpans, s.t - 1, s.t)) ? visibleTargetsAt(activeLayout, s, protocolVersion) : [];

    return {
      raw: s, t: s.t, x: s.x, y: s.y, sy: s.sy ?? 0, r: s.r,
      vx, vy, svy,
      effNn,
      geo_h: geoHoverId, geo_hd: geoHd,
      dom_h: s.h || '', dom_hd: s.hd ?? 0,
      is_task_ui: isTaskUi,
      visibleTargets,
    };
  });

  return { processed, hiddenStarts, hiddenSpans, endT };
}

export function labelSamples(samples, events, horizonMs = 5000, opts = {}) {
  const sid = opts.sid || '';
  const prefix = String(sid || 'session').slice(0, 8);
  const reqs = opts.requests || annotateFnCalls(events, sid).requests;
  const pre = opts.preprocessed;
  const endEv = events.find(e => e.type === 'session_end');
  const endT = opts.endT ?? pre?.endT ?? (endEv ? endEv.t : Math.max(samples.at(-1)?.t ?? 0, events.at(-1)?.t ?? 0));
  const { hiddenStarts, hiddenSpans } = pre || visibilitySpansOf(events, endT);

  let j = 0, negIdx = 0, inNeg = false;
  return samples.map((s, i) => {
    const isTaskUi = pre ? pre.processed[i].is_task_ui : 0;
    while (j < reqs.length && reqs[j].t <= s.t) j++;
    const c = reqs[j];
    const diff = c ? r1(c.t - s.t) : '';
    if (c && c.t - s.t <= horizonMs) {
      inNeg = false;
      return { next_target_fn: c.fn, time_to_click_ms: diff, label_valid: isTaskUi ? 0 : 1, trial_id: c.trial_id || '' };
    }
    const rightCensored = (endT - s.t) < horizonMs;
    const gapCensored = hiddenStarts.some(ht => ht > s.t && ht <= s.t + horizonMs)
      || hiddenSpans.some(([a, b]) => s.t >= a && s.t <= b);
    if (!inNeg) { negIdx++; inNeg = true; }
    const trial_id = sid ? `${prefix}-N${String(negIdx).padStart(3, '0')}` : '';
    return {
      next_target_fn: 'none',
      time_to_click_ms: diff,
      label_valid: (isTaskUi || rightCensored || gapCensored) ? 0 : 1,
      trial_id,
    };
  });
}

function sampleRow(sid, participantCode, startEpoch, s, pre) {
  const epoch = startEpoch !== '' ? r1(startEpoch + s.t) : '';
  const vx = pre ? pre.vx : s.vx;
  const vy = pre ? pre.vy : s.vy;
  const svy = pre ? pre.svy : s.svy;
  const nn = pre ? pre.effNn : (s.nn || []);
  const r = {
    session_id: sid, participant_code: participantCode, t_ms: s.t, epoch_ms: epoch,
    dt_ms: s.dt ?? '', x: s.x, y: s.y, vx, vy,
    speed: Math.round(Math.hypot(vx, vy)),
    heading_deg: Math.round(Math.atan2(vy, vx) * 180 / Math.PI),
    scroll_x: s.sx ?? 0, scroll_y: s.sy, scroll_v: svy, scroll_depth: s.sd ?? '',
    pointer_type: s.pt ?? '',
    hover_id: pre ? pre.geo_h : (s.h || ''), hover_ms: pre ? pre.geo_hd : (s.hd ?? 0),
    dom_hover_id: pre ? pre.dom_h : (s.h || ''), dom_hover_ms: pre ? pre.dom_hd : (s.hd ?? 0),
    route: s.r,
    cart_count: s.cn ?? '', form_filled_ratio: s.fr ?? '', search_len: s.sl ?? '', search_focused: s.sf ?? '',
  };
  for (let i = 0; i < 5; i++) { const n = nn[i]; r['id' + (i + 1)] = n?.[0] ?? ''; r['d' + (i + 1)] = n?.[1] ?? ''; r['cos' + (i + 1)] = n?.[2] ?? ''; }
  return r;
}

// تقييم الوضع الظلي على طلبات الدوال الفعلية: يستخدم أقرب/أول prewarm يغطي الطلب (prior[0]) لحساب زمن السبق الفعلي.
export function shadowEval(sid, events, cfg, participantCode = '', reqsInput = null, samples = []) {
  const preds = events.filter(e => e.type === 'prediction');
  const issues = preds.filter(e => e.extra?.issue);
  const reqs = reqsInput || annotateFnCalls(events, sid).requests;
  const hits = reqs.map(c => {
    const prior = issues.filter(p => p.fn === c.fn && p.t < c.t && c.t - p.t <= cfg.keepAliveMs);
    const lead = prior.length ? r1(c.t - prior[0].t) : '';
    const last = [...preds].reverse().find(p => p.t < c.t && c.t - p.t <= cfg.horizonMs);
    const cold = cfg.coldStartMs?.[c.fn] ?? '';
    const warm = reqs.some(r => r.fn === c.fn && r.t < c.t && c.t - r.t <= cfg.keepAliveMs) ? 1 : 0;
    const pot = lead !== '' && cold !== '' && lead >= cold ? 1 : 0;
    return {
      session_id: sid, participant_code: participantCode, trial_id: c.trial_id || '',
      request_t_ms: c.t, fn: c.fn, predicted_top1: last ? (last.fn === c.fn ? 1 : 0) : 0,
      issued: prior.length ? 1 : 0, lead_ms: lead, cold_start_ms: cold,
      already_warm: warm, potentially_useful: pot, useful: pot && !warm ? 1 : 0,
      is_zero_motion_click: isZeroMotionAt(samples, c.t, c.x, c.y),
    };
  });
  const iss = issues.map(p => {
    const c = reqs.find(r => r.fn === p.fn && r.t > p.t && r.t - p.t <= cfg.keepAliveMs);
    return {
      session_id: sid, participant_code: participantCode, trial_id: c ? (c.trial_id || '') : '',
      t_ms: p.t, fn: p.fn, hit: c ? 1 : 0, lead_ms: c ? r1(c.t - p.t) : '', wasted: c ? 0 : 1,
    };
  });
  return { hits, iss };
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * q));
  return r1(sorted[idx]);
}

// خط أساس القواعد (بدون إنترنت) مع تفعيل التسخين المسبق الجزئي: تجاهل قيد too-late-deadline واحتساب الزمن الموفر فعلياً.
export function evaluateRuleBaseline(sessions, opts = {}) {
  const baseCfg = {
    horizonMs: CONFIG.horizonMs,
    keepAliveMs: CONFIG.keepAliveMs,
    coldStartMs: CONFIG.coldStartMs,
    ...opts,
  };
  const predParams = {
    ...CONFIG.predictor,
    ...(opts.predictor || {}),
    weights: { ...CONFIG.predictor.weights, ...(opts.weights || {}) },
    ...(opts.threshold !== undefined ? { threshold: opts.threshold } : {}),
    ...(opts.marginMs !== undefined ? { marginMs: opts.marginMs } : {}),
    ...(opts.maxWarm !== undefined ? { maxWarm: opts.maxWarm } : {}),
  };

  const ruleHits = [], ruleIssues = [];
  for (const s of sessions) {
    const parsed = opts.parsedById?.get(s.id) || parseSession(s);
    const cfg = cfgFor(parsed.events, baseCfg);
    const pre = opts.preById?.get(s.id) || preprocessSession(parsed.samples, parsed.events, { protocolVersion: protocolVersionOf(s, parsed.events) });
    const pCode = s.meta?.participant || '';
    const reqs = opts.reqsById?.get(s.id) || annotateFnCalls(parsed.events, s.id).requests;
    const prewarms = [];
    const prewarmSlots = new Map(); // fn -> expiresAt (غير مستهلكة بعد ضمن نافذة keepAlive)
    const realWarm = new Map();     // fn -> expiresAt من آخر استدعاء فعلي
    let reqIdx = 0;

    for (const pSmp of pre.processed) {
      while (reqIdx < reqs.length && reqs[reqIdx].t <= pSmp.t) {
        const rq = reqs[reqIdx];
        realWarm.set(rq.fn, rq.t + cfg.keepAliveMs);
        prewarmSlots.delete(rq.fn);
        reqIdx++;
      }
      for (const [fn, exp] of prewarmSlots) if (exp <= pSmp.t) prewarmSlots.delete(fn);
      for (const [fn, exp] of realWarm) if (exp <= pSmp.t) realWarm.delete(fn);

      if (pSmp.is_task_ui || !pSmp.visibleTargets.length) continue;
      const cand = predict({
        x: pSmp.x, y: pSmp.y, vx: pSmp.vx, vy: pSmp.vy, svy: pSmp.svy,
        hoverId: pSmp.geo_h, hoverMs: pSmp.geo_hd, targets: pSmp.visibleTargets,
      }, predParams);
      if (!cand || cand.s < predParams.threshold) continue;
      if (prewarmSlots.has(cand.fn) || realWarm.has(cand.fn)) continue;
      if (cand.tHat > cfg.keepAliveMs - predParams.marginMs) continue;
      if (prewarmSlots.size >= predParams.maxWarm) continue;

      prewarmSlots.set(cand.fn, pSmp.t + cfg.keepAliveMs);
      prewarms.push({
        t: pSmp.t, fn: cand.fn, target_id: cand.id,
        score: Math.round(cand.s * 1000) / 1000, tHat: Math.round(cand.tHat * 10) / 10,
      });
    }

    for (const c of reqs) {
      const cold = cfg.coldStartMs?.[c.fn] ?? 0;
      const alreadyWarm = reqs.some(r => r.fn === c.fn && r.t < c.t && c.t - r.t <= cfg.keepAliveMs) ? 1 : 0;
      const prior = prewarms.filter(p => p.fn === c.fn && p.t < c.t && c.t - p.t <= cfg.keepAliveMs);
      const zm = isZeroMotionAt(parsed.samples, c.t, c.x, c.y);
      let hitType = 'miss', lead = '', savedMs = 0, reactiveLat = cold, ruleLat = cold;
      if (alreadyWarm) {
        hitType = 'already_warm';
        reactiveLat = 0;
        ruleLat = 0;
      } else if (prior.length) {
        lead = r1(c.t - prior[0].t);
        savedMs = r1(Math.min(cold, lead));
        ruleLat = r1(Math.max(0, cold - lead));
        hitType = lead >= cold ? 'full' : 'partial';
      }
      ruleHits.push({
        session_id: s.id, participant_code: pCode, trial_id: c.trial_id || '',
        request_t_ms: c.t, fn: c.fn, issued: (!alreadyWarm && prior.length) ? 1 : 0,
        lead_ms: lead, cold_start_ms: cold, already_warm: alreadyWarm,
        hit_type: hitType, saved_ms: savedMs, reactive_latency_ms: reactiveLat, rule_latency_ms: ruleLat,
        is_zero_motion_click: zm,
      });
    }

    for (const p of prewarms) {
      const c = reqs.find(r => r.fn === p.fn && r.t > p.t && r.t - p.t <= cfg.keepAliveMs);
      const cold = cfg.coldStartMs?.[p.fn] ?? 0;
      const lead = c ? r1(c.t - p.t) : '';
      const saved = c ? r1(Math.min(cold, lead)) : 0;
      ruleIssues.push({
        session_id: s.id, participant_code: pCode, trial_id: c ? (c.trial_id || '') : '',
        t_ms: p.t, fn: p.fn, target_id: p.target_id, score: p.score, t_hat_ms: p.tHat,
        hit: c ? 1 : 0, lead_ms: lead, saved_ms: saved, wasted: c ? 0 : 1,
      });
    }
  }

  const coldHits = ruleHits.filter(h => !h.already_warm);
  const motionColdHits = coldHits.filter(h => !h.is_zero_motion_click);
  const fullHits = coldHits.filter(h => h.hit_type === 'full').length;
  const partialHits = coldHits.filter(h => h.hit_type === 'partial').length;
  const totalHitCold = fullHits + partialHits;
  const motionHitCold = motionColdHits.filter(h => h.hit_type === 'full' || h.hit_type === 'partial').length;
  const issuedTotal = ruleIssues.length;
  const issuedHit = ruleIssues.filter(i => i.hit === 1).length;
  const wastedTotal = ruleIssues.filter(i => i.wasted === 1).length;
  const totalSavedMs = r1(coldHits.reduce((a, h) => a + h.saved_ms, 0));
  const reactiveLats = coldHits.map(h => h.reactive_latency_ms).sort((a, b) => a - b);
  const ruleLats = coldHits.map(h => h.rule_latency_ms).sort((a, b) => a - b);
  const pct = (num, den) => (den ? Math.round((num / den) * 1000) / 10 : 0);

  return {
    hits: ruleHits,
    issues: ruleIssues,
    summary: {
      total_requests: ruleHits.length,
      already_warm_requests: ruleHits.filter(h => h.already_warm === 1).length,
      cold_requests: coldHits.length,
      zero_motion_cold_requests: coldHits.filter(h => h.is_zero_motion_click === 1).length,
      motion_cold_requests: motionColdHits.length,
      full_hits: fullHits,
      partial_hits: partialHits,
      misses: coldHits.length - totalHitCold,
      overall_recall_pct: pct(totalHitCold, coldHits.length),
      motion_recall_pct: pct(motionHitCold, motionColdHits.length),
      issues_total: issuedTotal,
      issues_hit: issuedHit,
      issues_wasted: wastedTotal,
      precision_pct: pct(issuedHit, issuedTotal),
      total_saved_ms: totalSavedMs,
      mean_saved_per_cold_ms: coldHits.length ? r1(totalSavedMs / coldHits.length) : 0,
      mean_saved_per_hit_ms: totalHitCold ? r1(totalSavedMs / totalHitCold) : 0,
      reactive_median_ms: quantile(reactiveLats, 0.5),
      reactive_p95_ms: quantile(reactiveLats, 0.95),
      rule_median_ms: quantile(ruleLats, 0.5),
      rule_p95_ms: quantile(ruleLats, 0.95),
    },
  };
}

// مقاطع المهام [{task, from, to}] من task_start وtask_end. ما خارجها (بين المهام أو التصفح الحر) بلا مهمة.
export function taskSpans(events) {
  const spans = []; let open = null;
  for (const e of events) {
    if (e.type === 'task_start') open = { task: e.extra?.task ?? '', from: e.t };
    else if (e.type === 'task_end' && open) { spans.push({ ...open, to: e.t }); open = null; }
  }
  if (open) spans.push({ ...open, to: Infinity });
  return spans;
}

// ثوابت الدراسة عن بُعد وحدّ التحذير من انخفاض معدل العينات.
export const STUDY_V3 = 'v3_remote_realistic';
export const LOW_HZ_THRESHOLD = 25;

// الجلسات القديمة (P01-P07) بلا study_version تُعدّ v1_local.
export function studyVersionOf(session, events = []) {
  return session?.meta?.study_version
    || events.find(e => e.type === 'session_start')?.extra?.cfg?.study_version
    || 'v1_local';
}
// الجهاز المُعلَن من المشارك (mouse | touchpad). القديم: يُشتق من device.input.
export function inputDeviceOf(session) {
  const m = session?.meta || {}, d = m.device || {};
  const declared = m.input_device || d.inputDevice;
  if (declared) return declared;
  if (d.input === 'mouse') return 'mouse';
  return d.input || '';
}
function pointerTypeOf(samples, d) {
  const counts = new Map();
  for (const s of samples) if (s.pt) counts.set(s.pt, (counts.get(s.pt) || 0) + 1);
  let best = '', n = 0;
  for (const [k, v] of counts) if (v > n) { best = k; n = v; }
  return best || d.pointerType || '';
}
// المعدل الفعلي للعينات أثناء الحركة: 1000 / وسيط dt للعينات ذات 0 < dt < 200ms (تُستبعد عينات السكون كل  500ms).
export function effectiveHz(samples) {
  const dts = [];
  for (const s of samples) if (typeof s.dt === 'number' && s.dt > 0 && s.dt < 200) dts.push(s.dt);
  if (dts.length < 20) return '';
  dts.sort((a, b) => a - b);
  const med = dts[Math.floor(dts.length / 2)];
  return med > 0 ? r1(1000 / med) : '';
}
// اكتمال الرفع: أرقام الدفعات يجب أن تكون متصلة 1..N ولا تكون دفعة تالفة.
function chunkStats(session, parsed) {
  const seqs = new Set((session.chunks || []).map(c => c.seq).filter(Number.isInteger));
  const max = seqs.size ? Math.max(...seqs) : 0;
  return { count: seqs.size, missing: Math.max(0, max - seqs.size), corrupt: parsed.bad || 0 };
}
// تحذيرات التدقيق لصف جلسة (sessionRow) — تحذيرات فقط، لا تغيّر valid.
export function auditWarnings(row, { minHz = LOW_HZ_THRESHOLD } = {}) {
  const w = [];
  if (typeof row.effective_hz === 'number' && row.effective_hz < minHz) w.push(`LOW_HZ(${row.effective_hz}<${minHz})`);
  const inc = [];
  if (/no_session_end/.test(row.exclude_reason || '')) inc.push('no_session_end');
  if (row.missing_chunks > 0) inc.push(`missing_chunks=${row.missing_chunks}`);
  if (row.corrupt_chunks > 0) inc.push(`corrupt_chunks=${row.corrupt_chunks}`);
  if (inc.length) w.push(`INCOMPLETE_UPLOAD(${inc.join(',')})`);
  return w;
}

// معايير الاستبعاد، تُحدَّد قبل رؤية النتائج.
export function sessionRow(session, parsed, opts = {}) {
  const { samples, events } = parsed, m = session.meta || {}, d = m.device || {};
  const startEpoch = startEpochOf(session, events);
  const end = events.find(e => e.type === 'session_end');
  const duration = end ? end.t : Math.max(samples.at(-1)?.t ?? 0, events.at(-1)?.t ?? 0);
  const tasks = events.filter(e => e.type === 'task_end').length;
  const taskTime = taskSpans(events).reduce((a, s) => a + Math.min(s.to, duration) - s.from, 0);
  const spm = duration ? Math.round(samples.length / (duration / 60000)) : 0;
  let hidden = 0, maxHidden = 0, since = null;
  for (const e of events.filter(e => e.type === 'visibility')) {
    if (e.extra?.v === 'hidden') since = e.t; else if (since !== null) { hidden = e.t - since; maxHidden = Math.max(maxHidden, hidden); since = null; }
  }
  if (since !== null) maxHidden = Math.max(maxHidden, duration - since);
  const touchN = events.filter(e => e.type === 'touch_detected').length;
  const wheelN = end?.extra?.wheel_n ?? 0, wheelNotch = end?.extra?.wheel_notch ?? 0;
  const studyVersion = studyVersionOf(session, events);
  const declaredDevice = inputDeviceOf(session);
  const cs = chunkStats(session, parsed);
  const reasons = [];
  if (!end) reasons.push('no_session_end');
  if (taskTime < 60000) reasons.push('task_time<1min');
  if (tasks < 3) reasons.push('tasks<3');
  if (spm < 20) reasons.push('samples_per_min<20');
  if (maxHidden > 60000) reasons.push('hidden>60s');
  if (touchN > 3) reasons.push('touch>3');
  if (d.input && d.input !== 'mouse' && d.input !== 'override') reasons.push('not_mouse');
  if (d.wheel === 'override') reasons.push('researcher_override');
  if (d.pilot) reasons.push('pilot');
  if ((opts.excludeCodes || []).includes(m.participant) || (opts.excludeCodes || []).includes(session.id)) reasons.push('excluded_code');
  // عند اكتشاف نمط عجلة تاتش باد في جلسة أعلنت ماوس: نُعيد التصنيف إلى touchpad بدل استبعاد جلسة سليمة.
  const touchpadSuspectedFlag = wheelN >= 15 && wheelNotch / wheelN < 0.5 && declaredDevice !== 'touchpad';
  const deviceReclassified = touchpadSuspectedFlag ? 1 : 0;
  const effectiveDevice = deviceReclassified ? 'touchpad' : declaredDevice;
  return {
    session_id: session.id, participant_code: m.participant || '', input_type: d.input || '',
    wheel_check: d.wheel || '', wheel_why: d.wheelWhy || '', platform: d.platform || '',
    viewport_w: d.vw, viewport_h: d.vh, dpr: d.dpr, browser_family: d.browser || '',
    consent_version: m.consent || '', consent_hash: d.consentHash || '', app_version: m.appVersion || '',
    protocol_version: protocolVersionOf(session, events),
    study_version: studyVersion, declared_device: declaredDevice, input_device: effectiveDevice,
    device_reclassified: deviceReclassified,
    pointer_type: pointerTypeOf(samples, d),
    user_agent_coarse: d.userAgentCoarse || (d.browser && d.platform ? `${d.browser}/${d.platform}` : (d.browser || '')),
    initial_credit: m.initial_credit ?? events.find(e => e.type === 'session_start')?.extra?.cfg?.initial_credit ?? '',
    task_order: (m.taskOrder || []).join('-'), created_at: m.createdAt || '', start_epoch_ms: startEpoch,
    duration_ms: duration, task_time_ms: r1(taskTime), tasks_completed: tasks, samples_per_min: spm,
    max_hidden_ms: r1(maxHidden), touch_events: touchN, wheel_n: wheelN, wheel_notch: wheelNotch,
    effective_hz: effectiveHz(samples), chunk_count: cs.count, missing_chunks: cs.missing, corrupt_chunks: cs.corrupt,
    upload_complete: end && !cs.missing && !cs.corrupt ? 1 : 0,
    pilot: d.pilot ? 1 : 0, valid: reasons.length ? 0 : 1, exclude_reason: reasons.join('|'),
  };
}

// إعدادات التقييم لكل جلسة: من اللقطة المسجلة وقت الجمع (session_start)، وإلا من الإعداد الحالي.
export function cfgFor(events, fallback) {
  const snap = events.find(e => e.type === 'session_start')?.extra?.cfg;
  return snap && !fallback.ignoreSnapshot ? { ...fallback, horizonMs: snap.horizonMs ?? fallback.horizonMs, keepAliveMs: snap.keepAliveMs ?? fallback.keepAliveMs, coldStartMs: snap.coldStartMs ?? fallback.coldStartMs, snapshot: true } : { ...fallback, snapshot: false };
}

export function buildAll(sessions, opts = {}) {
  const base = { horizonMs: 5000, keepAliveMs: 90000, coldStartMs: CONFIG.coldStartMs, ...opts };
  const out = { sessions: [], events: [], samples: [], labeled: [], hits: [], issues: [], fncalls: [], tmap: [] };
  const parsedById = new Map(), preById = new Map(), reqsById = new Map();
  let badLines = 0, noSnapshot = 0;
  for (const s of sessions) {
    const p = parseSession(s);
    badLines += p.bad + (s.badLines || 0);
    const cfg = cfgFor(p.events, base);
    if (!cfg.snapshot) noSnapshot++;
    const row = sessionRow(s, p, opts);
    out.sessions.push(row);
    const pCode = row.participant_code;
    const startEpoch = row.start_epoch_ms;
    const fs0 = p.events.find(e => e.type === 'phase_start' && e.extra?.phase === 'free');
    const taskEnds = p.events.filter(e => e.type === 'task_end');
    const expectedTasks = s.meta?.taskOrder?.length || 5;
    const lastTaskEnd = taskEnds.length >= expectedTasks
      ? taskEnds[taskEnds.length - 1]
      : (fs0 ? [...taskEnds].reverse().find(e => e.t < fs0.t) : null);
    const offerStart = lastTaskEnd ? lastTaskEnd.t : null;
    const phaseAt = tt => {
      if (row.protocol_version === 'v2_auto') {
        if (lastTaskEnd && tt > lastTaskEnd.t) return 'finish';
        return 'task';
      }
      if (fs0 && tt >= fs0.t) return 'free';
      if (offerStart !== null && tt > offerStart) return 'offer';
      return 'task';
    };
    const spans = taskSpans(p.events);
    const taskAt = tt => spans.find(x => tt >= x.from && tt <= x.to)?.task ?? '';
    const { callsByRef, requests } = annotateFnCalls(p.events, s.id);
    const pre = preprocessSession(p.samples, p.events, { endT: row.duration_ms, protocolVersion: row.protocol_version });
    parsedById.set(s.id, p);
    preById.set(s.id, pre);
    reqsById.set(s.id, requests);

    let reqPtr = 0;
    const trialForEvent = e => {
      if (e.type === 'fn_call') return callsByRef.get(e)?.trial_id || '';
      while (reqPtr < requests.length && requests[reqPtr].t < e.t) reqPtr++;
      const nextReq = requests[reqPtr];
      return nextReq && nextReq.t - e.t <= cfg.horizonMs ? nextReq.trial_id : '';
    };

    p.events.forEach((e, i) => {
      const epoch = startEpoch !== '' ? r1(startEpoch + e.t) : '';
      const tpl = routeTemplate(e.r);
      const tId = trialForEvent(e);
      const isClickLike = e.type === 'click' || e.type === 'fn_call';
      const zm = isClickLike ? isZeroMotionAt(p.samples, e.t, e.x, e.y) : '';
      out.events.push({
        session_id: s.id, participant_code: pCode, seq: i + 1, t_ms: e.t, epoch_ms: epoch,
        type: e.type, route: e.r, route_tpl: tpl, target_id: e.target_id || '', target_fn: e.fn || '',
        x: e.x ?? '', y: e.y ?? '', via: e.via || '', pointer_type: e.pt || '',
        is_zero_motion_click: zm,
        extra: e.type === 'layout' ? '' : (e.extra ?? ''), phase: phaseAt(e.t), task: taskAt(e.t), trial_id: tId,
      });
      if (e.type === 'fn_call') {
        const ann = callsByRef.get(e) || { trial_id: '', is_deduped: 1 };
        out.fncalls.push({
          session_id: s.id, participant_code: pCode, trial_id: ann.trial_id, t_ms: e.t, epoch_ms: epoch,
          fn: e.fn, mode: e.extra?.mode ?? '', ms: e.extra?.ms ?? '', act: e.extra?.act ?? '',
          route: e.r || '', route_tpl: tpl, is_deduped: ann.is_deduped, is_zero_motion_click: zm,
          task: taskAt(e.t), phase: phaseAt(e.t),
        });
      }
      if (e.type === 'layout') {
        for (const t of e.extra?.targets || []) {
          out.tmap.push({
            session_id: s.id, participant_code: pCode, t_ms: e.t, route: e.r,
            vw: e.extra.vw, vh: e.extra.vh, dpr: e.extra.dpr ?? '', scroll_h: e.extra.sh ?? '',
            reason: e.extra.reason ?? '', target_id: t[0], target_fn: t[1],
            left: t[2], top: t[3], right: t[4], bottom: t[5],
            is_fixed: t[6] ?? '', disabled: t[7] ?? '',
          });
        }
      }
    });

    const labels = labelSamples(p.samples, p.events, cfg.horizonMs, { sid: s.id, requests, endT: row.duration_ms, preprocessed: pre });
    p.samples.forEach((smp, i) => {
      const ps = pre.processed[i];
      const r = { ...sampleRow(s.id, pCode, startEpoch, smp, ps), phase: phaseAt(smp.t), task: taskAt(smp.t), trial_id: labels[i].trial_id, is_task_ui: ps.is_task_ui };
      out.samples.push(r);
      out.labeled.push({
        ...r,
        next_target_fn: labels[i].next_target_fn,
        time_to_click_ms: labels[i].time_to_click_ms,
        label_valid: labels[i].label_valid,
        session_valid: row.valid,
      });
    });

    const ev = shadowEval(s.id, p.events, cfg, pCode, requests, p.samples);
    out.hits.push(...ev.hits);
    out.issues.push(...ev.iss);
  }
  const rule = evaluateRuleBaseline(sessions, { ...base, parsedById, preById, reqsById });
  const activeDts = out.samples.map(r => r.dt_ms).filter(v => typeof v === 'number' && v > 0 && v < 200).sort((a, b) => a - b);
  const medianActiveDt = activeDts.length ? activeDts[Math.floor(activeDts.length / 2)] : null;
  const taskUiN = out.samples.filter(r => r.is_task_ui === 1).length;
  const validLabels = out.labeled.filter(r => r.label_valid === 1);
  const noneValidN = validLabels.filter(r => r.next_target_fn === 'none').length;
  const fnCounts = Object.fromEntries(FUNCTIONS.map(f => [f, 0]));
  for (const fc of out.fncalls) if (fc.is_deduped === 1) fnCounts[fc.fn] = (fnCounts[fc.fn] || 0) + 1;
  const excludeReasons = {};
  for (const r of out.sessions) {
    if (!r.exclude_reason) continue;
    for (const part of r.exclude_reason.split('|')) excludeReasons[part] = (excludeReasons[part] || 0) + 1;
  }
  const zeroCountFns = FUNCTIONS.filter(f => !fnCounts[f]);

  return {
    'sessions.csv': toCsv(SESSION_COLS, out.sessions), 'events.csv': toCsv(EVENT_COLS, out.events),
    'samples.csv': toCsv(SAMPLE_COLS, out.samples), 'labeled.csv': toCsv(LABELED_COLS, out.labeled),
    'fn_calls.csv': toCsv(FNCALL_COLS, out.fncalls), 'target_map.csv': toCsv(TARGETMAP_COLS, out.tmap),
    'shadow_hits.csv': toCsv(HIT_COLS, out.hits), 'shadow_issues.csv': toCsv(ISSUE_COLS, out.issues),
    'rule_baseline_hits.csv': toCsv(RULE_HIT_COLS, rule.hits), 'rule_baseline_issues.csv': toCsv(RULE_ISSUE_COLS, rule.issues),
    _ruleSummary: rule.summary,
    _summary: {
      sessions: out.sessions.length, valid: out.sessions.filter(r => r.valid).length,
      samples: out.samples.length, events: out.events.length, fn_calls: out.fncalls.length,
      labeled_valid: validLabels.length,
      corrupted_chunks_skipped: badLines, sessions_without_config_snapshot: noSnapshot,
    },
    _health: {
      sessions_total: out.sessions.length,
      sessions_valid: out.sessions.filter(r => r.valid).length,
      participants_unique: new Set(out.sessions.map(r => r.participant_code).filter(Boolean)).size,
      exclude_reasons: excludeReasons,
      corrupted_chunks_skipped: badLines,
      median_active_dt_ms: medianActiveDt,
      pct_is_task_ui: out.samples.length ? Math.round((taskUiN / out.samples.length) * 1000) / 10 : 0,
      pct_none_valid: validLabels.length ? Math.round((noneValidN / validLabels.length) * 1000) / 10 : 0,
      fn_calls_primary: fnCounts,
      zero_count_fns: zeroCountFns,
    },
  };
}

function readExcludeIdsFromFile(filePath) {
  if (!filePath) return [];
  try {
    if (!fs.existsSync(filePath)) return [];
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const list = Array.isArray(parsed) ? parsed : (Array.isArray(parsed?.exclude) ? parsed.exclude : []);
    return list.map(x => String(x || '').trim()).filter(Boolean);
  } catch {
    return [];
  }
}

export function loadExcludeList(dataDir = '', cliIds = [], opts = {}) {
  const out = new Set();
  const addAll = list => { for (const x of list || []) { const s = String(x || '').trim(); if (s) out.add(s); } };
  const fallbackFile = opts.noDefaultExcludeFile ? '' : (opts.fallbackFile ?? DEFAULT_EXCLUDE_FILE);
  if (fallbackFile) addAll(readExcludeIdsFromFile(fallbackFile));
  if (dataDir) {
    const localFile = path.resolve(dataDir, 'exclude_sessions.json');
    if (!fallbackFile || localFile !== path.resolve(fallbackFile)) addAll(readExcludeIdsFromFile(localFile));
  }
  if (opts.excludeFile) addAll(readExcludeIdsFromFile(opts.excludeFile));
  addAll(cliIds);
  return [...out];
}

export function classifySession(row, excludeCodes = []) {
  const set = excludeCodes instanceof Set ? excludeCodes : new Set(excludeCodes || []);
  if (set.has(row.participant_code) || set.has(row.session_id)) return 'EXCLUDED';
  return row.valid === 1 ? 'VALID' : 'INVALID';
}

export function filterSessions(sessions, {
  excludeCodes = [],
  includeInvalid = false,
  horizonMs = CONFIG.horizonMs,
  keepAliveMs = CONFIG.keepAliveMs,
  coldStartMs = CONFIG.coldStartMs,
} = {}) {
  const kept = [], excluded = [], invalid = [], classified = [];
  for (const s of sessions) {
    const row = sessionRow(s, parseSession(s), { horizonMs, keepAliveMs, coldStartMs, excludeCodes });
    const status = classifySession(row, excludeCodes);
    const meta = { id: row.session_id, code: row.participant_code || row.session_id.slice(0, 8), status, reason: row.exclude_reason || '' };
    classified.push({ session: s, row, status });
    if (status === 'EXCLUDED') {
      excluded.push(meta);
    } else if (status === 'INVALID') {
      invalid.push(meta);
      if (includeInvalid) kept.push(s);
    } else {
      kept.push(s);
    }
  }
  return { kept, excluded, invalid, classified };
}
