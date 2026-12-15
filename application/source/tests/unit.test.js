import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { decide, newPredictorState, rectDistance } from '../public/js/lib/predictor.js';
import { looksLikeMouseWheel, classifyWheel, isNotch, touchpadSuspected } from '../public/js/lib/wheel.js';
import { splitIntoChunks, createChunkQueue, utf8Bytes } from '../public/js/lib/queue.js';
import { labelSamples, buildAll, toCsv, requestsOf, taskSpans, preprocessSession, evaluateRuleBaseline, protocolVersionOf, loadExcludeList, filterSessions } from '../tools/lib.js';
import { createTaskController, isModeratorSkipKey, GRACE_DELAY_MS, taskSubSteps } from '../public/js/lib/tasks.js';
import { codeFromUuid } from '../public/js/lib/code.js';
import { CONFIG } from '../public/js/config.js';
import { start as startServer, zipFiles, crc32 } from '../tools/serve.js';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import * as sinkMod from '../public/js/sink.js';
import { sessionRow, parseSession, auditWarnings, effectiveHz, loadDiskSessions } from '../tools/lib.js';
import { BOOKS, CATEGORIES, byId, reviewsFor } from '../public/js/data.js';
import { evaluateDesktopGate, coarseUserAgent, generateRemoteParticipantId, generateInitialCredit, CREDIT_MIN, CREDIT_MAX, CREDIT_STEP } from '../public/js/lib/gate.js';
import { normalizeArabic, callFn, getInvoice, setOnCall, validateCheckout } from '../public/js/api.js';
import * as storeMod from '../public/js/store.js';
import { syncScrollHover } from '../public/js/lib/hover.js';

const P = CONFIG.predictor, CS = CONFIG.coldStartMs;
const box = (id, fn, l, t, r, b) => ({ id, fn, l, t, r, b });

test('rectDistance', () => {
  assert.equal(rectDistance({ l: 10, t: 10, r: 20, b: 20 }, 15, 15), 0);
  assert.equal(rectDistance({ l: 10, t: 10, r: 20, b: 20 }, 23, 24), 5);
});

test('predictor: deadline bounds reject too-late and too-early, issue inside valid window', () => {
  const targets = [box('book-01', 'fn-book', 600, 100, 700, 200), box('cart-icon', 'fn-cart', 950, 10, 990, 40)];
  // cold('fn-book') = 1900, deltaMs = 300 => valid window [2200, 85000]
  const validCtx = { x: 200, y: 150, vx: 150, vy: 0, svy: 0, hoverId: '', hoverMs: 0, targets };
  // d = 400, speedToward = 150 => tHat = 2666ms (inside [2200, 85000])
  const pLow = { ...P, threshold: 0.15 };
  const st = newPredictorState();
  const r = decide(validCtx, st, pLow, CS, CONFIG.keepAliveMs, 1000);
  assert.equal(r.cand.fn, 'fn-book');
  assert.equal(r.issue, true);
  assert.equal(r.reason, 'ok');

  // Same fn is already warm
  const r2 = decide(validCtx, st, pLow, CS, CONFIG.keepAliveMs, 2000);
  assert.equal(r2.issue, false);
  assert.equal(r2.reason, 'already-warm');

  // Too close / fast -> tHat < cold + deltaMs => too-late-deadline
  const lateCtx = { x: 550, y: 150, vx: 700, vy: 0, svy: 0, hoverId: '', hoverMs: 0, targets };
  const rLate = decide(lateCtx, newPredictorState(), pLow, CS, CONFIG.keepAliveMs, 1000);
  assert.equal(rLate.issue, false);
  assert.equal(rLate.reason, 'too-late-deadline');

  // Very far / slow -> tHat > keepAliveMs - marginMs => too-early-keepalive
  const farTarget = [box('book-02', 'fn-book', 15000, 100, 15100, 200)];
  const earlyCtx = { x: 0, y: 150, vx: 0, vy: 0, svy: 0, hoverId: '', hoverMs: 0, targets: farTarget };
  const rEarly = decide(earlyCtx, newPredictorState(), { ...P, threshold: 0 }, CS, 90000, 1000);
  assert.equal(rEarly.issue, false);
  assert.equal(rEarly.reason, 'too-early-keepalive');
});

test('predictor: still pointer far from targets does not issue', () => {
  const ctx = { x: 10, y: 10, vx: 0, vy: 0, svy: 0, hoverId: '', hoverMs: 0, targets: [box('a', 'fn-cart', 800, 600, 900, 650)] };
  const r = decide(ctx, newPredictorState(), P, CS, CONFIG.keepAliveMs, 0);
  assert.equal(r.issue, false);
});

test('predictor: budget caps concurrent warm functions', () => {
  const st = newPredictorState();
  // Use d=360, speed=150 => tHat = 2400ms (> cold+300 for default 2000? use coldStartMs={fn-a:1800, fn-b:1800, fn-c:1800})
  const cs = { 'fn-a': 1800, 'fn-b': 1800, 'fn-c': 1800 };
  const mk = (fn, x) => ({ x: 0, y: 50, vx: 150, vy: 0, svy: 0, hoverId: '', hoverMs: 0, targets: [box('t' + fn, fn, x, 40, x + 50, 60)] });
  assert.equal(decide(mk('fn-a', 360), st, { ...P, threshold: 0.15 }, cs, 90000, 0).issue, true);
  assert.equal(decide(mk('fn-b', 360), st, { ...P, threshold: 0.15 }, cs, 90000, 10).issue, true);
  const r = decide(mk('fn-c', 360), st, { ...P, threshold: 0.15 }, cs, 90000, 20);
  assert.equal(r.issue, false); assert.equal(r.reason, 'budget');
});

test('queue: splitIntoChunks enforces <= 45000 bytes per chunk with monotonic non-overlapping tStart', () => {
  const samples = Array.from({ length: 400 }, (_, i) => ({
    t: i * 25, dt: 25, x: 500 + i, y: 300, vx: 120, vy: -40, sx: 0, sy: i, svy: 10, sd: 0.2,
    pt: 'mouse', h: 'best-book-01', hd: 100, nn: [['best-book-01', 0, 1], ['cat-1', 120, 0.5], ['logo', 300, 0.1], ['nav-books', 310, 0], ['cart-icon', 400, -0.2]],
    r: '/books?cat=test&page=1', cn: 1, sl: 0, sf: 0,
  }));
  const events = Array.from({ length: 40 }, (_, i) => ({ t: i * 240, type: 'hover_enter', r: '/books', target_id: 'book-01', fn: 'fn-book' }));
  let seq = 0;
  const chunks = splitIntoChunks(samples, events, 45000, () => ++seq);
  assert.ok(chunks.length >= 2);
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const payload = JSON.stringify({ sid: '00000000-0000-0000-0000-000000000000', ...c });
    assert.ok(utf8Bytes(payload) <= 45000, `chunk exceeded maxBytes: ${utf8Bytes(payload)}`);
    if (i > 0) assert.ok(c.tStart >= chunks[i - 1].tStart, `non-monotonic tStart: ${chunks[i - 1].tStart} -> ${c.tStart}`);
  }
  const decodedS = chunks.flatMap(c => JSON.parse(c.data).s);
  const decodedE = chunks.flatMap(c => JSON.parse(c.data).e);
  assert.equal(decodedS.length, samples.length);
  assert.equal(decodedE.length, events.length);
});

test('queue: endSession flush drains chunks queued during an in-flight flush and preserves on error', async () => {
  const uploaded = [];
  let saved = [];
  let seq = 0;
  let releaseFirst;
  let callN = 0;
  const q = createChunkQueue({
    maxBytes: 45000,
    writeChunk: chunk => new Promise((resolve, reject) => {
      callN++;
      if (callN === 1) {
        releaseFirst = () => { uploaded.push(chunk); resolve(); };
      } else {
        uploaded.push(chunk);
        resolve();
      }
    }),
    loadPending: () => saved,
    savePending: items => { saved = [...items]; },
    nextSeq: () => ++seq,
  });

  q.buf.e.push({ t: 10, type: 'pageview', r: '/' });
  const p1 = q.flush();
  // While first chunk upload is in flight, push session_end and await flush()
  q.buf.e.push({ t: 5000, type: 'session_end', r: '/' });
  const p2 = q.flush();
  releaseFirst();
  const [ok1, ok2] = await Promise.all([p1, p2]);
  assert.equal(ok1, true);
  assert.equal(ok2, true);
  assert.equal(q.pendingCount(), 0);
  assert.equal(saved.length, 0);
  const allEvents = uploaded.flatMap(c => JSON.parse(c.data).e);
  assert.ok(allEvents.some(e => e.type === 'session_end'));

  // Error case: pending is NOT wiped
  let errStatus = true;
  const qFail = createChunkQueue({
    maxBytes: 45000,
    writeChunk: async () => { throw new Error('network down'); },
    loadPending: () => [],
    savePending: items => { saved = [...items]; },
    nextSeq: () => ++seq,
    onStatus: ok => { errStatus = ok; },
  });
  qFail.buf.e.push({ t: 6000, type: 'session_end', r: '/' });
  const okFail = await qFail.flush();
  assert.equal(okFail, false);
  assert.equal(errStatus, false);
  assert.equal(qFail.pendingCount(), 1);
  assert.equal(saved.length, 1);
});

test('queue: identity shift protects against concurrent flushOnUnload during in-flight writeChunk', async () => {
  let release;
  let seq = 0;
  const beaconSent = [];
  const q = createChunkQueue({
    maxBytes: 45000,
    writeChunk: () => new Promise(res => { release = res; }),
    sendBeacon: c => { beaconSent.push(c.seq); return true; },
    nextSeq: () => ++seq,
  });
  q.buf.e.push({ t: 10, type: 'pageview', r: '/' });
  const p = q.flush(); // chunk 1 in-flight
  q.buf.e.push({ t: 20, type: 'pagehide', r: '/' });
  q.flushOnUnload(); // drains chunk 1 & chunk 2 synchronously via sendBeacon
  assert.deepEqual(beaconSent, [1, 2]);
  release();
  await p;
  assert.equal(q.pendingCount(), 0);
});

test('serve.js: local ingestion handles manual participant code and rapid concurrent chunks', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-serve-test-'));
  const srv = await startServer(0, tmpDir);
  const port = srv.address().port;
  const base = `http://127.0.0.1:${port}`;
  const sid = '11111111-2222-4333-8444-555555555555';
  try {
    const rSess = await fetch(`${base}/api/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: sid, participant: 'P01', device: { input: 'mouse', startEpoch: 1700000000000 }, consent: 'v2', appVersion: '6.0.0', taskOrder: [1, 2, 3, 4, 5] }),
    });
    assert.equal(rSess.status, 200);

    // Rapid parallel chunk writes including sendBeacon-style text/plain JSON
    const reqs = Array.from({ length: 20 }, (_, i) => fetch(`${base}/api/chunk`, {
      method: 'POST',
      headers: { 'Content-Type': i % 2 === 0 ? 'application/json' : 'text/plain;charset=UTF-8' },
      body: JSON.stringify({ sid, seq: i + 1, tStart: i * 100, data: JSON.stringify({ s: [{ t: i * 100, dt: 25, x: 100 + i, y: 200, vx: 0, vy: 0, sy: 0, svy: 0, pt: 'mouse', h: '', hd: 0, nn: [], r: '/' }], e: [] }) }),
    }));
    const resList = await Promise.all(reqs);
    assert.ok(resList.every(r => r.status === 200));

    const files = fs.readdirSync(tmpDir);
    assert.deepEqual(files, [`P01_${sid}.jsonl`]);
    const lines = fs.readFileSync(path.join(tmpDir, files[0]), 'utf8').trim().split('\n');
    assert.equal(lines.length, 21);
    const meta = JSON.parse(lines[0]);
    const chunks = lines.slice(1).map(l => JSON.parse(l));
    const exportRes = buildAll([{ id: sid, meta, chunks }], {});
    assert.equal(exportRes._summary.samples, 20);
    assert.equal(exportRes._summary.corrupted_chunks_skipped, 0);
  } finally {
    srv.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('wheel: mouse notches vs touchpad', () => {
  const mk = (d, w, m = 0, ts) => ({ deltaY: d, deltaMode: m, wheelDeltaY: w, ts });
  const notch = mk(100, -120);
  assert.ok(isNotch(notch));
  assert.ok(looksLikeMouseWheel([notch, notch, notch]));
  assert.ok(looksLikeMouseWheel([mk(53, -64, 0, 0), mk(71, -85, 0, 120), mk(112, -134, 0, 260), mk(60, -72, 0, 400)]));
  const pad = [3, 5, 9, 14, 20, 11].map((d, i) => mk(d, -d * 3, 0, i * 8));
  assert.ok(!looksLikeMouseWheel(pad));
  assert.ok(!looksLikeMouseWheel([120, 90, 70, 50, 35, 22].map((d, i) => mk(d, -d, 0, i * 12))));
  assert.equal(classifyWheel([mk(1, -1, 0, 0), mk(2, -2, 0, 90), mk(7, -7, 0, 180), mk(3, -3, 0, 270)]).mouse, false);
});

test('wheel audit: touchpad suspected only with enough events and low notch ratio', () => {
  assert.equal(touchpadSuspected(10, 0), false);
  assert.equal(touchpadSuspected(40, 5), true);
  assert.equal(touchpadSuspected(40, 30), false);
});

test('labels: positive, true-negative (label_valid=1), right-censored (0), and gap-censored (0)', () => {
  const samples = [{ t: 0 }, { t: 1000 }, { t: 5200 }, { t: 9000 }, { t: 14000 }, { t: 22000 }];
  const events = [
    { t: 3900, type: 'click', fn: 'fn-search' },
    { t: 4000, type: 'fn_call', fn: 'fn-search' },
    { t: 5100, type: 'fn_call', fn: 'fn-cart' },
    { t: 5200, type: 'fn_call', fn: 'fn-cart' },
    { t: 12000, type: 'fn_call', fn: 'fn-book' },
    { t: 15500, type: 'visibility', extra: { v: 'hidden' } },
    { t: 16500, type: 'visibility', extra: { v: 'visible' } },
    { t: 25000, type: 'session_end' },
  ];
  assert.equal(requestsOf(events).length, 3);
  const l = labelSamples(samples, events, 5000, { sid: '12345678-aaaa' });
  assert.deepEqual(l.map(x => x.next_target_fn), ['fn-search', 'fn-search', 'none', 'fn-book', 'none', 'none']);
  assert.deepEqual(l.map(x => x.time_to_click_ms), [4000, 3000, 6800, 3000, '', '']);
  // 5200 is a confirmed true negative (6800ms before fn-book, no hidden gap) => 1
  // 14000 spans visibility hidden @ 15500 => 0
  // 22000 is within 5000ms of session_end @ 25000 (right-censored) => 0
  assert.deepEqual(l.map(x => x.label_valid), [1, 1, 1, 1, 0, 0]);
  assert.equal(l[0].trial_id, '12345678-T001');
  assert.equal(l[2].trial_id, '12345678-N001');
});

test('csv escaping', () => {
  assert.equal(toCsv(['a', 'b'], [{ a: 'x,y', b: { k: 1 } }]), 'a,b\n"x,y","{""k"":1}"\n');
});

const mkSamples = to => {
  const s = [];
  for (let t = 0; t <= to; t += 100) {
    s.push({ t, dt: 100, x: 1, y: 1, vx: 0, vy: 0, sx: 0, sy: 0, svy: 0, sd: 0, pt: 'mouse', h: '', hd: 0, nn: [['book-01', 50, 0.5]], r: '/', cn: 1, fr: 0.5, sl: 0, sf: 0 });
  }
  return s;
};
const mkSession = (e, over = {}) => ({
  id: '12345678-aaaa-bbbb-cccc-000000000001',
  meta: { participant: 'P01', device: { input: 'mouse', wheel: 'notch', startEpoch: 1700000000000, ...(over.device || {}) }, taskOrder: [1, 2, 3, 4, 5] },
  chunks: [{ seq: 1, data: JSON.stringify({ s: mkSamples(over.dur || 200000), e }) }],
});
const goodEvents = () => {
  const e = [{ t: 0, type: 'session_start', r: '/', extra: { startEpoch: 1700000000000, cfg: { keepAliveMs: 90000, horizonMs: 5000, coldStartMs: { 'fn-book': 1900 } } } }];
  // Two prewarms covering fn-book @ 3500: earliest at 1000 (lead 2500) and later at 2000 (lead 1500)
  e.push({ t: 1000, type: 'prediction', fn: 'fn-book', target_id: 'book-01', r: '/', extra: { issue: true } });
  e.push({ t: 2000, type: 'prediction', fn: 'fn-book', target_id: 'book-01', r: '/', extra: { issue: true } });
  e.push({ t: 3500, type: 'fn_call', fn: 'fn-book', r: '/book/book-01', extra: { mode: 'shadow' } });
  e.push({ t: 3600, type: 'fn_call', fn: 'fn-book', r: '/book/book-01', extra: { mode: 'shadow' } }); // duplicate within 300ms
  e.push({ t: 4000, type: 'prediction', fn: 'fn-cart', target_id: 'cart-icon', r: '/', extra: { issue: true } });
  for (let i = 0; i < 4; i++) {
    e.push({ t: 5000 + i * 50000, type: 'task_start', r: '/', extra: { task: i + 1 } });
    e.push({ t: 5000 + i * 50000 + 49000, type: 'task_end', r: '/', extra: { task: i + 1 } });
  }
  e.push({ t: 200000, type: 'session_end', r: '/', extra: { wheel_n: 40, wheel_notch: 38 } });
  return e;
};

test('buildAll: shadow evaluation uses earliest covering prewarm, trial_id, epoch_ms, and is_deduped', () => {
  const res = buildAll([mkSession(goodEvents())], { coldStartMs: { 'fn-book': 99999 } });
  assert.equal(res._summary.valid, 1);
  assert.equal(res._summary.sessions_without_config_snapshot, 0);
  const hits = res['shadow_hits.csv'].trim().split('\n');
  assert.equal(hits.length, 2);
  // Earliest prewarm at t=1000 => lead_ms = 2500 (>= 1900), useful = 1, zero-motion = 1
  assert.match(hits[1], /^12345678-aaaa-bbbb-cccc-000000000001,P01,12345678-T001,3500,fn-book,1,1,2500,1900,0,1,1,1$/);
  assert.match(res['shadow_issues.csv'], /fn-cart,0,,1/);
  const fnRows = res['fn_calls.csv'].trim().split('\n');
  assert.equal(fnRows.length, 3);
  assert.ok(fnRows[1].includes(',12345678-T001,3500,1700000003500,fn-book,shadow,,,/book/book-01,/book/:id,1,'));
  assert.ok(fnRows[2].includes(',12345678-T001,3600,1700000003600,fn-book,shadow,,,/book/book-01,/book/:id,0,'));
  assert.ok(res['samples.csv'].split('\n')[0].includes('participant_code'));
  assert.ok(res['samples.csv'].split('\n')[0].includes('form_filled_ratio'));
});

test('buildAll: --current-config ignores the snapshot', () => {
  const res = buildAll([mkSession(goodEvents())], { coldStartMs: { 'fn-book': 99999 }, ignoreSnapshot: true });
  assert.match(res['shadow_hits.csv'].trim().split('\n')[1], /,99999,0,0,0,1$/);
});

test('exclusions: abandoned, override, pilot, touchpad, touch count, listed codes, task time', () => {
  const ex = (e, over, opts) => buildAll([mkSession(e, over)], opts)['sessions.csv'].trim().split('\n')[1].split(',').slice(-2).join('|');
  assert.equal(ex(goodEvents()), '1|');
  assert.match(ex(goodEvents().filter(x => x.type !== 'session_end')), /no_session_end/);
  assert.match(ex(goodEvents(), { device: { wheel: 'override' } }), /researcher_override/);
  assert.match(ex(goodEvents(), { device: { pilot: 1 } }), /pilot/);
  assert.match(ex(goodEvents(), {}, { excludeCodes: ['P01'] }), /excluded_code/);
  const tp = goodEvents().map(x => x.type === 'session_end' ? { ...x, extra: { wheel_n: 60, wheel_notch: 5 } } : x);
  assert.equal(ex(tp), '1|', 'complete mouse session with smooth touchpad wheel deltas stays valid via reclassification');
  const tpRow = sessionRow(mkSession(tp), parseSession(mkSession(tp)), {});
  assert.equal(tpRow.declared_device, 'mouse');
  assert.equal(tpRow.input_device, 'touchpad');
  assert.equal(tpRow.device_reclassified, 1);
  const t4 = [...goodEvents(), ...[1, 2, 3, 4].map(i => ({ t: 100 * i, type: 'touch_detected', r: '/', extra: {} }))];
  assert.match(ex(t4), /touch>3/);
  const t1 = [...goodEvents(), { t: 100, type: 'touch_detected', r: '/', extra: {} }];
  assert.equal(ex(t1), '1|');
  const short = goodEvents().filter(x => x.type !== 'task_start' && x.type !== 'task_end').concat([1, 2, 3].flatMap(i => [{ t: i * 1000, type: 'task_start', r: '/', extra: { task: i } }, { t: i * 1000 + 500, type: 'task_end', r: '/', extra: { task: i } }]));
  assert.match(ex(short), /task_time<1min/);
});

test('taskSpans, task column, is_task_ui, and health summary', () => {
  const spans = taskSpans(goodEvents());
  assert.equal(spans.length, 4);
  const evs = [...goodEvents(), { t: 54000, type: 'click', r: '/', target_id: 'task-done', fn: '' }];
  const res = buildAll([mkSession(evs)], {});
  const lab = res['samples.csv'].trim().split('\n');
  assert.ok(lab[0].endsWith(',phase,task,trial_id,is_task_ui'));
  assert.ok(lab.some(r => r.startsWith('12345678-aaaa-bbbb-cccc-000000000001,P01,5000,') && r.includes(',task,1,')));
  assert.ok(lab.some(r => r.startsWith('12345678-aaaa-bbbb-cccc-000000000001,P01,53000,') && r.endsWith(',1')));
  assert.ok(lab.some(r => r.startsWith('12345678-aaaa-bbbb-cccc-000000000001,P01,10000,') && r.endsWith(',0')));
  assert.equal(res._health.fn_calls_primary['fn-book'], 1);
  assert.ok(res._health.zero_count_fns.includes('fn-invoice'));
});

test('target_map from layout events includes is_fixed and disabled', () => {
  const e = [...goodEvents(), { t: 10, type: 'layout', r: '/', extra: { vw: 1280, vh: 800, dpr: 1, sh: 1600, reason: 'pageview', targets: [['logo', 'fn-home', 10, 20, 110, 60, 1, 0], ['confirm-order', 'fn-invoice', 10, 900, 110, 940, 0, 1]] } }];
  const res = buildAll([mkSession(e)], {});
  assert.match(res['target_map.csv'], /12345678-aaaa-bbbb-cccc-000000000001,P01,10,\/,1280,800,1,1600,pageview,logo,fn-home,10,20,110,60,1,0/);
  assert.match(res['target_map.csv'], /confirm-order,fn-invoice,10,900,110,940,0,1/);
});

test('participant code: stable, 6 chars, differs per uuid', () => {
  const a = codeFromUuid('3f1c2a9e-1111-4222-8333-444455556666');
  assert.match(a, /^[A-Z2-9]{6}$/);
  assert.equal(a, codeFromUuid('3f1c2a9e-1111-4222-8333-444455556666'));
  const set = new Set(Array.from({ length: 500 }, (_, i) => codeFromUuid('uuid-' + i)));
  assert.ok(set.size > 495);
});

test('export marks offer and free phases cleanly', () => {
  const s = [
    { t: 100, x: 1, y: 1, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 3000, x: 1, y: 1, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 5000, x: 1, y: 1, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
  ];
  const e = [
    { t: 2000, type: 'task_end', r: '/', extra: { task: 1 } },
    { t: 4000, type: 'phase_start', r: '/', extra: { phase: 'free' } },
  ];
  const res = buildAll([{ id: 's1', meta: { participant: 'AB', device: { input: 'mouse' }, taskOrder: [1] }, chunks: [{ seq: 1, data: JSON.stringify({ s, e }) }] }], { coldStartMs: {} });
  const rows = res['samples.csv'].trim().split('\n');
  assert.ok(rows[0].endsWith(',phase,task,trial_id,is_task_ui'));
  assert.ok(rows[1].includes(',task,,') && rows[2].includes(',offer,,') && rows[3].includes(',free,,'));
});

test('preprocessSession: 125ms rolling window smooths dt jitter spikes', () => {
  const s = [
    { t: 760.1, dt: 25, x: 1553, y: 930, vx: -100, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 785.2, dt: 25.1, x: 1550, y: 930, vx: -120, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 855.3, dt: 70.1, x: 1541, y: 922, vx: -128, vy: -114, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 858.9, dt: 3.6, x: 1537, y: 918, vx: -1029, vy: -1371, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
  ];
  const pre = preprocessSession(s, []);
  const last = pre.processed[3];
  assert.ok(Math.abs(last.vx) < 300 && Math.abs(last.vy) < 300, `Expected smoothed velocity, got ${last.vx},${last.vy}`);
  assert.equal(last.vx, -162);
  assert.equal(last.vy, -121);
});

test('preprocessSession: geometric scroll hover tracks nn0===0 while dom hover stays stale', () => {
  const s = [
    { t: 100, dt: 25, x: 500, y: 500, vx: 0, vy: 0, sy: 200, svy: 400, h: 'best-book-54', hd: 300, nn: [['fresh-book-60', 0, 0]], r: '/' },
    { t: 150, dt: 25, x: 500, y: 500, vx: 0, vy: 0, sy: 300, svy: 400, h: 'best-book-54', hd: 350, nn: [['fresh-book-60', 0, 0]], r: '/' },
    { t: 200, dt: 25, x: 500, y: 500, vx: 0, vy: 0, sy: 450, svy: 400, h: 'best-book-54', hd: 400, nn: [['best-book-20', 0, 0]], r: '/' },
  ];
  const pre = preprocessSession(s, []);
  assert.equal(pre.processed[0].geo_h, 'fresh-book-60');
  assert.equal(pre.processed[0].geo_hd, 0);
  assert.equal(pre.processed[1].geo_h, 'fresh-book-60');
  assert.equal(pre.processed[1].geo_hd, 50);
  assert.equal(pre.processed[1].dom_h, 'best-book-54');
  assert.equal(pre.processed[2].geo_h, 'best-book-20');
  assert.equal(pre.processed[2].geo_hd, 0);
});

test('preprocessSession + labelSamples: masks taskbar occlusion and marks label_valid=0', () => {
  const events = [
    { t: 0, type: 'layout', r: '/', extra: { vw: 1920, vh: 1054, dpr: 1, sh: 2000, reason: 'pageview', targets: [['task-done', '', 20, 1002, 138, 1045, 1, 0], ['best-book-54', 'fn-book', 1400, 900, 1700, 1054, 0, 0]] } },
    { t: 5000, type: 'fn_call', fn: 'fn-book', r: '/book/54', extra: {} },
  ];
  const samples = [
    { t: 100, dt: 25, x: 1550, y: 950, vx: 0, vy: 0, sy: 0, svy: 0, h: 'best-book-54', hd: 100, nn: [['best-book-54', 0, 0]], r: '/' },
    { t: 200, dt: 25, x: 1550, y: 1024, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [['best-book-54', 0, 0]], r: '/' },
  ];
  const pre = preprocessSession(samples, events);
  assert.equal(pre.processed[0].is_task_ui, 0);
  assert.equal(pre.processed[0].effNn[0][1], 0);
  assert.equal(pre.processed[1].is_task_ui, 1);
  assert.ok(pre.processed[1].effNn[0][1] > 0);
  assert.equal(pre.processed[1].geo_h, '');
  const labs = labelSamples(samples, events, 5000, { preprocessed: pre });
  assert.equal(labs[0].label_valid, 1);
  assert.equal(labs[1].label_valid, 0);
});

test('buildAll: is_zero_motion_click distinguishes stationary repeat clicks from motion clicks', () => {
  const s = [
    { t: 1000, dt: 25, x: 100, y: 100, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' },
    { t: 1400, dt: 25, x: 200, y: 100, vx: 250, vy: 0, sy: 0, svy: 0, h: 'b1', hd: 0, nn: [['b1', 0, 1]], r: '/' },
    { t: 2200, dt: 25, x: 200, y: 100, vx: 0, vy: 0, sy: 0, svy: 0, h: 'b1', hd: 800, nn: [['b1', 0, 1]], r: '/' },
    { t: 2700, dt: 25, x: 201, y: 101, vx: 0, vy: 0, sy: 0, svy: 0, h: 'b1', hd: 1300, nn: [['b1', 0, 1]], r: '/' },
  ];
  const e = [
    { t: 1400, type: 'fn_call', fn: 'fn-book', r: '/book/1', x: 200, y: 100, extra: {} },
    { t: 2700, type: 'fn_call', fn: 'fn-book', r: '/book/2', x: 201, y: 101, extra: {} },
  ];
  const res = buildAll([{ id: 's-zm', meta: { participant: 'P1', device: { input: 'mouse' }, taskOrder: [1] }, chunks: [{ seq: 1, data: JSON.stringify({ s, e }) }] }]);
  const rows = res['fn_calls.csv'].trim().split('\n');
  const zmIdx = rows[0].split(',').indexOf('is_zero_motion_click');
  assert.equal(rows[1].split(',')[zmIdx], '0');
  assert.equal(rows[2].split(',')[zmIdx], '1');
});

test('evaluateRuleBaseline: partial prewarming ignores too-late-deadline and saves cold-start ms', () => {
  const s = [];
  for (let t = 0; t <= 1200; t += 25) {
    const hover = t >= 600;
    s.push({
      t, dt: 25, x: hover ? 250 : 100 + t * 0.25, y: 250, vx: 0, vy: 0, sy: 0, svy: 0,
      h: hover ? 'b1' : '', hd: hover ? t - 600 : 0,
      nn: [['b1', hover ? 0 : Math.max(0, 200 - t * 0.25), 1]], r: '/',
    });
  }
  const e = [
    { t: 0, type: 'session_start', r: '/', extra: { cfg: { keepAliveMs: 90000, horizonMs: 5000, coldStartMs: { 'fn-book': 1900 } } } },
    { t: 0, type: 'layout', r: '/', extra: { vw: 1280, vh: 800, dpr: 1, sh: 1000, reason: 'pageview', targets: [['b1', 'fn-book', 200, 200, 350, 350, 0, 0]] } },
    { t: 1200, type: 'fn_call', fn: 'fn-book', r: '/book/1', x: 250, y: 250, extra: {} },
  ];
  const res = evaluateRuleBaseline([{ id: 's-rb', meta: { participant: 'P1', device: { input: 'mouse' }, taskOrder: [1] }, chunks: [{ seq: 1, data: JSON.stringify({ s, e }) }] }]);
  assert.equal(res.hits.length, 1);
  assert.equal(res.hits[0].issued, 1);
  assert.equal(res.hits[0].hit_type, 'partial');
  assert.ok(res.hits[0].lead_ms > 0 && res.hits[0].lead_ms < 1900);
  assert.equal(res.hits[0].saved_ms, res.hits[0].lead_ms);
  assert.ok(res.summary.total_saved_ms > 0);
});

test('v2_auto tasks: auto-advances across all 5 tasks on deterministic triggers and finishes cleanly', () => {
  const ended = [], started = [];
  let finished = 0;
  const timers = [];
  const ctrl = createTaskController({
    order: [1, 2, 3, 4, 5],
    graceMs: GRACE_DELAY_MS,
    schedule: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    onTaskEnd: e => ended.push(e),
    onTaskStart: e => started.push(e),
    onFinish: () => { finished++; },
  });
  const flushTimer = () => {
    assert.equal(timers.length, 1);
    assert.equal(timers[0].ms, 1500);
    const t = timers.shift();
    t.fn();
  };

  // Task 1: fn-catalog + fn-cart(add)
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-catalog' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b1' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-cart', act: 'add' }), true);
  assert.deepEqual(ended.at(-1), { task: 1, task_index: 0, task_id: 'T1_catalog_add', reason: 'auto' });
  flushTimer();
  assert.deepEqual(started.at(-1), { task: 2, task_index: 1, task_id: 'T2_search_reviews_add' });

  // Task 2: fn-search + fn-reviews + fn-cart(add)
  assert.equal(ctrl.onFnCall({ fn: 'fn-search' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b2' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-reviews', params: { id: 'b2' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-cart', act: 'add' }), true);
  assert.equal(ended.at(-1).task_id, 'T2_search_reviews_add');
  flushTimer();

  // Task 3: >= 2 distinct books + fn-cart(add)
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b3' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b3' } }), false); // same book does not count twice
  assert.equal(ctrl.onFnCall({ fn: 'fn-cart', act: 'add' }), false);           // still only 1 book
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b4' } }), true);  // 2nd distinct book completes
  assert.equal(ended.at(-1).task_id, 'T3_compare_books_add');
  flushTimer();

  // Task 4: fn-checkout + fn-invoice
  assert.equal(ctrl.onFnCall({ fn: 'fn-cart' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-checkout' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-invoice', act: 'create' }), true);
  assert.equal(ended.at(-1).task_id, 'T4_checkout_invoice');
  flushTimer();

  // Task 5: fn-book then back-out to fn-home (no fn-cart)
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), false); // returning from invoice before opening a book
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b5' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), true);
  assert.equal(ended.at(-1).task_id, 'T5_browse_abandon');
  assert.equal(ended.at(-1).abandoned_clean, 1);
  assert.equal(finished, 0);
  flushTimer();
  assert.equal(finished, 1);
});

test('v2_auto tasks: debounces all events and skips during 1500ms grace delay', () => {
  const ended = [], started = [];
  const timers = [];
  const ctrl = createTaskController({
    order: [4, 5],
    graceMs: 1500,
    schedule: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    onTaskEnd: e => ended.push(e),
    onTaskStart: e => started.push(e),
  });
  assert.equal(ctrl.onFnCall({ fn: 'fn-checkout' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-invoice', act: 'create' }), true);
  assert.equal(ctrl.getState().locked, true);
  // Rapid trailing calls and skip during the 1500ms grace delay must be ignored
  assert.equal(ctrl.onFnCall({ fn: 'fn-invoice' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b9' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), false);
  assert.equal(ctrl.skip(), false);
  assert.equal(ended.length, 1);
  assert.equal(timers.length, 1);

  timers.shift().fn();
  assert.equal(ctrl.getState().locked, false);
  assert.equal(ctrl.getState().taskNum, 5);
  assert.equal(started.length, 1);
  // Ensure Task 5 did not absorb the fn-book event fired during Task 4's grace window
  assert.equal(ctrl.getState().progress.inspectedBook, false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), false);
});

test('v2_auto tasks: abandonment task advances on back-out to fn-catalog without firing fn-cart', () => {
  const ended = [];
  const timers = [];
  const ctrl = createTaskController({
    order: [5],
    schedule: fn => { timers.push(fn); return timers.length; },
    onTaskEnd: e => ended.push(e),
  });
  assert.equal(ctrl.onFnCall({ fn: 'fn-home' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-catalog' }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-book', params: { id: 'b12' } }), false);
  assert.equal(ctrl.onFnCall({ fn: 'fn-reviews', params: { id: 'b12' } }), false);
  // Back out to catalog without clicking add-to-cart
  assert.equal(ctrl.onFnCall({ fn: 'fn-catalog' }), true);
  assert.equal(ended.length, 1);
  assert.equal(ended[0].task_id, 'T5_browse_abandon');
  assert.equal(ended[0].reason, 'auto');
  assert.equal(ended[0].abandoned_clean, 1);
});

test('v2_auto tasks: Shift+ArrowRight moderator skip logs reason moderator_skip and ignores text inputs', () => {
  assert.equal(isModeratorSkipKey({ shiftKey: true, key: 'ArrowRight' }, 'BODY'), true);
  assert.equal(isModeratorSkipKey({ shiftKey: false, key: 'ArrowRight' }, 'BODY'), false);
  assert.equal(isModeratorSkipKey({ shiftKey: true, ctrlKey: true, key: 'ArrowRight' }, 'BODY'), false);
  assert.equal(isModeratorSkipKey({ shiftKey: true, key: 'ArrowRight' }, 'INPUT'), false);
  assert.equal(isModeratorSkipKey({ shiftKey: true, key: 'ArrowRight' }, 'TEXTAREA'), false);

  const ended = [], started = [];
  const timers = [];
  const ctrl = createTaskController({
    order: [1, 2],
    schedule: fn => { timers.push(fn); return timers.length; },
    onTaskEnd: e => ended.push(e),
    onTaskStart: e => started.push(e),
  });
  assert.equal(ctrl.skip(), true);
  assert.deepEqual(ended[0], { task: 1, task_index: 0, task_id: 'T1_catalog_add', reason: 'moderator_skip' });
  assert.equal(ctrl.getState().bannerState.kind, 'skip');
  timers.shift()();
  assert.equal(started[0].task_id, 'T2_search_reviews_add');
});

test('protocol_version compatibility: v1_manual default vs v2_auto exact taskbar bounding-box masking', () => {
  const v1 = mkSession(goodEvents());
  assert.equal(protocolVersionOf(v1, goodEvents()), 'v1_manual');
  const v1Res = buildAll([v1]);
  const v1Hdr = v1Res['sessions.csv'].trim().split('\n')[0].split(',');
  const v1Row = v1Res['sessions.csv'].trim().split('\n')[1].split(',');
  assert.equal(v1Row[v1Hdr.indexOf('protocol_version')], 'v1_manual');

  // v2_auto session with centered slim taskbar-banner [570, 990, 1350, 1044]
  const v2Events = [
    { t: 0, type: 'session_start', r: '/', extra: { cfg: { protocol_version: 'v2_auto', keepAliveMs: 90000, horizonMs: 5000, coldStartMs: { 'fn-book': 1900 } } } },
    {
      t: 0, type: 'layout', r: '/',
      extra: {
        vw: 1920, vh: 1054, dpr: 1, sh: 2000, reason: 'pageview',
        targets: [
          ['taskbar-banner', '', 570, 990, 1350, 1044, 1, 0],
          ['side-book', 'fn-book', 100, 950, 300, 1050, 0, 0],
          ['center-book', 'fn-book', 800, 950, 1000, 1050, 0, 0],
        ],
      },
    },
    { t: 3000, type: 'fn_call', fn: 'fn-book', r: '/book/1', extra: {} },
  ];
  const v2Samples = [
    // Pointer at bottom-left OUTSIDE centered banner (x=200 < 570, y=1020) => NOT task_ui!
    { t: 100, dt: 25, x: 200, y: 1020, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [['side-book', 0, 0]], r: '/' },
    // Pointer INSIDE centered banner (x=900 in [570,1350], y=1020 in [990,1044]) => IS task_ui!
    { t: 200, dt: 25, x: 900, y: 1020, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [['center-book', 0, 0]], r: '/' },
  ];
  const v2Session = {
    id: '22345678-aaaa-bbbb-cccc-000000000002',
    meta: { participant: 'P99', protocol_version: 'v2_auto', device: { input: 'mouse', wheel: 'notch', vw: 1920, vh: 1054, dpr: 1 }, taskOrder: [1, 2, 3, 4, 5] },
    chunks: [{ seq: 1, data: JSON.stringify({ s: v2Samples, e: v2Events }) }],
  };
  const v2Res = buildAll([v2Session]);
  const sRow = v2Res['sessions.csv'].trim().split('\n')[1].split(',');
  assert.equal(sRow[v1Hdr.indexOf('protocol_version')], 'v2_auto');

  const labLines = v2Res['labeled.csv'].trim().split('\n');
  const lh = labLines[0].split(',');
  const r0 = labLines[1].split(',');
  const r1 = labLines[2].split(',');
  // Sample 0 (beside banner): preserved as valid browsing!
  assert.equal(r0[lh.indexOf('is_task_ui')], '0');
  assert.equal(r0[lh.indexOf('label_valid')], '1');
  assert.equal(r0[lh.indexOf('hover_id')], 'side-book');
  assert.equal(r0[lh.indexOf('d1')], '0');
  // Sample 1 (inside banner rect): masked cleanly!
  assert.equal(r1[lh.indexOf('is_task_ui')], '1');
  assert.equal(r1[lh.indexOf('label_valid')], '0');
  assert.equal(r1[lh.indexOf('hover_id')], '');
  assert.ok(Number(r1[lh.indexOf('d1')]) > 0);
});

/* ======================= Phase A: backend, remote sink, offline audit ======================= */

const sidN = i => `aaaaaaaa-0000-4000-8000-${String(i).padStart(12, '0')}`;
const sample1 = (t, dt = 25) => ({ t, dt, x: 10, y: 10, vx: 0, vy: 0, sy: 0, svy: 0, pt: 'mouse', h: '', hd: 0, nn: [], r: '/' });
const chunkBody = (sid, seq, extra = {}) => ({ sid, seq, tStart: seq * 100, data: JSON.stringify({ s: [sample1(seq * 100)], e: [] }), ...extra });
const postJson = (base, p, body, headers = {}) => fetch(base + p, {
  method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: typeof body === 'string' ? body : JSON.stringify(body),
});
const sessBody = (id, participant = 'R1ABCD', extra = {}) => ({
  id, participant, study_version: 'v3_remote_realistic', input_device: 'touchpad', protocol_version: 'v2_auto',
  device: { input: 'mouse', vw: 1440, vh: 900, dpr: 2, startEpoch: 1700000000000 }, taskOrder: [1, 2, 3, 4, 5], ...extra,
});

async function withServer(opts, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-pa-data-'));
  const pub = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-pa-pub-'));
  fs.mkdirSync(path.join(pub, 'covers'));
  fs.writeFileSync(path.join(pub, 'index.html'), '<!doctype html><title>t</title>');
  fs.writeFileSync(path.join(pub, 'covers', 'test.svg'), '<svg xmlns="http://www.w3.org/2000/svg" width="3" height="4"/>');
  const servers = [];
  const open = async (o = {}, d = dir) => {
    const s = await startServer(0, d, { root: pub, ...opts, ...o });
    servers.push(s);
    return { srv: s, base: `http://127.0.0.1:${s.address().port}` };
  };
  const first = await open();
  try { await fn({ ...first, dir, pub, open }); }
  finally {
    for (const s of servers) { s.closeAllConnections?.(); await new Promise(r => s.close(() => r())); }
    fs.rmSync(dir, { recursive: true, force: true }); fs.rmSync(pub, { recursive: true, force: true });
  }
}

function readZip(buf) {
  let eocd = -1;
  for (let i = buf.length - 22; i >= 0; i--) if (buf.readUInt32LE(i) === 0x06054b50) { eocd = i; break; }
  assert.ok(eocd >= 0, 'zip end-of-central-directory found');
  const n = buf.readUInt16LE(eocd + 10);
  let p = buf.readUInt32LE(eocd + 16);
  const out = new Map();
  for (let k = 0; k < n; k++) {
    assert.equal(buf.readUInt32LE(p), 0x02014b50);
    const method = buf.readUInt16LE(p + 10), crc = buf.readUInt32LE(p + 16), csize = buf.readUInt32LE(p + 20), usize = buf.readUInt32LE(p + 24);
    const nlen = buf.readUInt16LE(p + 28), elen = buf.readUInt16LE(p + 30), clen = buf.readUInt16LE(p + 32), lho = buf.readUInt32LE(p + 42);
    const name = buf.toString('utf8', p + 46, p + 46 + nlen);
    assert.equal(buf.readUInt32LE(lho), 0x04034b50);
    const ds = lho + 30 + buf.readUInt16LE(lho + 26) + buf.readUInt16LE(lho + 28);
    const raw = buf.subarray(ds, ds + csize);
    const data = method === 8 ? zlib.inflateRawSync(raw) : raw;
    assert.equal(data.length, usize, name);
    assert.equal(crc32(data), crc, name);
    out.set(name, data);
    p += 46 + nlen + elen + clen;
  }
  return out;
}

test('serve: /health, security headers, svg MIME + immutable cache for /covers, real 404 for missing assets, SPA fallback', async () => {
  await withServer({}, async ({ base }) => {
    const h = await fetch(`${base}/health`);
    assert.equal(h.status, 200);
    const hj = await h.json();
    assert.equal(hj.ok, true);
    assert.equal(typeof hj.uptime_s, 'number');
    assert.equal(h.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(h.headers.get('x-frame-options'), 'DENY');
    assert.equal(h.headers.get('referrer-policy'), 'no-referrer');
    assert.match(h.headers.get('content-security-policy'), /default-src 'self'/);
    assert.match(h.headers.get('content-security-policy'), /frame-ancestors 'none'/);

    const svg = await fetch(`${base}/covers/test.svg`);
    assert.equal(svg.status, 200);
    assert.equal(svg.headers.get('content-type'), 'image/svg+xml');
    assert.match(svg.headers.get('cache-control'), /immutable/);
    assert.match(svg.headers.get('cache-control'), /max-age=31536000/);
    assert.equal(svg.headers.get('x-content-type-options'), 'nosniff');

    assert.equal((await fetch(`${base}/covers/missing.svg`)).status, 404);
    assert.equal((await fetch(`${base}/js/nothing.js`)).status, 404);
    const spa = await fetch(`${base}/book/book-07`);
    assert.equal(spa.status, 200);
    assert.match(spa.headers.get('content-type'), /text\/html/);
    assert.equal(spa.headers.get('cache-control'), 'no-store');
    assert.equal((await fetch(`${base}/.env`)).status, 404);
    assert.equal((await fetch(`${base}/api/unknown`, { method: 'POST', body: '{}' })).status, 404);
    assert.equal((await fetch(`${base}/api/chunk`)).status, 405);
  });
});

test('serve: atomic session creation and concurrent sessions/chunks never overwrite or interleave', async () => {
  await withServer({}, async ({ base, dir }) => {
    // 10 parallel creations of the same sid with different codes: exactly one file, first meta wins.
    const dupSid = sidN(999);
    const dups = await Promise.all(Array.from({ length: 10 }, (_, i) => postJson(base, '/api/session', sessBody(dupSid, `R${i}ZZZZ`))));
    assert.ok(dups.every(r => r.status === 200));
    const created = (await Promise.all(dups.map(r => r.json()))).filter(j => j.created).length;
    assert.equal(created, 1);
    assert.equal(fs.readdirSync(dir).filter(f => f.includes(dupSid)).length, 1);

    // 8 simultaneous remote participants x 6 chunks each, all in flight at once.
    const sids = Array.from({ length: 8 }, (_, i) => sidN(i + 1));
    await Promise.all(sids.map((sid, i) => postJson(base, '/api/session', sessBody(sid, `RP${i}ABCD`))));
    const all = sids.flatMap(sid => Array.from({ length: 6 }, (_, k) => postJson(base, '/api/chunk', chunkBody(sid, k + 1))));
    const res = await Promise.all(all);
    assert.ok(res.every(r => r.status === 200));
    for (const [i, sid] of sids.entries()) {
      const f = `RP${i}ABCD_${sid}.jsonl`;
      const lines = fs.readFileSync(path.join(dir, f), 'utf8').trim().split('\n').map(l => JSON.parse(l));
      assert.equal(lines.length, 7);
      assert.equal(lines[0].type, 'session');
      assert.deepEqual(lines.slice(1).map(l => l.seq).sort((a, b) => a - b), [1, 2, 3, 4, 5, 6]);
      for (const l of lines.slice(1)) assert.equal(l.type, 'chunk');
    }
    // a client-supplied "type" can never turn the session line into a chunk line
    const evil = sidN(500);
    await postJson(base, '/api/session', sessBody(evil, 'REVIL1', { type: 'chunk', createdAt: 'x' }));
    const meta = JSON.parse(fs.readFileSync(path.join(dir, `REVIL1_${evil}.jsonl`), 'utf8').trim().split('\n')[0]);
    assert.equal(meta.type, 'session');
    assert.notEqual(meta.createdAt, 'x');
  });
});

test('serve: chunk ingestion is idempotent by (sid, seq), including after restart and a torn last line', async () => {
  await withServer({}, async ({ base, dir, srv, open }) => {
    const sid = sidN(42);
    await postJson(base, '/api/session', sessBody(sid, 'RIDEM1'));
    const rs = await Promise.all(Array.from({ length: 6 }, (_, i) => postJson(base, '/api/chunk', chunkBody(sid, 1, { tStart: i }))));
    assert.ok(rs.every(r => r.status === 200));
    const dupFlags = (await Promise.all(rs.map(r => r.json()))).map(j => !!j.dup);
    assert.equal(dupFlags.filter(Boolean).length, 5);
    await postJson(base, '/api/chunk', chunkBody(sid, 2));
    const file = path.join(dir, `RIDEM1_${sid}.jsonl`);
    assert.equal(fs.readFileSync(file, 'utf8').trim().split('\n').length, 3);

    // restart: a retried seq 1/2 is still a duplicate; new seq 3 is appended
    srv.closeAllConnections?.(); await new Promise(r => srv.close(() => r()));
    const b2 = (await open()).base;
    const again = await postJson(b2, '/api/chunk', chunkBody(sid, 1));
    assert.equal((await again.json()).dup, true);
    assert.equal((await postJson(b2, '/api/chunk', chunkBody(sid, 3))).status, 200);
    assert.equal(fs.readFileSync(file, 'utf8').trim().split('\n').length, 4);

    // simulate a crash mid-write: torn line without trailing newline; next append must not fuse with it
    fs.appendFileSync(file, '{"type":"chunk","seq":9,"tSta');
    const b3 = (await open()).base;
    assert.equal((await postJson(b3, '/api/chunk', chunkBody(sid, 4))).status, 200);
    const sessions = loadDiskSessions(dir, { warn: false });
    assert.equal(sessions.length, 1);
    assert.equal(sessions[0].badLines, 1);
    assert.deepEqual(sessions[0].chunks.map(c => c.seq), [1, 2, 3, 4]);
  });
});

test('serve: validation, payload limits and sendBeacon-style bodies', async () => {
  await withServer({ maxChunkBodyBytes: 2000, maxSessionBodyBytes: 600 }, async ({ base }) => {
    const sid = sidN(7);
    assert.equal((await postJson(base, '/api/session', '{not json')).status, 400);
    assert.equal((await postJson(base, '/api/session', [1, 2])).status, 400);
    assert.equal((await postJson(base, '/api/session', { id: 'nope', participant: 'P1' })).status, 400);
    assert.equal((await postJson(base, '/api/session', sessBody(sid, 'RLIM01'))).status, 200);

    assert.equal((await postJson(base, '/api/chunk', chunkBody('bad-sid', 1))).status, 400);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, '1'))).status, 400);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, -1))).status, 400);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, 1, { data: 'not-json' }))).status, 400);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, 1, { data: JSON.stringify({ s: 'x' }) }))).status, 400);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sidN(8), 1))).status, 404);

    // oversized bodies are refused with 413 and the server keeps working afterwards
    const bigChunk = chunkBody(sid, 1, { data: JSON.stringify({ s: [], e: [], pad: 'x'.repeat(5000) }) });
    assert.equal((await postJson(base, '/api/chunk', bigChunk)).status, 413);
    assert.equal((await postJson(base, '/api/session', sessBody(sidN(9), 'RLIM02', { pad: 'y'.repeat(2000) }))).status, 413);
    // sendBeacon sends a Blob (application/json) or text/plain: both accepted
    const t = await fetch(`${base}/api/chunk`, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=UTF-8' }, body: JSON.stringify(chunkBody(sid, 1)) });
    assert.equal(t.status, 200);
    const bl = await fetch(`${base}/api/chunk`, { method: 'POST', body: new Blob([JSON.stringify(chunkBody(sid, 2))], { type: 'application/json' }) });
    assert.equal(bl.status, 200);
  });
  await withServer({ maxSessionBytes: 1500 }, async ({ base }) => {
    const sid = sidN(11);
    await postJson(base, '/api/session', sessBody(sid, 'RFULL1'));
    const codes = [];
    for (let i = 1; i <= 12; i++) codes.push((await postJson(base, '/api/chunk', chunkBody(sid, i))).status);
    assert.ok(codes.includes(200) && codes.includes(413), `per-session byte cap reached: ${codes}`);
  });
});

test('serve: proxy-aware rate limiting (TRUST_PROXY) and generous default limits', async () => {
  const lim = { chunk: 5, session: 3, windowMs: 60000 };
  await withServer({ trustProxy: true, rate: lim }, async ({ base }) => {
    const sid = sidN(21);
    const cf = ip => ({ 'CF-Connecting-IP': ip });
    for (let i = 0; i < 3; i++) assert.equal((await postJson(base, '/api/session', sessBody(i ? sidN(30 + i) : sid, 'RRATE1'), cf('1.1.1.1'))).status, 200);
    const s4 = await postJson(base, '/api/session', sessBody(sidN(34), 'RRATE1'), cf('1.1.1.1'));
    assert.equal(s4.status, 429);
    assert.ok(Number(s4.headers.get('retry-after')) >= 1);
    assert.equal((await postJson(base, '/api/session', sessBody(sidN(35), 'RRATE2'), cf('2.2.2.2'))).status, 200);

    // chunks: first X-Forwarded-For entry is the client; CF header for the same IP shares the bucket
    const xff = { 'X-Forwarded-For': '9.9.9.9, 10.0.0.1' };
    for (let i = 1; i <= 5; i++) assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, i), xff)).status, 200);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, 6), cf('9.9.9.9'))).status, 429);
    assert.equal((await postJson(base, '/api/chunk', chunkBody(sid, 6), { 'X-Forwarded-For': '8.8.8.8' })).status, 200);
  });
  // without TRUST_PROXY spoofed headers must NOT create separate buckets
  await withServer({ trustProxy: false, rate: { ...lim, chunk: 3 } }, async ({ base }) => {
    const sid = sidN(22);
    await postJson(base, '/api/session', sessBody(sid, 'RRATE3'));
    const codes = [];
    for (let i = 1; i <= 5; i++) codes.push((await postJson(base, '/api/chunk', chunkBody(sid, i), { 'CF-Connecting-IP': `7.7.7.${i}`, 'X-Forwarded-For': `6.6.6.${i}` })).status);
    assert.deepEqual(codes, [200, 200, 200, 429, 429]);
  });
  // default limits: 40 Hz flushes (one chunk / 5 s per participant) plus retries never see 429
  await withServer({}, async ({ base }) => {
    const sid = sidN(23);
    await postJson(base, '/api/session', sessBody(sid, 'RRATE4'));
    const codes = [];
    for (let batch = 0; batch < 6; batch++) {
      const rs = await Promise.all(Array.from({ length: 30 }, (_, i) => postJson(base, '/api/chunk', chunkBody(sid, batch * 30 + i + 1))));
      codes.push(...rs.map(r => r.status));
    }
    assert.equal(codes.length, 180);
    assert.ok(codes.every(c => c === 200), `statuses: ${[...new Set(codes)]}`);
  });
});

test('serve: GET /api/admin/export requires ADMIN_TOKEN header and streams a valid zip of root-level sessions', async () => {
  // disabled when no token configured
  await withServer({ adminToken: '' }, async ({ base }) => {
    assert.equal((await fetch(`${base}/api/admin/export`)).status, 503);
    assert.equal((await fetch(`${base}/api/admin/export`, { headers: { Authorization: 'Bearer anything' } })).status, 503);
  });
  const TOKEN = 'unit-test-admin-token-0123456789abcdef';
  await withServer({ adminToken: TOKEN }, async ({ base, dir }) => {
    const sidA = sidN(61), sidB = sidN(62);
    await postJson(base, '/api/session', sessBody(sidA, 'RADM01'));
    await postJson(base, '/api/session', sessBody(sidB, 'RADM02'));
    for (let i = 1; i <= 4; i++) await postJson(base, '/api/chunk', chunkBody(sidA, i));
    await postJson(base, '/api/chunk', chunkBody(sidB, 1));
    fs.mkdirSync(path.join(dir, '_deleted'));
    fs.writeFileSync(path.join(dir, '_deleted', 'RGONE1_x.jsonl'), 'secret\n');

    assert.equal((await fetch(`${base}/api/admin/export`)).status, 401);
    assert.equal((await fetch(`${base}/api/admin/export`, { headers: { Authorization: 'Bearer wrong-token' } })).status, 401);
    assert.equal((await fetch(`${base}/api/admin/export`, { headers: { Authorization: TOKEN } })).status, 401, 'bare token without Bearer scheme');
    assert.equal((await fetch(`${base}/api/admin/export?token=${TOKEN}&admin_token=${TOKEN}`)).status, 401, 'token in URL is never accepted');
    assert.equal((await fetch(`${base}/api/admin/export`, { method: 'POST', headers: { Authorization: `Bearer ${TOKEN}` } })).status, 405);

    for (const headers of [{ Authorization: `Bearer ${TOKEN}` }, { 'X-Admin-Token': TOKEN }]) {
      const r = await fetch(`${base}/api/admin/export`, { headers });
      assert.equal(r.status, 200);
      assert.equal(r.headers.get('content-type'), 'application/zip');
      assert.match(r.headers.get('content-disposition'), /attachment; filename="bookstore-sessions-\d{8}-\d{6}\.zip"/);
      assert.equal(r.headers.get('cache-control'), 'no-store');
      const files = readZip(Buffer.from(await r.arrayBuffer()));
      assert.deepEqual([...files.keys()].sort(), [`RADM01_${sidA}.jsonl`, `RADM02_${sidB}.jsonl`, 'MANIFEST.json'].sort());
      for (const name of [`RADM01_${sidA}.jsonl`, `RADM02_${sidB}.jsonl`]) assert.ok(files.get(name).equals(fs.readFileSync(path.join(dir, name))), name);
      assert.equal(JSON.parse(files.get('MANIFEST.json')).sessions, 2);
      assert.ok(![...files.keys()].some(k => k.includes('RGONE1') || k.includes('_deleted')));

      // the unzipped files drop straight into tools/export.js's loader
      const out = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-pa-unzip-'));
      try {
        for (const [name, data] of files) fs.writeFileSync(path.join(out, name), data);
        const loaded = loadDiskSessions(out, { warn: false });
        assert.equal(loaded.length, 2);
        assert.equal(buildAll(loaded, {})._summary.corrupted_chunks_skipped, 0);
      } finally { fs.rmSync(out, { recursive: true, force: true }); }
    }
  });
});

test('serve: admin export is rate limited and public POST /api/delete is disabled (404)', async () => {
  await withServer({ adminToken: 'tok-tok-tok-tok-tok-tok', rate: { admin: 3, windowMs: 60000 } }, async ({ base }) => {
    const codes = [];
    for (let i = 0; i < 5; i++) codes.push((await fetch(`${base}/api/admin/export`, { headers: { Authorization: 'Bearer nope' } })).status);
    assert.deepEqual(codes, [401, 401, 401, 429, 429]);
  });
  await withServer({}, async ({ base, dir }) => {
    await postJson(base, '/api/session', sessBody(sidN(71), 'RKEEP1'));
    await postJson(base, '/api/chunk', chunkBody(sidN(71), 1));
    assert.equal((await postJson(base, '/api/delete', { sid: sidN(71) })).status, 404);
    assert.deepEqual(fs.readdirSync(dir).filter(f => f.endsWith('.jsonl')), [`RKEEP1_${sidN(71)}.jsonl`]);
  });
});

test('zipFiles: unicode names, empty files and large payloads round-trip with correct CRC', async () => {
  const big = Buffer.from('0123456789abcdef'.repeat(250000)); // ~4 MB
  const parts = [];
  await zipFiles([
    { name: 'ملف.jsonl', mtime: Date.UTC(2026, 11, 5), read: async () => Buffer.from('{"a":1}\n') },
    { name: 'empty.jsonl', read: async () => Buffer.alloc(0) },
    { name: 'big.jsonl', read: async () => big },
  ], async b => { parts.push(Buffer.from(b)); });
  const files = readZip(Buffer.concat(parts));
  assert.equal(files.get('ملف.jsonl').toString(), '{"a":1}\n');
  assert.equal(files.get('empty.jsonl').length, 0);
  assert.ok(files.get('big.jsonl').equals(big));
  assert.equal(crc32(Buffer.from('123456789')), 0xCBF43926);
});

test('sink.js: same-origin /api by default on any host, firebase opt-in only, backoff retries, keepalive only on unload', async () => {
  const mem = () => { const m = new Map(); return { getItem: k => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), removeItem: k => m.delete(k), key: i => [...m.keys()][i] ?? null, get length() { return m.size; } }; };
  const saved = {};
  const def = (k, v) => { saved[k] = Object.getOwnPropertyDescriptor(globalThis, k); Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true }); };
  const ss = mem(), ls = mem();
  def('sessionStorage', ss); def('localStorage', ls);
  let beacon = () => true;
  def('navigator', { sendBeacon: (...a) => beacon(...a) });
  const calls = [];
  let script = [];
  def('fetch', async (url, init) => {
    calls.push({ url, init });
    const next = script.shift() ?? { status: 200 };
    if (next.throw) throw new TypeError('network down');
    return { ok: next.status >= 200 && next.status < 300, status: next.status, headers: new Headers(next.headers || {}) };
  });
  try {
    sinkMod.configureSink({ baseMs: 1, maxMs: 5, maxRetries: 3 });
    // 1) default: same-origin server sink on every host (no location/hostname dependence)
    assert.equal(sinkMod.isLocal(), true);
    const sink = await sinkMod.createSink();
    assert.equal(sink.local, true);
    const chunk = { seq: 1, tStart: 0, data: '{"s":[],"e":[]}' };
    const sid = sidN(5);

    // 2) transient 503s are retried with backoff, request has no keepalive
    script = [{ status: 503 }, { status: 503 }, { status: 200 }];
    await sink.writeChunk(sid, chunk);
    assert.equal(calls.length, 3);
    assert.ok(calls.every(c => c.url === '/api/chunk' && !('keepalive' in c.init)));
    // 3) network errors and 429 + Retry-After are retried too
    calls.length = 0; script = [{ throw: true }, { status: 429, headers: { 'Retry-After': '1' } }, { status: 200 }];
    await sink.writeChunk(sid, { ...chunk, seq: 2 });
    assert.equal(calls.length, 3);
    // 4) permanent failure surfaces after maxRetries+1 attempts (queue keeps the chunk and retries later)
    calls.length = 0; script = [{ status: 500 }, { status: 500 }, { status: 500 }, { status: 500 }, { status: 500 }];
    await assert.rejects(sink.writeChunk(sid, { ...chunk, seq: 3 }), e => e.status === 500);
    assert.equal(calls.length, 4);
    // 5) server-rejected (400/413) chunks are not retried forever: recorded visibly and skipped
    calls.length = 0; script = [{ status: 400 }];
    await sink.writeChunk(sid, { ...chunk, seq: 4 });
    assert.equal(calls.length, 1);
    assert.deepEqual(globalThis.__droppedChunks.map(d => [d.seq, d.status]), [[4, 400]]);
    // 6) 404 recreates the session from the stored doc, then re-sends the chunk
    await sink.createSession(sid, { participant: 'RSINK1', taskOrder: [1] });
    calls.length = 0; script = [{ status: 404 }, { status: 200 }, { status: 200 }];
    await sink.writeChunk(sid, { ...chunk, seq: 5 });
    assert.deepEqual(calls.map(c => c.url), ['/api/chunk', '/api/session', '/api/chunk']);
    // 7) keepalive only while hidden/unloading
    calls.length = 0; script = [];
    sink.setKeepalive(true); await sink.writeChunk(sid, { ...chunk, seq: 6 });
    assert.equal(calls[0].init.keepalive, true);
    sink.setKeepalive(false); calls.length = 0; await sink.writeChunk(sid, { ...chunk, seq: 7 });
    assert.ok(!('keepalive' in calls[0].init));
    // 8) pagehide: sendBeacon first; if refused, keepalive fetch fallback and chunk stays pending (returns false)
    calls.length = 0; beacon = () => true;
    assert.equal(sink.sendBeacon(sid, { ...chunk, seq: 8 }), true);
    assert.equal(calls.length, 0);
    beacon = () => false;
    assert.equal(sink.sendBeacon(sid, { ...chunk, seq: 9 }), false);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].init.keepalive, true);
    beacon = () => { throw new Error('quota'); };
    assert.equal(sink.sendBeacon(sid, { ...chunk, seq: 10 }), false);
    assert.equal(calls.length, 2);
    // 9) Firebase is strictly opt-in
    sessionStorage.setItem('bs_flag_firebase', '1');
    assert.equal(sinkMod.isLocal(), false);
  } finally {
    for (const [k, d] of Object.entries(saved)) { if (d) Object.defineProperty(globalThis, k, d); else delete globalThis[k]; }
    delete globalThis.__droppedChunks; delete globalThis.__chunks; delete globalThis.__sessionDoc; delete globalThis.__dump;
    sinkMod.configureSink({ baseMs: 400, maxMs: 8000, maxRetries: 3 });
  }
});

function mkRemote({ study = 'v3_remote_realistic', device = 'touchpad', dt = 25, n = 120, seqs = [1], end = true, wheelN = 60, wheelNotch = 5, corrupt = false, ua = 'chrome/Windows' } = {}) {
  const ev = goodEvents().filter(e => end || e.type !== 'session_end')
    .map(e => (e.type === 'session_end' ? { ...e, extra: { wheel_n: wheelN, wheel_notch: wheelNotch } } : e));
  if (study) ev[0] = { ...ev[0], extra: { ...ev[0].extra, cfg: { ...ev[0].extra.cfg, study_version: study } } };
  const samples = Array.from({ length: n }, (_, i) => sample1(i * dt, i ? dt : 0));
  const meta = {
    participant: 'R7K2QX', ...(study ? { study_version: study } : {}), ...(device ? { input_device: device } : {}), protocol_version: 'v2_auto',
    device: { input: 'mouse', wheel: 'declared', vw: 1440, vh: 900, dpr: 2, browser: 'chrome', platform: 'Windows', userAgentCoarse: ua, startEpoch: 1700000000000 },
    taskOrder: [1, 2, 3, 4, 5],
  };
  const chunks = seqs.map((seq, i) => ({ seq, data: corrupt && i === 0 ? '{broken' : JSON.stringify({ s: i === 0 ? samples : [], e: i === 0 ? ev : [] }) }));
  return { id: 'bbbbbbbb-0000-4000-8000-000000000001', meta, chunks };
}

test('sessions.csv: study_version / input_device / pointer_type / user_agent_coarse / effective_hz, legacy defaults, declared-touchpad handling', () => {
  const row = s => { const p = parseSession(s); return sessionRow(s, p, {}); };
  // legacy P01-P07-style session (no study metadata at all) => v1_local / mouse, valid
  const legacy = mkSession(goodEvents());
  const lr = sessionRow(legacy, parseSession(legacy), {});
  assert.equal(lr.study_version, 'v1_local');
  assert.equal(lr.input_device, 'mouse');
  assert.equal(lr.pointer_type, 'mouse');
  assert.equal(lr.valid, 1);
  const hdr = buildAll([legacy], {})['sessions.csv'].trim().split('\n')[0].split(',');
  for (const c of ['study_version', 'declared_device', 'input_device', 'device_reclassified', 'pointer_type', 'user_agent_coarse', 'effective_hz', 'upload_complete']) assert.ok(hdr.includes(c), c);
  assert.deepEqual(hdr.slice(-2), ['valid', 'exclude_reason']);

  // v3 session declaring touchpad with touchpad-like wheel stats is valid and NOT reclassified
  const v3t = row(mkRemote({ device: 'touchpad' }));
  assert.equal(v3t.study_version, 'v3_remote_realistic');
  assert.equal(v3t.declared_device, 'touchpad');
  assert.equal(v3t.input_device, 'touchpad');
  assert.equal(v3t.device_reclassified, 0);
  assert.equal(v3t.user_agent_coarse, 'chrome/Windows');
  assert.equal(v3t.exclude_reason, '');
  assert.equal(v3t.valid, 1);
  // complete v3 session declaring mouse with smooth touchpad wheel deltas stays VALID and is reclassified to touchpad
  const v3mReclass = row(mkRemote({ device: 'mouse' }));
  assert.equal(v3mReclass.valid, 1);
  assert.equal(v3mReclass.exclude_reason, '');
  assert.equal(v3mReclass.declared_device, 'mouse');
  assert.equal(v3mReclass.input_device, 'touchpad');
  assert.equal(v3mReclass.device_reclassified, 1);
  // incomplete mouse-declared session with smooth wheel deltas still stays INVALID
  const v3mBad = mkRemote({ device: 'mouse', end: false });
  const v3mBadRow = row(v3mBad);
  assert.equal(v3mBadRow.valid, 0);
  assert.match(v3mBadRow.exclude_reason, /no_session_end/);
  assert.equal(filterSessions([v3mBad]).kept.length, 0);

  // effective rate
  assert.equal(row(mkRemote({ dt: 25 })).effective_hz, 40);
  assert.equal(effectiveHz(parseSession(mkRemote({ dt: 25 })).samples), 40);
  assert.equal(row(mkRemote({ dt: 50 })).effective_hz, 20);
  assert.equal(row(mkRemote({ n: 5 })).effective_hz, '', 'too few moving samples to estimate');
});

test('auditWarnings: low effective_hz and incomplete upload (no session_end / missing or corrupt chunks) are flagged; healthy sessions are not', () => {
  const warn = s => auditWarnings(sessionRow(s, parseSession(s), {}));
  assert.deepEqual(warn(mkRemote({ dt: 25 })), []);
  assert.deepEqual(warn(mkRemote({ dt: 25, seqs: [1, 2, 3] })), []);
  assert.match(warn(mkRemote({ dt: 66.7 })).join('|'), /LOW_HZ\(15<25\)/);
  assert.deepEqual(warn(mkRemote({ dt: 40 })), [], '25 Hz exactly is acceptable');
  assert.match(warn(mkRemote({ seqs: [1, 2, 4] })).join('|'), /INCOMPLETE_UPLOAD\(missing_chunks=1\)/);
  assert.match(warn(mkRemote({ end: false })).join('|'), /INCOMPLETE_UPLOAD\(no_session_end\)/);
  assert.match(warn(mkRemote({ corrupt: true })).join('|'), /corrupt_chunks=1/);
  const incomplete = sessionRow(mkRemote({ seqs: [1, 3] }), parseSession(mkRemote({ seqs: [1, 3] })), {});
  assert.equal(incomplete.upload_complete, 0);
  assert.equal(incomplete.valid, 1, 'audit warnings never change validity');
  // legacy sessions without any new metadata stay clean
  assert.deepEqual(warn(mkSession(goodEvents(), { dur: 200000 })).filter(w => w.startsWith('INCOMPLETE')), []);
});

test('simulated remote session over HTTP -> NDJSON -> export + audit CLI (v3 metadata, proxy IP, beacon-style chunks)', async () => {
  await withServer({ trustProxy: true }, async ({ base, dir }) => {
    const sid = sidN(88);
    const hdr = { 'CF-Connecting-IP': '203.0.113.9' };
    const full = mkRemote({ dt: 25 });
    const body = { ...sessBody(sid, 'R7K2QX'), device: full.meta.device };
    assert.equal((await postJson(base, '/api/session', body, hdr)).status, 200);
    const data = full.chunks[0].data;
    // chunk 2 first (out of order) then 1, plus a retried duplicate of 1 and a sendBeacon-style text/plain body
    assert.equal((await postJson(base, '/api/chunk', { sid, seq: 2, tStart: 5, data: JSON.stringify({ s: [], e: [] }) }, hdr)).status, 200);
    assert.equal((await postJson(base, '/api/chunk', { sid, seq: 1, tStart: 0, data }, hdr)).status, 200);
    const beacon = await fetch(`${base}/api/chunk`, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=UTF-8', ...hdr }, body: JSON.stringify({ sid, seq: 1, tStart: 0, data }) });
    assert.equal((await beacon.json()).dup, true);

    const root = fileURLToPath(new URL('..', import.meta.url));
    const run = script => spawnSync(process.execPath, [path.join(root, 'tools', script), '--data', dir, ...(script === 'export.js' ? ['--out', path.join(dir, '..', 'bs-pa-out-' + sid)] : [])], { encoding: 'utf8' });
    const outDir = path.join(dir, '..', 'bs-pa-out-' + sid);
    try {
      const ex = run('export.js');
      assert.equal(ex.status, 0, ex.stderr);
      const sessCsv = fs.readFileSync(path.join(outDir, 'sessions.csv'), 'utf8').replace(/^\ufeff/, '').trim().split('\n');
      const h = sessCsv[0].split(','), r = sessCsv[1].split(',');
      assert.equal(r[h.indexOf('study_version')], 'v3_remote_realistic');
      assert.equal(r[h.indexOf('input_device')], 'touchpad');
      assert.equal(r[h.indexOf('effective_hz')], '40');
      assert.equal(r[h.indexOf('upload_complete')], '1');
      const au = run('audit_sessions.js');
      assert.equal(au.status, 0, au.stderr);
      assert.match(au.stdout, /R7K2QX\s+\| v3_remote_realistic/);
      assert.match(au.stdout, /mouse\/touchpad/);
      assert.match(au.stdout, /complete/);
      assert.ok(!/LOW_HZ|INCOMPLETE_UPLOAD|touchpad_suspected/.test(au.stdout), au.stdout);
    } finally { fs.rmSync(outDir, { recursive: true, force: true }); }
  });
});

/* ======================= Phase B: real catalog, covers MIME, flexible desktop gate ======================= */

test('serve: /covers/* serves jpg, png, webp, and svg with exact Content-Type and immutable cache', async () => {
  await withServer({}, async ({ base, pub }) => {
    fs.writeFileSync(path.join(pub, 'covers', 'a.jpg'), Buffer.from([0xFF, 0xD8, 0xFF, 0xE0]));
    fs.writeFileSync(path.join(pub, 'covers', 'b.png'), Buffer.from([0x89, 0x50, 0x4E, 0x47]));
    fs.writeFileSync(path.join(pub, 'covers', 'c.webp'), Buffer.from('RIFF0000WEBP'));
    const cases = [
      ['a.jpg', 'image/jpeg'],
      ['b.png', 'image/png'],
      ['c.webp', 'image/webp'],
      ['test.svg', 'image/svg+xml'],
    ];
    for (const [f, mime] of cases) {
      const r = await fetch(`${base}/covers/${f}`);
      assert.equal(r.status, 200, f);
      assert.equal(r.headers.get('content-type'), mime, f);
      assert.match(r.headers.get('cache-control'), /public, max-age=31536000, immutable/, f);
    }
  });
});

test('data.js: 80 real books, unique descriptions & reviews, task searches work, and 100% local cover files exist', () => {
  assert.ok(BOOKS.length >= 80, `Expected >= 80 books, got ${BOOKS.length}`);
  assert.equal(new Set(BOOKS.map(b => b.id)).size, BOOKS.length);
  assert.equal(new Set(BOOKS.map(b => b.category)).size, CATEGORIES.length);
  assert.equal(new Set(BOOKS.map(b => b.description)).size, BOOKS.length, 'every book must have a unique description');

  const coversDir = fileURLToPath(new URL('../public/covers', import.meta.url));
  for (const b of BOOKS) {
    assert.ok(byId(b.id) === b);
    const revs = reviewsFor(b);
    assert.ok(revs.length >= 3, `${b.id} must have >= 3 unique reviews`);
    assert.equal(new Set(revs.map(r => r.text)).size, revs.length, `${b.id} reviews must be distinct`);
    assert.ok(b.cover.startsWith('/covers/'), `${b.id} cover path must be local`);
    const abs = path.join(coversDir, path.basename(b.cover));
    assert.ok(fs.existsSync(abs), `missing cover file ${abs}`);
    assert.ok(fs.statSync(abs).size > 200, `empty cover file ${abs}`);
  }

  for (const kw of ['تاريخ', 'برمجة', 'علوم', 'سحابية', 'روايات']) {
    const matches = BOOKS.filter(b => (b.title + ' ' + b.author + ' ' + b.category + ' ' + b.publisher + ' ' + b.description).includes(kw));
    assert.ok(matches.length >= 1, `Expected search match for "${kw}"`);
  }
});

test('gate.js: flexible desktop/laptop gate allows DPI scaling and touchscreens with fine pointer, blocks touch-only or <768px', () => {
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: false, width: 1280 }), { status: 'block', reason: 'no_fine_pointer' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 390 }), { status: 'block', reason: 'narrow_viewport' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 767 }), { status: 'block', reason: 'narrow_viewport' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 768 }), { status: 'warn', reason: 'suboptimal_width' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 854 }), { status: 'warn', reason: 'suboptimal_width' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 1023 }), { status: 'warn', reason: 'suboptimal_width' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 1024 }), { status: 'ok', reason: '' });
  assert.deepEqual(evaluateDesktopGate({ anyPointerFine: true, width: 1440 }), { status: 'ok', reason: '' });

  assert.equal(coarseUserAgent('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0', 'Win32'), 'chrome/Windows');
  assert.equal(coarseUserAgent('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Edg/124.0', 'MacIntel'), 'edge/macOS');
  const ids = new Set(Array.from({ length: 200 }, () => generateRemoteParticipantId()));
  assert.equal(ids.size, 200);
  for (const id of ids) assert.match(id, /^R[A-Z2-9]{7}$/);
});

test('api.js: normalizeArabic and fn-search handle hamza variants, taa marbuta, alef maqsura, and tashkeel', async () => {
  assert.equal(normalizeArabic('  الْكِتَابُ  '), 'الكتاب');
  assert.equal(normalizeArabic('إدارة أعمَال آلية'), 'اداره اعمال اليه');
  assert.equal(normalizeArabic('سحابية'), 'سحابيه');
  assert.equal(normalizeArabic('موسى'), 'موسي');

  for (const q of ['احمد', 'برمجه', 'سحابيه', 'الْكَوْن', 'انيس', 'مصطفي', 'اداره']) {
    const res = await callFn('fn-search', { q });
    assert.ok(res.items.length >= 1, `Expected normalized search match for "${q}"`);
  }
});

test('wallet credit: generateInitialCredit bounds exceed max 3-book cost and exports cleanly in sessions.csv', () => {
  const top3Sum = [...BOOKS].sort((a, b) => b.price - a.price).slice(0, 3).reduce((a, b) => a + b.price, 0);
  assert.ok(CREDIT_MIN > top3Sum, `CREDIT_MIN (${CREDIT_MIN}) must exceed max top-3 book cost (${top3Sum})`);
  for (let i = 0; i < 100; i++) {
    const c = generateInitialCredit();
    assert.ok(c >= CREDIT_MIN && c <= CREDIT_MAX);
    assert.equal((c - CREDIT_MIN) % CREDIT_STEP, 0);
  }
  const legacy = mkSession(goodEvents());
  const legacyRow = sessionRow(legacy, parseSession(legacy), {});
  assert.equal(legacyRow.initial_credit, '');

  const remote = mkRemote({ dt: 25 });
  remote.meta.initial_credit = 1750;
  const res = buildAll([remote], {});
  const hdr = res['sessions.csv'].trim().split('\n')[0].split(',');
  const vals = res['sessions.csv'].trim().split('\n')[1].split(',');
  assert.equal(vals[hdr.indexOf('initial_credit')], '1750');
  assert.deepEqual(hdr.slice(-2), ['valid', 'exclude_reason']);
});

/* ======================= Phase C: 5 telemetry & runtime bug-fix regressions ======================= */

test('Phase C bug 1: queue flush() does NOT burst micro-chunks for samples arriving mid-flight', async () => {
  const uploaded = [];
  let seq = 0, releaseFirst;
  const q = createChunkQueue({
    maxBytes: 45000,
    writeChunk: chunk => new Promise(res => {
      if (uploaded.length === 0 && !releaseFirst) {
        releaseFirst = () => { uploaded.push(chunk); res(); };
      } else {
        uploaded.push(chunk);
        res();
      }
    }),
    nextSeq: () => ++seq,
  });

  q.buf.e.push({ t: 100, type: 'session_resume', r: '/' });
  const p = q.flush();
  // Simulated 40Hz samples buffered DURING the in-flight upload must wait for the next flush() instead of bursting 1-sample chunks
  q.buf.s.push({ t: 125, x: 1, y: 1 });
  q.buf.s.push({ t: 150, x: 2, y: 2 });
  releaseFirst();
  await p;
  assert.equal(uploaded.length, 1, 'no micro-chunk burst during normal flush');
  assert.equal(q.buf.s.length, 2);
  await q.flush();
  assert.equal(uploaded.length, 2);
  assert.equal(JSON.parse(uploaded[1].data).s.length, 2);
});

test('Phase C bugs 2 & 5: single fn-invoice emission and cart count updated BEFORE task_end fires', async () => {
  const mem = new Map();
  const prevSS = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', {
    value: {
      getItem: k => (mem.has(k) ? mem.get(k) : null),
      setItem: (k, v) => mem.set(k, String(v)),
      removeItem: k => mem.delete(k),
    },
    configurable: true, writable: true,
  });
  try {
    storeMod.setSession({ sid: 's-cart-inv', initial_credit: 1600, wallet_balance: 1600, cart: [], cartTotal: 0 });
    const eventsLog = [];
    const ctrl = createTaskController({
      order: [1, 4],
      schedule: () => 1,
      onTaskEnd: extra => eventsLog.push({ type: 'task_end', ...extra, cart: storeMod.cartCount() }),
    });
    setOnCall((fn, _ms, _m, params) => {
      eventsLog.push({ type: 'fn_call', fn, act: params?.action || (params?.create ? 'create' : '') });
      ctrl.onFnCall({ fn, params });
    });

    await callFn('fn-catalog', {});
    await callFn('fn-cart', { action: 'add', id: BOOKS[0].id });
    const t1End = eventsLog.find(e => e.type === 'task_end' && e.task === 1);
    assert.ok(t1End, 'T1 should complete on fn-catalog + fn-cart(add)');
    assert.equal(t1End.cart, 1, 'cart count must already be 1 when task_end is recorded');

    await callFn('fn-invoice', { create: true });
    const inv = getInvoice(); // receipt rendering uses synchronous getter, zero extra fn-invoice call
    assert.ok(inv && inv.no.startsWith('DEMO-'));
    assert.equal(inv.total, BOOKS[0].price);
    assert.equal(storeMod.getSession().wallet_balance, 1600 - BOOKS[0].price);
    const invCalls = eventsLog.filter(e => e.type === 'fn_call' && e.fn === 'fn-invoice');
    assert.equal(invCalls.length, 1);
    assert.equal(invCalls[0].act, 'create');
  } finally {
    setOnCall(null);
    if (prevSS) Object.defineProperty(globalThis, 'sessionStorage', prevSS); else delete globalThis.sessionStorage;
  }
});

test('Phase C bug 3: loadDiskSessions + parseSession sort out-of-order seq chunks (17 before 16)', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-ooo-seq-'));
  try {
    const sid = sidN(123);
    const file = path.join(dir, `ROOO1_${sid}.jsonl`);
    const lines = [
      JSON.stringify({ type: 'session', id: sid, participant: 'ROOO1', study_version: 'v3_remote_realistic', device: { input: 'mouse' }, taskOrder: [1] }),
      JSON.stringify({ type: 'chunk', seq: 17, tStart: 39028.7, data: JSON.stringify({ s: [{ t: 39029, x: 50, y: 50, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' }], e: [{ t: 39028.7, type: 'visibility', r: '/', extra: { v: 'hidden' } }] }) }),
      JSON.stringify({ type: 'chunk', seq: 16, tStart: 35234.8, data: JSON.stringify({ s: [{ t: 35235, x: 40, y: 40, vx: 0, vy: 0, sy: 0, svy: 0, h: '', hd: 0, nn: [], r: '/' }], e: [{ t: 35234.8, type: 'pagehide', r: '/' }] }) }),
    ];
    fs.writeFileSync(file, lines.join('\n') + '\n');
    const loaded = loadDiskSessions(dir, { warn: false });
    assert.equal(loaded.length, 1);
    assert.deepEqual(loaded[0].chunks.map(c => c.seq), [16, 17]);
    const parsed = parseSession(loaded[0]);
    assert.equal(parsed.samples[0].t, 35235);
    assert.equal(parsed.events[0].type, 'pagehide');
    assert.equal(parsed.events[1].type, 'visibility');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test('Phase C bug 4: syncScrollHover updates live h/hd geometrically when scrolling under stationary cursor', () => {
  const hover = { id: 'card-1', fn: 'fn-book', start: 100 };
  const log = [];
  const targetsScrolled = [
    { id: 'card-1', fn: 'fn-book', l: 100, t: -120, r: 300, b: 80 },
    { id: 'card-2', fn: 'fn-book', l: 100, t: 110, r: 300, b: 360 },
  ];
  // Stationary cursor at (200, 200) now lands inside card-2 after scroll
  const changed = syncScrollHover(hover, targetsScrolled, 200, 200, 500, {
    onLeave: why => log.push(['leave', why, hover.id]),
    onEnter: (id, fn) => log.push(['enter', id, fn]),
  });
  assert.equal(changed, true);
  assert.equal(hover.id, 'card-2');
  assert.equal(hover.start, 500);
  assert.deepEqual(log, [['leave', 'scroll', 'card-1'], ['enter', 'card-2', 'fn-book']]);

  // Same card on next scroll tick -> no change, dwell keeps accruing
  assert.equal(syncScrollHover(hover, targetsScrolled, 200, 200, 525), false);
  assert.equal(hover.start, 500);

  // Scrolled into empty margin -> leaves card-2 and clears hover
  assert.equal(syncScrollHover(hover, targetsScrolled, 20, 20, 600, {
    onLeave: () => { hover.id = ''; hover.fn = ''; hover.start = 0; },
  }), true);
  assert.equal(hover.id, '');
});

test('wallet validation: rejects insufficient/zero balance without fn-invoice or deduction, deducts exact total when sufficient, and COD succeeds without deducting', async () => {
  const mem = new Map();
  const prevSS = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', {
    value: {
      getItem: k => (mem.has(k) ? mem.get(k) : null),
      setItem: (k, v) => mem.set(k, String(v)),
      removeItem: k => mem.delete(k),
    },
    configurable: true, writable: true,
  });
  try {
    const P = BOOKS[0].price;
    const calls = [];
    setOnCall((fn, _ms, _m, params) => calls.push({ fn, params }));

    // Case A: wallet_balance < total (short by 1)
    storeMod.setSession({ sid: 's-wal-a', initial_credit: P - 1, wallet_balance: P - 1, cart: [], cartTotal: 0 });
    await callFn('fn-cart', { action: 'add', id: BOOKS[0].id });
    const chkA = validateCheckout('wallet');
    assert.deepEqual({ ok: chkA.ok, reason: chkA.reason, shortfall: chkA.shortfall }, { ok: false, reason: 'insufficient_balance', shortfall: 1 });
    const failA = await callFn('fn-invoice', { create: true, payMethod: 'wallet' });
    assert.equal(failA.ok, false);
    assert.equal(failA.error, 'insufficient_balance');
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 0);
    assert.equal(storeMod.getSession().wallet_balance, P - 1);
    assert.equal(storeMod.getSession().cart.length, 1);
    assert.equal(getInvoice(), null);

    // Case B: wallet_balance === 0
    storeMod.update(s => { s.wallet_balance = 0; });
    const failB = await callFn('fn-invoice', { create: true, payMethod: 'wallet' });
    assert.equal(failB.ok, false);
    assert.equal(failB.error, 'insufficient_balance');
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 0);
    assert.equal(storeMod.getSession().wallet_balance, 0);
    assert.equal(storeMod.getSession().cart.length, 1);

    // Case C: COD succeeds with wallet_balance = 0 and wallet_balance = P - 1 without deducting
    const cod0 = await callFn('fn-invoice', { create: true, payMethod: 'cod' });
    assert.equal(cod0.ok, true);
    assert.equal(cod0.payMethod, 'cod');
    assert.equal(cod0.paidWithWallet, 0);
    assert.ok(cod0.no.startsWith('DEMO-'));
    assert.equal(storeMod.getSession().wallet_balance, 0);
    assert.equal(storeMod.getSession().cart.length, 0);
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 1);

    storeMod.update(s => { s.wallet_balance = P - 1; s.invoice = null; });
    await callFn('fn-cart', { action: 'add', id: BOOKS[0].id });
    const codShort = await callFn('fn-invoice', { create: true, payMethod: 'cod' });
    assert.equal(codShort.ok, true);
    assert.equal(storeMod.getSession().wallet_balance, P - 1);
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 2);

    // Case D: exact balance wallet_balance === total succeeds and deducts exact total to 0
    storeMod.update(s => { s.wallet_balance = P; s.invoice = null; });
    await callFn('fn-cart', { action: 'add', id: BOOKS[0].id });
    const okD = await callFn('fn-invoice', { create: true, payMethod: 'wallet' });
    assert.equal(okD.ok, true);
    assert.equal(okD.payMethod, 'wallet');
    assert.equal(okD.paidWithWallet, P);
    assert.equal(storeMod.getSession().wallet_balance, 0);
    assert.equal(storeMod.getSession().cart.length, 0);
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 3);

    // Case E: empty cart rejects both wallet and cod with zero fn-invoice calls
    const emptyW = await callFn('fn-invoice', { create: true, payMethod: 'wallet' });
    const emptyC = await callFn('fn-invoice', { create: true, payMethod: 'cod' });
    assert.equal(emptyW.ok, false);
    assert.equal(emptyW.error, 'empty_cart');
    assert.equal(emptyC.ok, false);
    assert.equal(emptyC.error, 'empty_cart');
    assert.equal(calls.filter(c => c.fn === 'fn-invoice').length, 3);
  } finally {
    setOnCall(null);
    if (prevSS) Object.defineProperty(globalThis, 'sessionStorage', prevSS); else delete globalThis.sessionStorage;
  }
});

test('serve.js: torn chunk line ending in newline is NOT deduplicated after server restart', async () => {
  await withServer({}, async ({ dir, open }) => {
    const sid = sidN(952);
    const fname = `RTORN1_${sid}.jsonl`;
    const meta = JSON.stringify({ type: 'session', id: sid, participant: 'RTORN1' });
    const torn = '{"type":"chunk","seq":2,"tStart":100,"data":"{broken\n';
    fs.writeFileSync(path.join(dir, fname), meta + '\n' + torn, 'utf8');

    const { base: base2 } = await open({}, dir);
    const res = await postJson(base2, '/api/chunk', { sid, seq: 2, tStart: 100, data: JSON.stringify({ s: [], e: [{ t: 100, type: 'pageview', r: '/' }] }) });
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.dup, false, 'previously torn line must not be treated as dup on subsequent restart');
  });
});

test('export/baseline filtering excludes invalid and exclude_sessions.json IDs by default + taskSubSteps reflects progress', () => {
  // 1) Sub-step progress indicators (especially T2 catching missing fn-reviews)
  assert.deepEqual(taskSubSteps(2, { sawSearch: true, sawReviews: false, addedCart: true }), [
    { label: 'البحث', done: true },
    { label: 'آراء القرّاء', done: false },
    { label: 'أضف للسلة', done: true },
  ]);
  assert.deepEqual(taskSubSteps(3, { books: ['book-01', 'book-02'], addedCart: false }), [
    { label: 'كتابين مختلفين (2/2)', done: true },
    { label: 'أضف للسلة', done: false },
  ]);

  // 2) Filtering + CLI verification against VALID, INVALID, and EXCLUDED sessions
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-filter-'));
  const dataDir = path.join(tmp, 'data');
  const outDir = path.join(tmp, 'out');
  const root = fileURLToPath(new URL('..', import.meta.url));
  try {
    fs.mkdirSync(dataDir);
    const writeSess = (pid, sid, extraOpts = {}) => {
      const s = mkRemote({ participant: pid, dt: 25, ...extraOpts });
      s.id = sid;
      s.meta.id = sid;
      s.meta.participant = pid;
      const lines = [
        JSON.stringify({ type: 'session', ...s.meta }),
        ...s.chunks.map(c => JSON.stringify({ type: 'chunk', seq: c.seq, tStart: 0, data: c.data })),
      ];
      fs.writeFileSync(path.join(dataDir, `${pid}_${sid}.jsonl`), lines.join('\n') + '\n');
    };
    writeSess('RKEEP1', sidN(961));
    writeSess('RRECL1', sidN(964), { device: 'mouse' });
    writeSess('RBAD01', sidN(962), { end: false });
    writeSess('RLBB7CHB', sidN(963));

    const exList = loadExcludeList(dataDir, ['RCLI01'], { excludeFile: '' });
    assert.ok(exList.includes('RLBB7CHB') && exList.includes('RCLI01'));

    const loaded = loadDiskSessions(dataDir, { warn: false });
    const fRes = filterSessions(loaded, { excludeCodes: exList });
    assert.deepEqual(fRes.kept.map(x => x.meta.participant).sort(), ['RKEEP1', 'RRECL1']);
    assert.deepEqual(fRes.excluded.map(x => x.code), ['RLBB7CHB']);
    assert.deepEqual(fRes.invalid.map(x => x.code), ['RBAD01']);

    // CLI: export.js keeps RKEEP1 + reclassified RRECL1, excludes RLBB7CHB and RBAD01 by default
    const exDefault = spawnSync(process.execPath, [path.join(root, 'tools', 'export.js'), '--data', dataDir, '--out', outDir], { encoding: 'utf8' });
    assert.equal(exDefault.status, 0, exDefault.stderr);
    const sessRowsDefault = fs.readFileSync(path.join(outDir, 'sessions.csv'), 'utf8').replace(/^\ufeff/, '').trim().split('\n');
    assert.equal(sessRowsDefault.length, 3, 'header + 2 valid sessions (including reclassified)');
    assert.ok(sessRowsDefault.join('\n').includes('RKEEP1') && sessRowsDefault.join('\n').includes('RRECL1'));

    // CLI: --include-invalid keeps RBAD01 while still excluding RLBB7CHB
    const exInc = spawnSync(process.execPath, [path.join(root, 'tools', 'export.js'), '--data', dataDir, '--out', outDir, '--include-invalid'], { encoding: 'utf8' });
    assert.equal(exInc.status, 0, exInc.stderr);
    const sessRowsInc = fs.readFileSync(path.join(outDir, 'sessions.csv'), 'utf8').replace(/^\ufeff/, '').trim().split('\n');
    assert.equal(sessRowsInc.length, 4);
    assert.ok(!sessRowsInc.join('\n').includes('RLBB7CHB'));

    // CLI: eval_rule_baseline.js evaluates only 2 valid sessions by default
    const rbDefault = spawnSync(process.execPath, [path.join(root, 'tools', 'eval_rule_baseline.js'), '--data', dataDir, '--out', outDir], { encoding: 'utf8' });
    assert.equal(rbDefault.status, 0, rbDefault.stderr);
    assert.match(rbDefault.stdout, /Sessions evaluated:\s*2\b/);

    // CLI: audit_sessions.js lists all 4 tagged clearly as VALID / INVALID / EXCLUDED + RECLASSIFIED note
    const au = spawnSync(process.execPath, [path.join(root, 'tools', 'audit_sessions.js'), '--data', dataDir], { encoding: 'utf8' });
    assert.equal(au.status, 0, au.stderr);
    assert.match(au.stdout, /RKEEP1\s+.*\|\s*VALID\s+\|/);
    assert.match(au.stdout, /RRECL1\s+.*\|\s*VALID\s+\|.*RECLASSIFIED\(mouse->touchpad\)/);
    assert.match(au.stdout, /RBAD01\s+.*\|\s*INVALID\s+\|/);
    assert.match(au.stdout, /RLBB7CHB\s+.*\|\s*EXCLUDED\s+\|/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
