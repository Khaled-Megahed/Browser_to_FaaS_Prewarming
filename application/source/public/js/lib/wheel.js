// كشف عجلة الماوس الحقيقية مقابل touchpad. نبحث عن أي نمط يميّز ماوساً فعلياً:
//  1) قفزات من مضاعفات 120 في wheelDeltaY (ماوس عادي، أي حجم، أي مقياس ويندوز)، أو deltaMode=1 (Firefox).
//  2) قفزات كبيرة منفصلة زمنياً (|deltaY| >= 20 بفاصل >= 20ms): ماوس بعجلة smooth أو إعدادات ويندوز/Logitech غير قياسية.
// والـtouchpad يعطي سيلاً من أحداث صغيرة ومتقاربة جداً (أقل من 20ms)، فيُرفض.
export function isNotch(e) {
  if (!e.deltaY) return false;
  if (e.deltaMode === 1) return true;
  const wd = e.wheelDeltaY;
  return typeof wd === 'number' && Math.abs(wd) >= 120 && Math.abs(wd) % 120 === 0;
}
// حدث "يشبه الماوس": قفزة من (1)، أو كبير ومنفصل زمنياً عن الذي قبله (2). gapMs = الفاصل عن الحدث السابق (null للأول).
export function mouseLikeEvent(e, gapMs) {
  if (isNotch(e)) return true;
  return Math.abs(e.deltaY || 0) >= 20 && (gapMs === null || gapMs >= 20);
}
// events: [{deltaY, deltaMode, wheelDeltaY, ts}] (ts بالـms، اختياري). يرجع {mouse, reason, notch, like, stream}
export function classifyWheel(events) {
  const n = events.length;
  if (n < 3) return { mouse: false, reason: 'need>=3', n };
  const gaps = events.map((e, i) => (i && e.ts != null && events[i - 1].ts != null) ? e.ts - events[i - 1].ts : null);
  const notch = events.filter(isNotch).length;
  const like = events.filter((e, i) => mouseLikeEvent(e, gaps[i])).length;
  const g = gaps.filter(x => x !== null).sort((a, b) => a - b);
  const medGap = g.length ? g[Math.floor(g.length / 2)] : null;
  const stream = n >= 5 && medGap !== null && medGap < 20; // سيل متقارب: touchpad
  const need = Math.ceil(n * 0.75);
  const cnt = {}; for (const e of events) { const k = Math.round(Math.abs(e.deltaY)); cnt[k] = (cnt[k] || 0) + 1; }
  const uniform = Math.max(...Object.values(cnt)) >= need && events.some(e => Math.abs(e.deltaY) >= 3);
  let mouse = false, reason = 'touchpad-like';
  if (notch >= need) { mouse = true; reason = 'notch(x120)'; }
  else if (!stream && like >= need) { mouse = true; reason = 'large-discrete'; }
  else if (!stream && uniform) { mouse = true; reason = 'uniform-steps'; }
  else if (stream) reason = 'stream(gap<20ms)';
  return { mouse, reason, n, notch, like, medGap };
}
export const looksLikeMouseWheel = events => classifyWheel(events).mouse;
// فحص أثناء الجلسة: يُشتبه بـtouchpad لو كانت أقل من نصف أحداث العجلة "تشبه الماوس" (بعد 15 حدثاً على الأقل).
export function touchpadSuspected(total, mouseLike) {
  return total >= 15 && mouseLike / total < 0.5;
}
