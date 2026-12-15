// المتنبئ القائم على القواعد. دوال نقية بلا DOM، فتعمل في المتصفح وفي Node للاختبار.
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));

export function rectDistance(r, x, y) {
  const dx = Math.max(r.l - x, 0, x - r.r);
  const dy = Math.max(r.t - y, 0, y - r.b);
  return Math.hypot(dx, dy);
}

// ctx: {x,y,vx,vy,svy,hoverId,hoverMs,targets:[{id,fn,l,t,r,b}], vh}
export function featuresFor(target, ctx) {
  const d = rectDistance(target, ctx.x, ctx.y);
  const cx = (target.l + target.r) / 2, cy = (target.t + target.b) / 2;
  const speed = Math.hypot(ctx.vx, ctx.vy);
  let cos = 0;
  if (speed > 5 && d > 0) {
    const dx = cx - ctx.x, dy = cy - ctx.y, dn = Math.hypot(dx, dy) || 1;
    cos = (ctx.vx * dx + ctx.vy * dy) / (speed * dn);
  }
  const speedToward = Math.max(0, speed * cos);
  const hovering = ctx.hoverId === target.id;
  const hoverMs = hovering ? ctx.hoverMs : 0;
  let scrollToward = 0;
  if (ctx.svy && ((ctx.svy > 0 && cy > ctx.y) || (ctx.svy < 0 && cy < ctx.y))) scrollToward = Math.abs(ctx.svy);
  return { d, cos, speed, speedToward, hoverMs, scrollToward };
}

export function scoreTarget(f, w) {
  return w.approach * clamp(f.speedToward / 800)
    + w.closeness * (1 / (1 + f.d / 150))
    + w.dwell * clamp(f.hoverMs / 600)
    + w.scroll * clamp(f.scrollToward / 1500);
}

export function estimateTimeToClick(f) {
  if (f.d === 0) return Math.max(100, 400 - Math.min(f.hoverMs, 300));
  return Math.min(120000, (f.d / Math.max(f.speedToward, 150)) * 1000);
}

// أفضل دالة (fn) من بين كل الأهداف: نأخذ أعلى درجة لكل دالة.
export function predict(ctx, params) {
  let best = null;
  for (const t of ctx.targets) {
    const f = featuresFor(t, ctx);
    const s = scoreTarget(f, params.weights);
    if (!best || s > best.s) best = { fn: t.fn, id: t.id, s, tHat: estimateTimeToClick(f), d: f.d };
  }
  return best;
}

export function newPredictorState() { return { warm: new Map() }; }

// يقرر هل يُرسل prewarm الآن. state.warm: fn -> وقت انتهاء الدفء.
export function decide(ctx, state, params, coldStartMs, keepAliveMs, now) {
  const cand = predict(ctx, params);
  if (!cand) return { cand: null, issue: false, reason: 'no-target' };
  for (const [fn, exp] of state.warm) if (exp <= now) state.warm.delete(fn);
  const cold = coldStartMs[cand.fn] ?? 2000;
  let reason = 'ok';
  let issue = false;
  if (cand.s < params.threshold) reason = 'low-score';
  else if (state.warm.has(cand.fn)) reason = 'already-warm';
  else if (cand.tHat < cold + params.deltaMs) reason = 'too-late-deadline';
  else if (cand.tHat > keepAliveMs - params.marginMs) reason = 'too-early-keepalive';
  else if (state.warm.size >= params.maxWarm) reason = 'budget';
  else { issue = true; state.warm.set(cand.fn, now + keepAliveMs); }
  return { cand, issue, reason };
}
