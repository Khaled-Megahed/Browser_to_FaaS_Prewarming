// تحديث حالة الـ hover الحية هندسياً أثناء التمرير بالعجلة دون انتظار تحريك المؤشر.
import { rectDistance } from './predictor.js';

export function syncScrollHover(hover, targets, x, y, nowMs, { onLeave = () => {}, onEnter = () => {} } = {}) {
  const hit = targets.find(t => rectDistance(t, x, y) === 0) || null;
  const nextId = hit ? hit.id : '';
  const nextFn = hit ? (hit.fn || '') : '';
  if (nextId === hover.id) return false;
  if (hover.id) onLeave('scroll');
  if (nextId) {
    hover.id = nextId;
    hover.fn = nextFn;
    hover.start = nowMs;
    onEnter(nextId, nextFn);
  }
  return true;
}
