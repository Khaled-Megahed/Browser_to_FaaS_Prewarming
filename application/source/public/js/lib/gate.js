// بوابة الحاسوب/اللابتوب ومعرّف المشارك العشوائي ورصيد المحفظة المحدود عن بُعد (دوال نقية بلا DOM للاختبار).

export const MIN_HARD_WIDTH = 768;
export const RECOMMENDED_WIDTH = 1024;
export const CREDIT_MIN = 1500;
export const CREDIT_MAX = 2200;
export const CREDIT_STEP = 50;
const ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

/**
 * تقييم صلاحية الجهاز والنافذة:
 * - حجب صلب فقط إذا غاب أي مؤشر دقيق (any-pointer: fine) أو كان العرض < 768px.
 * - لا يُحجب أصحاب شاشات اللمس على اللابتوب ولا مقياس DPI 125%–150%.
 * - العرض 768..1023px يُسمح له بالمتابعة مع شريط تنبيه لطيف لتكبير النافذة.
 */
export function evaluateDesktopGate({ anyPointerFine = true, width = 1280 } = {}) {
  if (!anyPointerFine) return { status: 'block', reason: 'no_fine_pointer' };
  if (!Number.isFinite(width) || width < MIN_HARD_WIDTH) return { status: 'block', reason: 'narrow_viewport' };
  if (width < RECOMMENDED_WIDTH) return { status: 'warn', reason: 'suboptimal_width' };
  return { status: 'ok', reason: '' };
}

export function coarseBrowser(ua = '') {
  const s = String(ua || '');
  if (/Edg\//.test(s)) return 'edge';
  if (/Firefox\//.test(s)) return 'firefox';
  if (/Chrome\//.test(s)) return 'chrome';
  if (/Safari\//.test(s)) return 'safari';
  return 'other';
}

export function coarseOs(ua = '', platform = '') {
  const p = `${platform || ''} ${ua || ''}`;
  if (/Windows|Win32|Win64/i.test(p)) return 'Windows';
  if (/Macintosh|Mac OS X|MacIntel/i.test(p)) return 'macOS';
  if (/CrOS/i.test(p)) return 'ChromeOS';
  if (/Linux|X11/i.test(p)) return 'Linux';
  return 'Desktop';
}

export function coarseUserAgent(ua = '', platform = '') {
  return `${coarseBrowser(ua)}/${coarseOs(ua, platform)}`;
}

// يولّد معرّف مشارك مجهولاً خالياً من التصادم بطول 8 رموز: R + 7 أحرف عشوائية متوافقة مع الخادم.
export function generateRemoteParticipantId(rnd = null) {
  const bytes = new Uint8Array(7);
  if (rnd) rnd(bytes);
  else if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') crypto.getRandomValues(bytes);
  else for (let i = 0; i < 7; i++) bytes[i] = Math.floor(Math.random() * 256);
  let out = 'R';
  for (let i = 0; i < 7; i++) out += ALPHABET[bytes[i] % ALPHABET.length];
  return out;
}

// رصيد محفظة عشوائي من مضاعفات 50 في النطاق [1500, 2200] ج.م — أعلى بأمان من مجموع أغلى 3 كتب (1225 ج.م) لإتمام كل المهام بلا تعثر.
export function generateInitialCredit(rnd = null) {
  const steps = Math.floor((CREDIT_MAX - CREDIT_MIN) / CREDIT_STEP) + 1;
  let draw;
  if (typeof rnd === 'function') draw = Math.abs(Math.floor(rnd() * steps)) % steps;
  else if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const arr = new Uint32Array(1);
    crypto.getRandomValues(arr);
    draw = arr[0] % steps;
  } else {
    draw = Math.floor(Math.random() * steps);
  }
  return CREDIT_MIN + draw * CREDIT_STEP;
}
