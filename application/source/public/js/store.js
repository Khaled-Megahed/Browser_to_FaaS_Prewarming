// حالة الجلسة في sessionStorage: تنتهي بإغلاق التبويب، فكل جلسة جديدة تبدأ نظيفة.
const K = 'bs_session';
export const getSession = () => { try { return JSON.parse(sessionStorage.getItem(K) || 'null'); } catch { return null; } };
export const setSession = s => { try { sessionStorage.setItem(K, JSON.stringify(s)); } catch { /* تجاهل */ } };
export const clearSession = () => { try { sessionStorage.removeItem(K); } catch { /* تجاهل */ } };
export function update(fn) { const s = getSession(); if (!s) return null; fn(s); setSession(s); return s; }
export const flag = (k, v) => {
  try {
    if (v === undefined) return sessionStorage.getItem('bs_flag_' + k);
    sessionStorage.setItem('bs_flag_' + k, v);
  } catch {
    return v === undefined ? null : undefined;
  }
};
export const cartCount = () => (getSession()?.cart || []).reduce((a, c) => a + c.qty, 0);
export const cartTotal = () => getSession()?.cartTotal || 0;
