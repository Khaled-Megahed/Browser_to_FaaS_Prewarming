// طبقة الدوال. في الوضع الظلي (shadow) تُنفَّذ محلياً، وفي الوضع الحي (live) تُرسَل إلى Knative.
// هذه هي النقطة الوحيدة التي تتغير عند تفعيل الوضع الحي.
import { CONFIG } from './config.js';
import { BOOKS, byId, reviewsFor } from './data.js';
import * as store from './store.js';

const PER_PAGE = 12;

// تطبيع العربية للبحث: إزالة التشكيل والتطويل وتوحيد الهمزات والتاء المربوطة والألف المقصورة.
export function normalizeArabic(str = '') {
  return String(str || '')
    .replace(/[\u064B-\u065F\u0670\u0640]/g, '')
    .replace(/[أإآٱ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

const INDEXED = BOOKS.map(b => ({
  book: b,
  hay: normalizeArabic(`${b.title} ${b.author} ${b.category} ${b.publisher} ${b.description}`),
}));

export function validateCheckout(payMethod = 'wallet') {
  const cur = store.getSession();
  const cart = (cur?.cart || []).map(c => ({ ...c, book: byId(c.id) })).filter(c => c.book && c.qty > 0);
  const total = cart.reduce((a, c) => a + c.qty * c.book.price, 0);
  const balance = Math.max(0, Number(cur?.wallet_balance ?? cur?.initial_credit ?? 0) || 0);
  const method = payMethod === 'cod' ? 'cod' : 'wallet';
  if (!cart.length || total <= 0) {
    return { ok: false, reason: 'empty_cart', method, total, balance, shortfall: 0 };
  }
  if (method === 'wallet' && (balance <= 0 || balance < total)) {
    return { ok: false, reason: 'insufficient_balance', method, total, balance, shortfall: Math.max(0, total - balance) };
  }
  return { ok: true, reason: '', method, total, balance, shortfall: 0 };
}

const local = {
  'fn-home': () => ({
    best: [...BOOKS].sort((a, b) => b.reviewCount - a.reviewCount || b.rating - a.rating).slice(0, 8),
    fresh: BOOKS.filter(b => b.year >= 2023).slice(-8).reverse(),
    topRated: [...BOOKS].sort((a, b) => b.rating - a.rating || b.reviewCount - a.reviewCount).slice(0, 8),
  }),
  'fn-catalog': ({ cat, sort, page }) => {
    let list = BOOKS.filter(b => !cat || b.category === cat);
    if (sort === 'price-asc') list = [...list].sort((a, b) => a.price - b.price);
    if (sort === 'price-desc') list = [...list].sort((a, b) => b.price - a.price);
    if (sort === 'rating') list = [...list].sort((a, b) => b.rating - a.rating);
    const p = Math.max(1, Number(page) || 1);
    return { total: list.length, page: p, pages: Math.ceil(list.length / PER_PAGE), items: list.slice((p - 1) * PER_PAGE, p * PER_PAGE) };
  },
  'fn-search': ({ q }) => {
    const raw = (q || '').trim();
    const norm = normalizeArabic(raw);
    return {
      q: raw,
      items: norm ? INDEXED.filter(x => x.hay.includes(norm)).map(x => x.book) : [],
    };
  },
  'fn-book': ({ id }) => { const b = byId(id); return b ? { book: b, related: BOOKS.filter(x => x.category === b.category && x.id !== id).slice(0, 4) } : null; },
  'fn-reviews': ({ id }) => { const b = byId(id); return b ? { book: b, reviews: reviewsFor(b) } : null; },
  'fn-cart': ({ action, id }) => {
    let total = 0;
    store.update(s => {
      s.cart = s.cart || [];
      const row = s.cart.find(c => c.id === id);
      if (action === 'add') row ? row.qty++ : s.cart.push({ id, qty: 1 });
      if (action === 'inc' && row) row.qty++;
      if (action === 'dec' && row) row.qty = Math.max(1, row.qty - 1);
      if (action === 'remove') s.cart = s.cart.filter(c => c.id !== id);
      total = s.cart.reduce((a, c) => a + c.qty * (byId(c.id)?.price || 0), 0);
      s.cartTotal = total;
    });
    const cart = (store.getSession()?.cart || []).map(c => ({ ...c, book: byId(c.id) }));
    return { cart, total: cart.reduce((a, c) => a + c.qty * c.book.price, 0) };
  },
  'fn-checkout': () => local['fn-cart']({}),
  'fn-invoice': ({ create, payMethod = 'wallet' } = {}) => {
    if (create) {
      const check = validateCheckout(payMethod);
      if (!check.ok) return { ok: false, error: check.reason, ...check };
      const o = local['fn-cart']({});
      const isWallet = check.method === 'wallet';
      const paidWithWallet = isWallet ? o.total : 0;
      const remainingBalance = isWallet ? Math.max(0, check.balance - o.total) : check.balance;
      const order = {
        ok: true,
        no: 'DEMO-' + String(1000 + Math.floor(Math.random() * 9000)),
        items: o.cart,
        total: o.total,
        payMethod: check.method,
        paidWithWallet,
        remainingBalance,
      };
      store.update(s => {
        s.invoice = order;
        s.wallet_balance = remainingBalance;
        s.cart = [];
        s.cartTotal = 0;
      });
      return order;
    }
    return store.getSession()?.invoice || null;
  },
};

let onCall = null;
let onPrewarm = null;
export const setOnCall = f => { onCall = f; };
export const setOnPrewarm = f => { onPrewarm = f; };

export const getInvoice = () => store.getSession()?.invoice || null;

export async function callFn(fn, params = {}) {
  if (fn === 'fn-invoice' && params?.create) {
    const check = validateCheckout(params.payMethod || 'wallet');
    if (!check.ok) return { ok: false, error: check.reason, ...check };
  }
  // كل نداء دالة يُنفَّذ أولاً (لتحديث السلة والرصيد قبل منطق المهام) ثم يُسجَّل fn_call بتوقيت رتيب.
  const t0 = performance.now();
  if (CONFIG.mode === 'live' && CONFIG.liveBase) {
    // الوضع الحي: ننادي دالة Knative فعلاً ونقيس زمن الاستجابة، والبيانات تأتي من الكتالوج المحلي.
    try { await fetch(CONFIG.liveBase.replace('{fn}', fn) + '/?' + new URLSearchParams({ ...params, fn })); } catch { /* تجاهل */ }
    const res = local[fn](params);
    onCall?.(fn, Math.round((performance.now() - t0) * 10) / 10, 'live', params, t0);
    return res;
  }
  const res = local[fn](params);
  onCall?.(fn, null, 'shadow', params, t0);
  return res;
}

export function prewarm(fn) {
  if (CONFIG.mode !== 'live' || !CONFIG.liveBase) return false;
  const t0 = performance.now();
  fetch(CONFIG.liveBase.replace('{fn}', fn) + '/prewarm', { mode: 'cors', keepalive: true })
    .then(async r => {
      let meta = null;
      try { meta = await r.json(); } catch { /* تجاهل */ }
      onPrewarm?.(fn, Math.round((performance.now() - t0) * 10) / 10, meta, t0);
    })
    .catch(() => {});
  return true;
}
