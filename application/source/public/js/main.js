import { CONFIG } from './config.js';
import { CATEGORIES, BOOKS } from './data.js';
import * as store from './store.js';
import { callFn, getInvoice, validateCheckout } from './api.js';
import { createSink, isLocal, clearSessionDoc, drainOrphanedPending } from './sink.js';
import {
  startLogger, stopLogger, stopSampling, resumeFlushTimer, logEvent, flush, endLogger,
  resetHover, resetScroll, isTouchSeen, wheelStats, inputSummary, logLayout, tNow,
  pendingCount, setPageContextProvider, setOnUnload, setOnFnCall, safeRoute,
} from './logger.js';
import { codeFromUuid } from './lib/code.js';
import {
  PROTOCOL_VERSION, GRACE_DELAY_MS, taskDef, taskSubSteps, emptyTaskProgress,
  isModeratorSkipKey, createTaskController,
} from './lib/tasks.js';
import {
  evaluateDesktopGate, coarseUserAgent,
  generateRemoteParticipantId, generateInitialCredit,
} from './lib/gate.js';

const $ = s => document.querySelector(s);
const app = $('#app');
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const money = n => `${n} ج.م`;
const stars = r => '★'.repeat(Math.round(r)) + '☆'.repeat(5 - Math.round(r));

// هوية المشارك وحالة الإكمال: التصفح عن بُعد يولّد معرّفاً عشوائياً خالياً من التصادم؛ الكود اليدوي للباحث فقط (?researcher=1).
const PID_KEY = 'bs_pid', MANUAL_PID_KEY = 'bs_manual_pid', LAST_KEY = 'bs_last_sid';
const COMPLETED_KEY = 'bs_study_completed_v3';
const VALID_MANUAL_ID = /^[A-Z0-9_-]{1,16}$/;

const getPid = () => { try { return localStorage.getItem(PID_KEY); } catch { return null; } };
const getManualPid = () => { try { return localStorage.getItem(MANUAL_PID_KEY) || ''; } catch { return ''; } };
const getCompletedRecord = () => {
  try { return JSON.parse(localStorage.getItem(COMPLETED_KEY) || 'null'); } catch { return null; }
};
function ensurePid() {
  let p = getPid();
  if (!p) { p = crypto.randomUUID(); try { localStorage.setItem(PID_KEY, p); } catch { /* تصفح خاص */ } }
  return p;
}
const currentCode = () => {
  const m = getManualPid();
  if (m) return m;
  const p = getPid();
  return p ? codeFromUuid(p) : '';
};
function newParticipant() {
  try {
    localStorage.removeItem(PID_KEY);
    localStorage.removeItem(MANUAL_PID_KEY);
    localStorage.removeItem(LAST_KEY);
  } catch { /* تجاهل */ }
  store.clearSession();
  taskCtrl?.destroy();
  taskCtrl = null;
  session = null;
  curRoute = '';
  curRouteT = null;
  ending = false;
  clearTimeout(endRetryTimer);
  endRetryTimer = null;
}

let sink = null, session = null, taskCtrl = null;
let curRoute = '', curRouteT = null, ending = false, vpDismissed = false;
let endRetryTimer = null, consentResizeHandler = null;
const query = new URLSearchParams(location.search);
const R = CONFIG.researcher;
const bc = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('bs_active') : null;
if (bc) bc.onmessage = ev => { if (ev.data === 'who' && store.getSession()) bc.postMessage('active'); };
const otherTabActive = () => new Promise(res => { if (!bc) return res(false); let hit = false; const h = ev => { if (ev.data === 'active') hit = true; }; bc.addEventListener('message', h); bc.postMessage('who'); setTimeout(() => { bc.removeEventListener('message', h); res(hit); }, 350); });
const sha = async t => { try { const b = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t)); return [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join('').slice(0, 16); } catch { return 'nohash'; } };
if (query.get('nocheck') === '1') store.flag('nocheck', '1');
if (query.get('firebase') === '1') store.flag('firebase', '1');
if (query.get('pilot') === '1') store.flag('pilot', '1');
if (query.get('researcher') === '1') store.flag('researcher', '1');

function fnForPath(p) {
  if (p === '/') return 'fn-home';
  if (p === '/books') return 'fn-catalog';
  if (p === '/search') return 'fn-search';
  if (/^\/book\/[^/]+\/reviews$/.test(p)) return 'fn-reviews';
  if (p.startsWith('/book/')) return 'fn-book';
  if (p === '/cart') return 'fn-cart';
  if (p === '/checkout') return 'fn-checkout';
  if (p.startsWith('/order/')) return 'fn-invoice';
  return '';
}

function routeTemplate(p) {
  if (/^\/book\/[^/]+\/reviews$/.test(p)) return '/book/:id/reviews';
  if (p.startsWith('/book/')) return '/book/:id';
  if (p.startsWith('/order/')) return '/order/:id';
  return p || '/';
}

function toast(msg, ms = 1800) {
  const t = $('#toast'); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), ms);
}
function setWarn(msg) { const w = $('#warn'); w.hidden = !msg; w.textContent = msg || ''; }
function uploadStatus(ok) {
  if (isLocal()) {
    setWarn(ok ? '' : 'تعذر حفظ البيانات مؤقتاً — جارٍ إعادة المحاولة تلقائياً، يُرجى إبقاء الصفحة مفتوحة والتحقق من اتصالك بالإنترنت.');
  } else {
    setWarn(ok ? '' : 'تعذر رفع البيانات مؤقتاً. تأكد من اتصالك وأوقف مانع الإعلانات لهذه الصفحة.');
  }
  if (ok && !ending && store.getSession()?.endLogged && pendingCount() === 0) {
    setTimeout(() => { if (!ending && store.getSession()?.endLogged) endSession(); }, 0);
  }
}

function syncViewportBanner() {
  const banner = $('#vp-banner');
  if (!banner) return;
  const nocheck = store.flag('nocheck') === '1';
  if (nocheck || vpDismissed || ['/declined', '/done'].includes(location.pathname)) {
    banner.hidden = true;
    return;
  }
  const g = evaluateDesktopGate({ anyPointerFine: matchMedia('(any-pointer: fine)').matches, width: innerWidth });
  banner.hidden = g.status !== 'warn';
}

function browserFamily() {
  const u = navigator.userAgent;
  if (/Edg\//.test(u)) return 'edge'; if (/Firefox\//.test(u)) return 'firefox';
  if (/Chrome\//.test(u)) return 'chrome'; if (/Safari\//.test(u)) return 'safari'; return 'other';
}

const currentWalletBalance = () => {
  const s = store.getSession();
  return s ? (s.wallet_balance ?? s.initial_credit ?? 0) : 0;
};
const isWishlisted = id => !!(store.getSession()?.wishlist || []).includes(id);

function syncHeaderStats() {
  const cc = $('#cc'); if (cc) cc.textContent = store.cartCount();
  const wb = $('#wbal'); if (wb) wb.textContent = currentWalletBalance();
}

function checkoutFormProgress() {
  const form = $('#checkout-form');
  if (!form) return { filled: 0, total: 4, ratio: null };
  const fields = ['demo_name', 'demo_city', 'demo_pay', 'demo_confirm'];
  let filled = 0;
  for (const name of fields) {
    const els = [...form.querySelectorAll(`[data-field="${name}"]`)];
    if (!els.length) continue;
    const el = els[0];
    if (el.type === 'checkbox') { if (el.checked) filled++; }
    else if (el.type === 'radio') { if (els.some(r => r.checked)) filled++; }
    else if ((el.value || '').trim().length > 0) filled++;
  }
  return { filled, total: fields.length, ratio: Math.round((filled / fields.length) * 100) / 100 };
}

const selectedPayMethod = () => document.querySelector('#checkout-form input[name="demo_pay"]:checked')?.value === 'cod' ? 'cod' : 'wallet';

let lastConfirmDisabled = null;
function syncCheckoutButton() {
  const btn = $('#confirm');
  if (!btn) { lastConfirmDisabled = null; return; }
  const { filled, total: fieldCount } = checkoutFormProgress();
  const method = selectedPayMethod();
  const check = validateCheckout(method);
  const insufficientWallet = method === 'wallet' && !check.ok && check.reason === 'insufficient_balance';
  const nextDisabled = filled < fieldCount || !check.ok;
  const changed = lastConfirmDisabled !== null && lastConfirmDisabled !== nextDisabled;
  btn.disabled = nextDisabled;
  lastConfirmDisabled = nextDisabled;

  const warnEl = $('#co-wallet-warn');
  if (warnEl) warnEl.hidden = !insufficientWallet;
  const shortEl = $('#co-shortfall');
  if (shortEl) shortEl.textContent = money(check.shortfall);
  const sumEl = $('#co-wallet-summary');
  if (sumEl) sumEl.classList.toggle('is-short', insufficientWallet);
  const afterEl = $('#co-wallet-after');
  if (afterEl) {
    afterEl.innerHTML = method === 'cod'
      ? `الرصيد المتبقي بعد الطلب: <b>${money(check.balance)}</b> (بدون خصم — دفع عند الاستلام)`
      : insufficientWallet
        ? `ينقصك <b>${money(check.shortfall)}</b> لإتمام الدفع بالمحفظة`
        : `الرصيد المتبقي بعد الطلب: <b>${money(Math.max(0, check.balance - check.total))}</b>`;
  }

  const statusEl = $('#co-status');
  if (statusEl) {
    statusEl.textContent = insufficientWallet
      ? `رصيد المحفظة غير كافٍ (${money(check.balance)} من ${money(check.total)}) — عدّل السلة أو اختر الدفع عند الاستلام`
      : `اكتمال النموذج التجريبي: ${filled} من ${fieldCount}`;
  }
  if (changed) logLayout('form_state');
}

setPageContextProvider(() => {
  const qEl = $('#sf input[name="q"]');
  const sl = qEl ? qEl.value.trim().length : 0;
  const sf = document.activeElement?.matches?.('[data-target="search-box"]') ? 1 : 0;
  const fr = location.pathname === '/checkout' ? checkoutFormProgress().ratio : null;
  return { cn: store.cartCount(), ct: store.cartTotal(), fr, sl, sf };
});

function emitPageExit(via, toFull = '') {
  if (!curRoute || ['/start', '/done', '/declined'].includes(curRoute.split('?')[0])) return;
  const prevPath = curRoute.split('?')[0];
  const toSafe = toFull ? safeRoute(toFull) : '';
  const toPath = toSafe ? toSafe.split('?')[0] : '';
  const dwell = curRouteT !== null ? Math.max(0, Math.round((tNow() - curRouteT) * 10) / 10) : null;
  logEvent('page_exit', {
    r: curRoute,
    fn: fnForPath(prevPath),
    extra: {
      to: toSafe,
      tpl: routeTemplate(prevPath),
      to_tpl: toPath ? routeTemplate(toPath) : '',
      dwell_ms: dwell,
      via,
    },
  });
}

setOnUnload(() => {
  resetHover('unload');
  emitPageExit('unload');
});

export function navigate(path, via = 'link', replace = false) {
  resetHover('nav');
  if (curRoute) emitPageExit(via, path);
  history[replace ? 'replaceState' : 'pushState']({}, '', path);
  return render(via, true);
}

/* ---------- القوالب والهوية البصرية ---------- */
const LOGO_SVG = `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M2 5.5A2.5 2.5 0 0 1 4.5 3H11v17H4.5A2.5 2.5 0 0 1 2 17.5V5.5Z" fill="#ECF3EF" stroke="currentColor" stroke-width="1.8"/>
  <path d="M22 5.5A2.5 2.5 0 0 0 19.5 3H13v17h6.5a2.5 2.5 0 0 0 2.5-2.5V5.5Z" fill="#FFFFFF" stroke="currentColor" stroke-width="1.8"/>
  <path d="M5.5 7.5h3M5.5 11h3M15.5 7.5h3M15.5 11h3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
</svg>`;

function header() {
  const bal = currentWalletBalance();
  return `<div class="ann-bar">شحن مجاني للطلبات فوق 500 ج.م • التوصيل خلال 2–4 أيام عمل • الدفع برصيد المحفظة متاح</div>
  <div class="hdr-wrap"><header class="hdr">
    <a class="logo" href="/" data-link data-target="logo" data-fn="fn-home">${LOGO_SVG}<span>مكتبة الورّاق</span></a>
    <nav>
      <a href="/" data-link data-target="nav-home" data-fn="fn-home">الرئيسية</a>
      <a href="/books" data-link data-target="nav-books" data-fn="fn-catalog">الكتب</a>
      <a href="/books?cat=${encodeURIComponent('روايات')}" data-link data-target="nav-novels" data-fn="fn-catalog">روايات</a>
      <a href="/books?cat=${encodeURIComponent('برمجة وتقنية')}" data-link data-target="nav-tech" data-fn="fn-catalog">تقنية</a>
    </nav>
    <form class="search" id="sf" autocomplete="off">
      <input name="q" placeholder="ابحث بعنوان الكتاب أو المؤلف أو القسم..." aria-label="بحث" data-target="search-box" data-fn="fn-search">
      <button type="submit" data-target="search-btn" data-fn="fn-search">بحث</button>
    </form>
    <div class="hdr-user">
      <span class="shopper-pill" title="حساب متسوق تجريبي مُفعّل تلقائياً">حساب تجريبي</span>
      <span class="wallet-pill" title="رصيد المحفظة التجريبي لهذا المتجر">محفظتك: <span id="wbal">${bal}</span> ج.م</span>
      <a class="cart" href="/cart" data-link data-target="cart-icon" data-fn="fn-cart">السلة (<span id="cc">${store.cartCount()}</span>)</a>
    </div>
  </header></div>`;
}

function footer() {
  return `<footer class="site-ftr">
    <div class="ftr-inner">
      <div>
        <div class="logo" style="margin-bottom:6px">${LOGO_SVG}<span>مكتبة الورّاق — Al-Warraq</span></div>
        <p class="muted" style="margin:0">متجر كتب عربي تجريبي للدراسة البحثية، يضم ${BOOKS.length} كتاباً مختاراً في الآداب والعلوم والتقنية.</p>
      </div>
      <div>
        <h3>تصفح سريع</h3>
        <div class="ftr-links">
          <a href="/books?cat=${encodeURIComponent('روايات')}" data-link data-target="ftr-cat-1" data-fn="fn-catalog">روايات عربية وعالمية</a>
          <a href="/books?cat=${encodeURIComponent('برمجة وتقنية')}" data-link data-target="ftr-cat-2" data-fn="fn-catalog">برمجة وتقنية</a>
          <a href="/books?cat=${encodeURIComponent('تاريخ وسيرة')}" data-link data-target="ftr-cat-3" data-fn="fn-catalog">تاريخ وسيرة</a>
          <a href="/books?cat=${encodeURIComponent('علوم')}" data-link data-target="ftr-cat-4" data-fn="fn-catalog">علوم مبسطة</a>
        </div>
      </div>
      <div>
        <h3>ضمانات الورّاق</h3>
        <div class="ftr-badges">
          <div class="ftr-badge"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2 4 6v6c0 5 3.4 9.7 8 11 4.6-1.3 8-6 8-11V6l-8-4Z"/><path d="m9 12 2 2 4-4"/></svg><span>طبعات أصلية ومراجعة</span></div>
          <div class="ftr-badge"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="1" y="4" width="22" height="16" rx="2"/><path d="M1 10h22"/></svg><span>دفع تجريبي برصيد المحفظة</span></div>
          <div class="ftr-badge"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 7h11v10H3z"/><path d="M14 10h4l3 3v4h-7z"/><circle cx="7.5" cy="17.5" r="2"/><circle cx="17.5" cy="17.5" r="2"/></svg><span>شحن مجاني فوق 500 ج.م</span></div>
        </div>
      </div>
    </div>
    <div class="ftr-copy"><span>© 2026 مكتبة الورّاق — بيئة متجر تجريبي لدراسة أداء الويب</span><span>لا توجد معاملات مالية حقيقية</span></div>
  </footer>`;
}

const cover = (b, extraCls = '', eager = false) => `<div class="cover-wrap ${extraCls}" style="--hue:${b.hue}">
  <img class="cover-img" src="${esc(b.cover)}" width="300" height="400" alt="${esc(b.title)}" loading="${eager ? 'eager' : 'lazy'}" decoding="async">
  ${b.badge && !extraCls.includes('sm') ? `<span class="badge">${esc(b.badge)}</span>` : ''}
</div>`;

const card = (b, prefix = '', eager = false) => {
  const wished = isWishlisted(b.id);
  return `<div class="card-shell">
    <button type="button" class="wish-btn ${wished ? 'on' : ''}" data-wish="${b.id}" data-target="wish-${prefix}${b.id}" aria-pressed="${wished ? 'true' : 'false'}" title="حفظ في المفضلة المحلية">${wished ? '♥' : '♡'}</button>
    <a class="card" href="/book/${b.id}" data-link data-target="${prefix}${b.id}" data-fn="fn-book">
      ${cover(b, '', eager)}
      <div class="cat-tag">${esc(b.category)}</div>
      <div class="t">${esc(b.title)}</div>
      <div class="a">${esc(b.author)}</div>
      <div class="rating-line"><span class="stars">${stars(b.rating)}</span> <b>${b.rating}</b> <span class="muted">(${b.reviewCount})</span></div>
      <div class="price-line"><span class="p">${money(b.price)}</span>${b.oldPrice ? `<span class="old-p">${money(b.oldPrice)}</span>` : ''}</div>
    </a>
  </div>`;
};

const page = html => `${header()}<main>${html}</main>${footer()}`;

function ratingDistBars(b) {
  const r = b.rating || 4.5;
  // توزيع متسق مع متوسط التقييم يغطي 5★ حتى 1★
  const p5 = Math.max(42, Math.min(82, Math.round((r - 3.6) * 55 + 32)));
  const p4 = Math.max(12, Math.min(35, 86 - p5));
  const p3 = Math.max(3, Math.round((100 - p5 - p4) * 0.58));
  const p2 = Math.max(1, Math.round((100 - p5 - p4 - p3) * 0.6));
  const p1 = Math.max(0, 100 - p5 - p4 - p3 - p2);
  const rows = [[5, p5], [4, p4], [3, p3], [2, p2], [1, p1]];
  return `<div class="rating-dist">${rows.map(([st, pct]) => `
    <div class="rbar-row"><span>${st} ★</span><div class="rbar-track"><div class="rbar-fill" style="width:${pct}%"></div></div><span style="min-width:30px;text-align:left">${pct}%</span></div>`).join('')}</div>`;
}

function cartBody(d) {
  if (!d.cart.length) {
    return `<h1>سلة التسوق</h1><div class="panel"><p class="muted">سلتك فارغة حالياً. تصفح الكتب لاختيار ما يناسبك.</p><a class="btn" href="/books" data-link data-target="continue" data-fn="fn-catalog">تصفح الكتب</a></div>`;
  }
  const bal = currentWalletBalance();
  const insufficient = d.total > bal;
  const shortfall = Math.max(0, d.total - bal);
  const rem = Math.max(0, bal - d.total);
  const freeShip = d.total >= 500;
  return `<h1>سلة التسوق (${d.cart.reduce((a, c) => a + c.qty, 0)} منتج)</h1>
    <div class="cart-layout">
      <div class="panel" style="margin-top:0">${d.cart.map(c => `<div class="row">
        <div class="cart-item">
          ${cover(c.book, 'sm', true)}
          <div><b>${esc(c.book.title)}</b><div class="muted">${esc(c.book.author)} · ${money(c.book.price)}</div></div>
        </div>
        <div class="qty"><button data-act="dec" data-id="${c.id}" data-target="qty-dec-${c.id}" data-fn="fn-cart" aria-label="أنقص">−</button> <b>${c.qty}</b> <button data-act="inc" data-id="${c.id}" data-target="qty-inc-${c.id}" data-fn="fn-cart" aria-label="زِد">+</button></div>
        <div style="min-width:85px;text-align:left"><b>${money(c.book.price * c.qty)}</b></div>
        <button class="btn sec" data-act="remove" data-id="${c.id}" data-target="remove-${c.id}" data-fn="fn-cart">حذف</button>
      </div>`).join('')}</div>
      <div class="panel cart-summary" style="margin-top:0">
        <h2 style="margin:0 0 10px">ملخص الطلب</h2>
        <div class="sum-line"><span>المجموع الفرعي</span><b>${money(d.total)}</b></div>
        <div class="sum-line"><span>الشحن التجريبي</span><span>${freeShip ? 'مجاني ✓' : 'تجريبي 0 ج.م'}</span></div>
        <div class="sum-line total"><span>الإجمالي</span><span>${money(d.total)}</span></div>
        ${insufficient
          ? `<div class="wallet-rem is-short" id="cart-wallet-warn" role="alert"><span>رصيد المحفظة غير كافٍ (ينقصك <b>${money(shortfall)}</b>) — عدّل السلة أو اختر الدفع عند الاستلام عند إتمام الطلب</span></div>`
          : `<div class="wallet-rem"><span>الرصيد المتبقي بعد الطلب:</span><b>${money(rem)}</b></div>`}
        <div style="display:flex;flex-direction:column;gap:8px">
          <a class="btn" href="/checkout" data-link data-target="checkout-btn" data-fn="fn-checkout">إتمام الطلب</a>
          <a class="btn sec" href="/books" data-link data-target="continue" data-fn="fn-catalog">متابعة التسوق</a>
        </div>
      </div>
    </div>`;
}

/* ---------- الصفحات ---------- */
const pages = {
  async '/'() {
    const d = await callFn('fn-home');
    return page(`<div class="hero">
        <h1>مكتبة الورّاق — كتب عربية ومترجمة مختارة بعناية</h1>
        <p>اكتشف ${BOOKS.length} كتاباً في الرواية والتاريخ والعلوم والبرمجة وتطوير الذات مع مراجعات قرّاء موثّقة ورصيد محفظة تجريبي.</p>
        <div class="trust-strip"><span>✓ شحن مجاني فوق 500 ج.م</span><span>✓ رصيد محفظة جاهز: ${money(currentWalletBalance())}</span><span>✓ متجر تجريبي آمن للدراسة</span></div>
      </div>
      <div class="chips">${CATEGORIES.map((c, i) => `<a class="chip" href="/books?cat=${encodeURIComponent(c)}" data-link data-target="cat-${i + 1}" data-fn="fn-catalog">${c}</a>`).join('')}</div>
      <div class="sec-hdr"><h2>الأكثر مبيعاً</h2><a class="sec-more" href="/books?sort=rating" data-link data-target="more-best" data-fn="fn-catalog">عرض الكل ←</a></div>
      <div class="grid">${d.best.map((b, i) => card(b, 'best-', i < 4)).join('')}</div>
      <div class="sec-hdr"><h2>وصل حديثاً</h2><a class="sec-more" href="/books" data-link data-target="more-fresh" data-fn="fn-catalog">تصفح الكتالوج ←</a></div>
      <div class="grid">${d.fresh.map(b => card(b, 'fresh-', false)).join('')}</div>
      <div class="sec-hdr"><h2>الأعلى تقييماً</h2><a class="sec-more" href="/books?sort=rating" data-link data-target="more-top" data-fn="fn-catalog">المزيد ←</a></div>
      <div class="grid">${(d.topRated || d.best).map(b => card(b, 'top-', false)).join('')}</div>`);
  },
  async '/books'(q) {
    const cat = q.get('cat') || '', sort = q.get('sort') || '', pg = q.get('page') || '1';
    const d = await callFn('fn-catalog', { cat, sort, page: pg });
    const url = (o) => { const p = new URLSearchParams({ cat, sort, page: pg, ...o }); [...p].forEach(([k, v]) => !v && p.delete(k)); return '/books' + (p.toString() ? '?' + p : ''); };
    return page(`<div class="sec-hdr"><h1>${cat ? esc(cat) : 'جميع الكتب'} <span class="muted" style="font-size:.95rem">(${d.total} كتاباً)</span></h1></div>
      <div class="chips"><a class="chip ${cat ? '' : 'on'}" href="${url({ cat: '', page: '' })}" data-link data-target="cat-all" data-fn="fn-catalog">الكل</a>
      ${CATEGORIES.map((c, i) => `<a class="chip ${cat === c ? 'on' : ''}" href="${url({ cat: c, page: '' })}" data-link data-target="cat-${i + 1}" data-fn="fn-catalog">${c}</a>`).join('')}
      <select class="sel" id="sort" data-target="sort" data-fn="fn-catalog" aria-label="ترتيب">
        ${[['', 'الترتيب الافتراضي'], ['price-asc', 'الأرخص أولاً'], ['price-desc', 'الأغلى أولاً'], ['rating', 'الأعلى تقييماً']].map(([v, l]) => `<option value="${v}" ${sort === v ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      <div class="grid">${d.items.map((b, i) => card(b, '', i < 4)).join('')}</div>
      <div class="pager">${d.page > 1 ? `<a class="btn sec" href="${url({ page: d.page - 1 })}" data-link data-target="page-prev" data-fn="fn-catalog">الصفحة السابقة</a>` : ''}
      ${d.page < d.pages ? `<a class="btn sec" href="${url({ page: d.page + 1 })}" data-link data-target="page-next" data-fn="fn-catalog">الصفحة التالية</a>` : ''}
      <span class="muted">صفحة ${d.page} من ${d.pages}</span></div>`);
  },
  async '/search'(q) {
    const d = await callFn('fn-search', { q: q.get('q') || '' });
    const hints = ['تاريخ', 'برمجة', 'علوم', 'سحابية', 'روايات'];
    return page(`<h1>نتائج البحث <span class="muted" style="font-size:.95rem">(${d.items.length} نتيجة)</span></h1>
      ${d.items.length
        ? `<div class="grid">${d.items.map((b, i) => card(b, '', i < 4)).join('')}</div>`
        : `<div class="panel"><p class="muted">لا توجد نتائج مطابقة. جرّب البحث عن موضوع شائع:</p>
            <div class="chips">${hints.map((h, i) => `<a class="chip" href="/search?q=${encodeURIComponent(h)}" data-link data-target="search-hint-${i + 1}" data-fn="fn-search">${h}</a>`).join('')}</div></div>`}`);
  },
  async book(id) {
    const d = await callFn('fn-book', { id });
    if (!d) return page('<p>الكتاب غير موجود.</p>');
    const b = d.book;
    const disc = b.oldPrice ? Math.round((1 - b.price / b.oldPrice) * 100) : 0;
    const revs = b.reviews || [];
    return page(`<nav class="crumbs" aria-label="مسار التنقل">
        <a href="/" data-link data-target="crumb-home" data-fn="fn-home">الرئيسية</a> <span>/</span>
        <a href="/books?cat=${encodeURIComponent(b.category)}" data-link data-target="crumb-cat" data-fn="fn-catalog">${esc(b.category)}</a> <span>/</span>
        <span>${esc(b.title)}</span>
      </nav>
      <div class="book">
      <div>${cover(b, 'lg', true)}</div>
      <div>
        <div class="book-meta"><span class="pill">${esc(b.category)}</span><span class="muted">${esc(b.publisher)} · طبعة ${b.year}</span></div>
        <h1>${esc(b.title)}</h1>
        <div class="muted" style="font-size:1rem;margin-bottom:6px">تأليف: <b>${esc(b.author)}</b></div>
        <div class="rating-line" style="font-size:1rem"><span class="stars">${stars(b.rating)}</span> <b>${b.rating}</b> <span class="muted">(${b.reviewCount} تقييماً)</span></div>
        <div class="price-line" style="padding-top:12px">
          <span class="p" style="font-size:1.45rem">${money(b.price)}</span>
          ${b.oldPrice ? `<span class="old-p">${money(b.oldPrice)}</span><span class="pill">خصم ${disc}%</span>` : ''}
        </div>
        <div class="stock-box">
          <span class="stock-ok">✓ ${esc(b.stock)}</span>
          <span class="muted">${esc(b.delivery)}</span>
        </div>
        <button class="btn" id="add" data-id="${b.id}" data-target="add-cart" data-fn="fn-cart">أضف إلى السلة</button>
        <div class="tabs"><a class="on" href="/book/${b.id}" data-link data-target="tab-details">نبذة عن الكتاب</a>
        <a href="/book/${b.id}/reviews" data-link data-target="tab-reviews" data-fn="fn-reviews">آراء القرّاء (${revs.length})</a></div>
        <p style="font-size:1.02rem;line-height:1.85">${esc(b.description)}</p>
        <div class="specs">
          <div><span>دار النشر</span><b>${esc(b.publisher)}</b></div>
          <div><span>عدد الصفحات</span><b>${b.pages} صفحة</b></div>
          <div><span>سنة الإصدار</span><b>${b.year}</b></div>
          <div><span>الرقم الدولي ISBN</span><b dir="ltr">${esc(b.isbn)}</b></div>
        </div>
      </div></div>
      <div class="rating-overview">
        <div>
          <h2 style="margin:0 0 6px">تقييمات القرّاء</h2>
          <div style="font-size:1.9rem;font-weight:800;line-height:1.1">${b.rating} <span class="stars" style="font-size:1.25rem">${stars(b.rating)}</span></div>
          <div class="muted" style="font-size:.86rem">مبني على ${b.reviewCount} تقييماً</div>
          ${ratingDistBars(b)}
          <p style="margin:12px 0 0"><a class="btn sec" href="/book/${b.id}/reviews" data-link data-target="all-reviews-btn" data-fn="fn-reviews">عرض كل آراء القرّاء</a></p>
        </div>
        <div>
          ${revs.map(r => `<div class="rev-card" style="margin:0 0 10px">
            <div class="rev-head">
              <div class="rev-user"><span class="avatar">${esc(r.name.trim()[0] || 'ق')}</span><div><b>${esc(r.name)}</b> <span class="verified">✓ قارئ موثّق</span></div></div>
              <span class="muted" style="font-size:.82rem">${esc(r.date || 'حديثاً')}</span>
            </div>
            <div class="stars" style="margin-bottom:3px">${stars(r.stars)}</div>
            <p style="margin:0;font-size:.94rem">${esc(r.text)}</p>
          </div>`).join('')}
        </div>
      </div>
      <h2>كتب مقترحة في نفس القسم</h2><div class="grid">${d.related.map(b2 => card(b2, 'rel-', false)).join('')}</div>`);
  },
  async reviews(id) {
    const d = await callFn('fn-reviews', { id });
    if (!d) return page('<p>الكتاب غير موجود.</p>');
    const b = d.book;
    return page(`<div class="panel" style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap">
        <div>
          <h1 style="margin:0 0 4px">آراء قرّاء «${esc(b.title)}»</h1>
          <div class="rating-line" style="font-size:1.05rem"><span class="stars">${stars(b.rating)}</span> <b>${b.rating} من 5</b> <span class="muted">(${b.reviewCount} تقييماً · عرض ${d.reviews.length} مراجعات مفصّلة)</span></div>
        </div>
        <a class="btn sec" href="/book/${b.id}" data-link data-target="back-book" data-fn="fn-book">العودة لصفحة الكتاب</a>
      </div>
      <div class="rating-overview">
        <div><h2 style="margin:0 0 6px">توزيع التقييمات</h2>${ratingDistBars(b)}</div>
        <div>${d.reviews.map(r => `<div class="rev-card" style="margin:0 0 10px">
          <div class="rev-head">
            <div class="rev-user"><span class="avatar">${esc(r.name.trim()[0] || 'ق')}</span><div><b>${esc(r.name)}</b> <span class="verified">✓ قارئ موثّق</span></div></div>
            <span class="muted" style="font-size:.85rem">${esc(r.date || 'حديثاً')}</span>
          </div>
          <div class="stars" style="margin-bottom:4px">${stars(r.stars)}</div>
          <p style="margin:0">${esc(r.text)}</p>
        </div>`).join('')}</div>
      </div>
      <p><a class="btn sec" href="/book/${b.id}" data-link data-target="back-book-bottom" data-fn="fn-book">العودة إلى الكتاب</a></p>`);
  },
  async '/cart'() {
    const d = await callFn('fn-cart', {});
    return page(cartBody(d));
  },
  async '/checkout'() {
    const d = await callFn('fn-checkout', {});
    if (!d.cart.length) return page('<h1>إتمام الطلب</h1><p class="muted">السلة فارغة.</p><a class="btn sec" href="/books" data-link data-target="continue" data-fn="fn-catalog">تصفح الكتب</a>');
    const bal = currentWalletBalance();
    const rem = Math.max(0, bal - d.total);
    const initialInsufficient = bal <= 0 || d.total > bal;
    const shortfall = Math.max(0, d.total - bal);
    return page(`<h1>إتمام الطلب التجريبي</h1>
      <p class="demo">حساب تجريبي مُسجَّل مسبقاً: البيانات أدناه افتراضية جاهزة للتأكيد بنقرة واحدة — لا دفع حقيقي ولا تُحفظ أي أسماء أو عناوين.</p>
      <div class="panel">
        ${d.cart.map(c => `<div class="row"><span>${esc(c.book.title)} × ${c.qty}</span><span>${money(c.book.price * c.qty)}</span></div>`).join('')}
        <div class="sum-line total"><span>الإجمالي المطلوب</span><span>${money(d.total)}</span></div>
        <div class="wallet-rem ${initialInsufficient ? 'is-short' : ''}" id="co-wallet-summary">
          <span>رصيد محفظتك الحالي: <b>${money(bal)}</b></span>
          <span id="co-wallet-after">${initialInsufficient ? `ينقصك <b>${money(shortfall)}</b> لإتمام الدفع بالمحفظة` : `الرصيد المتبقي بعد الطلب: <b>${money(rem)}</b>`}</span>
        </div>
      </div>
      <form id="checkout-form" class="panel" autocomplete="off">
        <div class="field-row"><label for="co-name">اسم مستلم تجريبي</label>
          <input type="text" id="co-name" value="مستخدم تجريبي" data-target="co-name" data-field="demo_name" data-req="1"></div>
        <div class="field-row"><label for="co-city">المدينة (تجريبي)</label>
          <select id="co-city" data-target="co-city" data-field="demo_city" data-req="1">
            <option value="">اختر مدينة...</option><option value="c1" selected>القاهرة</option><option value="c2">الإسكندرية</option><option value="c3">المنصورة</option></select></div>
        <div class="field-row"><label>طريقة الدفع التجريبية</label>
          <div class="radio-grp">
            <label><input type="radio" name="demo_pay" value="wallet" data-target="co-pay-wallet" data-field="demo_pay" data-req="1" checked> الدفع من رصيد المحفظة (${money(bal)})</label>
            <label><input type="radio" name="demo_pay" value="cod" data-target="co-pay-cod" data-field="demo_pay" data-req="1"> الدفع عند الاستلام (وهمي)</label>
          </div></div>
        <div class="wallet-warn" id="co-wallet-warn" role="alert" ${initialInsufficient ? '' : 'hidden'}>
          <span>رصيد المحفظة غير كافٍ — ينقصك <b id="co-shortfall">${money(shortfall)}</b> لإتمام الدفع بالمحفظة. يمكنك اختيار <b>الدفع عند الاستلام</b> أعلاه أو </span>
          <a href="/cart" data-link data-target="checkout-edit-cart" data-fn="fn-cart">تعديل السلة</a>
        </div>
        <div class="field-row"><label><input type="checkbox" id="co-confirm" data-target="co-confirm" data-field="demo_confirm" data-req="1" checked> أؤكد أن هذا طلب تجريبي غير حقيقي</label></div>
        <p class="muted" id="co-status">اكتمال النموذج التجريبي: 4 من 4</p>
        <button type="button" class="btn" id="confirm" data-target="confirm-order" data-fn="fn-invoice" ${initialInsufficient ? 'disabled' : ''}>تأكيد الطلب التجريبي</button>
      </form>`);
  },
  async order() {
    const o = getInvoice();
    if (!o) return page('<h1>الفاتورة</h1><p class="muted">لا توجد فاتورة.</p>');
    const rem = o.remainingBalance ?? currentWalletBalance();
    const totalLabel = o.payMethod === 'cod' ? 'الإجمالي المطلوب عند الاستلام (وهمي)' : 'الإجمالي المدفوع بالمحفظة التجريبية';
    return page(`<div class="panel"><h1>فاتورة تجريبية ${esc(o.no)}</h1>
      <p class="demo">✓ تم تأكيد الطلب التجريبي بنجاح (فاتورة وهمية بدون أي رسوم حقيقية).</p>
      ${o.items.map(c => `<div class="row"><span>${esc(c.book.title)} × ${c.qty}</span><span>${money(c.book.price * c.qty)}</span></div>`).join('')}
      <div class="sum-line total"><span>${totalLabel}</span><span>${money(o.total)}</span></div>
      <div class="wallet-rem"><span>الرصيد المتبقي في المحفظة:</span><b>${money(rem)}</b></div>
      <a class="btn sec" href="/" data-link data-target="home-link" data-fn="fn-home">العودة للرئيسية</a></div>`);
  },
  async '/start'() {
    const nocheck = store.flag('nocheck') === '1';
    const isResearcher = store.flag('researcher') === '1';
    const anyFine = matchMedia('(any-pointer: fine)').matches;
    const gate = nocheck ? { status: 'ok', reason: '' } : evaluateDesktopGate({ anyPointerFine: anyFine, width: innerWidth });
    syncViewportBanner();

    if (gate.status === 'block') {
      const msg = gate.reason === 'no_fine_pointer'
        ? 'تتطلب هذه الدراسة مؤشر فأرة أو لوحة لمس (Touchpad) ولا تدعم الهواتف أو الأجهزة اللوحية العاملة باللمس فقط.'
        : `نافذة المتصفح الحالية (${innerWidth} بكسل) أصغر من الحد الأدنى المطلوب (${CONFIG.minHardViewportW} بكسل).`;
      app.innerHTML = `<main id="desktop-blocker"><div class="blocker-card">
        <h1>يُرجى الفتح من حاسوب أو لابتوب</h1>
        <p>${msg}</p>
        <p class="muted">افتح رابط الدراسة على جهاز لابتوب أو حاسوب مكتبي، أو كبّر نافذة المتصفح إلى 768 بكسل على الأقل ثم أعد المحاولة.</p>
      </div></main>`;
      const onResize = () => {
        if (!$('#desktop-blocker')) { removeEventListener('resize', onResize); return; }
        const g2 = evaluateDesktopGate({ anyPointerFine: matchMedia('(any-pointer: fine)').matches, width: innerWidth });
        if (g2.status !== 'block') { removeEventListener('resize', onResize); render('init', true); }
      };
      addEventListener('resize', onResize);
      return;
    }

    const donePrev = !isResearcher ? getCompletedRecord() : null;
    if (donePrev) {
      app.innerHTML = `<main id="already-completed"><div class="legal-card">
        <div class="done-banner">
          <div><b>✓ شكراً لك — لقد أتممت هذه الدراسة مسبقاً على هذا المتصفح</b><div style="font-size:.88rem">نقدّر مشاركتك؛ يُسمح لكل مشارك بإتمام التجربة مرة واحدة للحفاظ على جودة البيانات البحثية.</div></div>
          ${donePrev.code ? `<div class="done-code" dir="ltr" id="pcode">${esc(donePrev.code)}</div>` : ''}
        </div>
        <p class="muted">يمكنك إغلاق هذه الصفحة بأمان الآن.${R.email ? ` للاستفسار راسل الباحث: <b dir="ltr">${esc(R.email)}</b>.` : ''}</p>
      </div></main>`;
      return;
    }

    const prev = currentCode();
    app.innerHTML = `<main class="legal" id="consent"><div class="legal-card">
      <div id="consent-text">
        <h1>أهلاً بك في تجربة تصفح «مكتبة الورّاق»</h1>
        <p>تجربة تصفح قصيرة ضمن بحث جامعي عن أداء تطبيقات الويب (<b>3 إلى 5 دقائق فقط</b>). ستتصفح 5 مهام بسيطة كحساب متسوق تجريبي جاهز بدون تسجيل دخول، وتنتقل المهام تلقائياً فور إتمام كل مهمة.</p>
        ${(R.name || R.institution || R.email) ? `<p class="muted">${[R.name ? `الباحث: <b>${esc(R.name)}</b>` : '', R.institution ? esc(R.institution) : '', R.email ? `للتواصل: <b dir="ltr">${esc(R.email)}</b>` : ''].filter(Boolean).join(' · ')}</p>` : ''}
        <h2>الخصوصية والبيانات المسجّلة</h2>
        <p>نسجّل حركة المؤشر والتمرير والضغطات والصفحات المزارة وتوقيتها فقط بشكل مجهول تماماً بلا أي معلومات شخصية، وتُحفظ البيانات مجمّعة لأغراض البحث الأكاديمي فقط. <b>لا نجمع</b> اسمك أو بريدك أو عنوان IP أو أي نصوص تكتبها في البحث أو نموذج الإتمام التجريبي. ${esc(R.retention)}.</p>
        ${R.ethicsNote ? `<p>${esc(R.ethicsNote)}</p>` : ''}
      </div>

      <h2>1. ما جهاز التأشير الذي تستخدمه الآن؟ <span class="err">*</span></h2>
      <div class="device-grid" id="input-device-group">
        <label class="device-opt">
          <input type="radio" name="input_device" value="mouse">
          <span><strong>ماوس خارجي (External Mouse)</strong><small>فأرة سلكية أو لاسلكية متصلة بالجهاز</small></span>
        </label>
        <label class="device-opt">
          <input type="radio" name="input_device" value="touchpad">
          <span><strong>تاتش باد اللابتوب (Laptop Touchpad)</strong><small>لوحة اللمس المدمجة في اللابتوب</small></span>
        </label>
      </div>

      ${isResearcher ? `<div class="panel" id="participant-box">
        <div class="field-row">
          <label for="pid-input">معرّف المشارك للباحث فقط (مثل <span dir="ltr">P08</span>؛ يُترك فارغاً للتوليد التلقائي الآمن)</label>
          <input type="text" id="pid-input" dir="ltr" maxlength="16" placeholder="اختياري" autocomplete="off">
          <span class="err" id="pid-err" hidden>استخدم أحرفاً إنجليزية كبيرة أو أرقاماً أو - أو _ فقط (حتى 16 رمزاً).</span>
        </div>
        ${prev ? `<div id="who"><p>كود سابق على المتصفح: <b dir="ltr" id="prev-code">${esc(prev)}</b></p>
          <p><label><input type="radio" name="who" value="same" checked> نفس المشارك</label> &nbsp; <label><input type="radio" name="who" value="new"> مشارك جديد</label></p></div>` : ''}
        <button type="button" class="btn sec" id="new-participant-btn">مسح المعرّف السابق</button>
      </div>` : ''}

      <p><label><input type="checkbox" id="age"> أقرّ بأن عمري 18 سنة أو أكثر.</label></p>
      <p><label><input type="checkbox" id="agree"> قرأت التعليمات وأوافق على المشاركة في الدراسة التطوعية.</label></p>
      <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:14px">
        <button class="btn" id="go" disabled>ابدأ التجربة</button>
        <a class="btn sec" href="/declined" data-link>لا أرغب في المشاركة</a>
      </div>
    </div></main>`;

    const go = $('#go'), agree = $('#agree'), age = $('#age'), pidIn = $('#pid-input'), pidErr = $('#pid-err');
    const chosenDevice = () => document.querySelector('input[name="input_device"]:checked')?.value || '';
    const manualVal = () => (pidIn ? pidIn.value.trim().toUpperCase() : '');
    const manualValid = () => { const v = manualVal(); return !v || VALID_MANUAL_ID.test(v); };

    const refresh = () => {
      if (pidErr) pidErr.hidden = manualValid();
      const gNow = nocheck ? { status: 'ok' } : evaluateDesktopGate({ anyPointerFine: matchMedia('(any-pointer: fine)').matches, width: innerWidth });
      if (gNow.status === 'block') { render('resize', true); return; }
      go.disabled = !(chosenDevice() && agree.checked && age.checked && manualValid());
    };
    if (consentResizeHandler) removeEventListener('resize', consentResizeHandler);
    consentResizeHandler = () => {
      if (!$('#consent')) { removeEventListener('resize', consentResizeHandler); consentResizeHandler = null; return; }
      syncViewportBanner();
      refresh();
    };
    addEventListener('resize', consentResizeHandler);
    agree.addEventListener('change', refresh);
    age.addEventListener('change', refresh);
    document.querySelectorAll('input[name="input_device"]').forEach(r => r.addEventListener('change', refresh));
    if (pidIn) pidIn.addEventListener('input', refresh);
    $('#new-participant-btn')?.addEventListener('click', () => { newParticipant(); render('init', true); });
    refresh();

    go.addEventListener('click', () => {
      const devType = chosenDevice();
      if (!devType) { refresh(); return; }
      let manualId = '';
      if (isResearcher) {
        const m = manualVal();
        if (m) {
          if (!VALID_MANUAL_ID.test(m)) { refresh(); return; }
          newParticipant();
          try { localStorage.setItem(MANUAL_PID_KEY, m); } catch { /* تجاهل */ }
          manualId = m;
        } else {
          const w = document.querySelector('input[name="who"]:checked');
          if (prev && w && w.value === 'new') newParticipant();
          else if (prev && (!w || w.value === 'same') && getManualPid()) manualId = getManualPid();
        }
      } else {
        newParticipant();
        manualId = generateRemoteParticipantId();
        try { localStorage.setItem(MANUAL_PID_KEY, manualId); } catch { /* تجاهل */ }
      }
      startSession(nocheck, manualId, devType);
    });
  },
  async '/declined'() { syncViewportBanner(); app.innerHTML = '<main><div class="legal-card"><h1>شكراً لك</h1><p>لم يُسجَّل أي شيء. يمكنك إغلاق الصفحة الآن.</p></div></main>'; },
  async '/done'() {
    syncViewportBanner();
    let sid = (session && session.sid) || '';
    if (!sid) { try { sid = localStorage.getItem(LAST_KEY) || ''; } catch { /* تجاهل */ } }
    const code = currentCode() || getCompletedRecord()?.code || '';
    const isResearcher = store.flag('researcher') === '1';
    app.innerHTML = `<main class="legal"><div class="legal-card">
      <div class="done-banner">
        <div><b>✓ شكراً لمشاركتك — تم حفظ الجلسة بنجاح</b><div style="font-size:.88rem">تم رفع كافة بيانات الجلسة المجهولة وتأكيد استلامها.</div></div>
        ${code ? `<div class="done-code" dir="ltr" id="pcode">${esc(code)}</div>` : '<span id="pcode" hidden></span>'}
      </div>
      <h1>انتهت التجربة</h1>
      <p>هدف الدراسة هو تطوير نماذج ذكية تتوقع الخطوة التالية في تصفح المتاجر الإلكترونية من حركة المؤشر والتمرير، لتجهيز الدوال السحابية مسبقاً وتقليل زمن الانتظار عند النقر.</p>
      <p class="muted">تم حفظ البيانات بشكل مجهول تماماً دون أي معلومات شخصية.${sid ? ` كود الجلسة المرجعي: <b dir="ltr">${esc(sid.slice(0, 8))}</b>` : ''}</p>
      <p class="muted">يمكنك إغلاق هذه الصفحة بأمان الآن.${R.email ? ` للاستفسار يمكنك مراسلة الباحث: <b dir="ltr">${esc(R.email)}</b>.` : ''}</p>
      ${isResearcher ? '<hr><p class="muted">للباحث، بين المشاركين:</p><button class="btn sec" id="newp" data-target="new-participant">ابدأ مشاركاً جديداً</button> <button class="btn" id="again" data-target="new-session">جلسة جديدة</button>' : ''}
    </div></main>`;
  },
};

/* ---------- الجلسة والمهام ---------- */
async function startSession(nocheck, manualId = '', inputDevice = 'mouse') {
  if (await otherTabActive()) { setWarn('توجد جلسة أخرى مفتوحة في تبويب آخر. أغلق التبويب الآخر ثم أعد المحاولة.'); return; }
  setWarn('');
  const sid = crypto.randomUUID();
  const code = manualId || generateRemoteParticipantId() || codeFromUuid(ensurePid());
  const initialCredit = generateInitialCredit();
  try {
    localStorage.setItem(LAST_KEY, sid);
    localStorage.setItem(MANUAL_PID_KEY, code);
  } catch { /* تجاهل */ }

  // المهام 1 و2 و3 تدور عشوائياً، و4 و5 بالترتيب الثابت بعدها.
  const k = Math.floor(Math.random() * 3);
  const order = [0, 1, 2].map(i => ((i + k) % 3) + 1).concat([4, 5]);
  const consentHash = await sha(($('#consent-text')?.innerText || '') + '|' + CONFIG.consentVersion);
  const finePtr = matchMedia('(any-pointer: fine)').matches;
  const platform = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || '';
  const uaCoarse = coarseUserAgent(navigator.userAgent, platform);
  const protocolVersion = CONFIG.protocolVersion || PROTOCOL_VERSION;
  const studyVersion = CONFIG.studyVersion || 'v3_remote_realistic';

  const device = {
    input: nocheck ? 'override' : (finePtr ? 'mouse' : 'coarse'),
    inputDevice,
    wheel: 'declared',
    pointerType: finePtr ? 'mouse' : 'coarse',
    userAgentCoarse: uaCoarse,
    vw: innerWidth, vh: innerHeight, dpr: devicePixelRatio,
    browser: browserFamily(),
    platform,
    consentHash,
    pilot: store.flag('pilot') === '1' ? 1 : 0,
  };
  ending = false;
  clearTimeout(endRetryTimer);
  endRetryTimer = null;
  session = {
    sid, participant: code, study_version: studyVersion, protocol_version: protocolVersion,
    input_device: inputDevice, initial_credit: initialCredit, wallet_balance: initialCredit,
    startEpoch: Date.now(), order, taskIdx: 0, cart: [], cartTotal: 0, wishlist: [], seq: 0,
    lastRoute: '', taskProgress: emptyTaskProgress(), pendingAdvance: false, endLogged: false,
  };
  try {
    sink = sink || await createSink();
    await sink.createSession(sid, {
      participant: code, study_version: studyVersion, protocol_version: protocolVersion,
      input_device: inputDevice, initial_credit: initialCredit,
      device: { ...device, startEpoch: session.startEpoch },
      consent: CONFIG.consentVersion, appVersion: CONFIG.appVersion, taskOrder: order,
    });
  } catch { uploadStatus(false); session = null; return; }
  store.setSession(session);
  await startLogger(session, sink, uploadStatus);
  uploadStatus(true);
  logEvent('session_start', {
    extra: {
      cfg: {
        appVersion: CONFIG.appVersion, consentVersion: CONFIG.consentVersion, consentHash,
        protocol_version: protocolVersion, study_version: studyVersion, initial_credit: initialCredit,
        mode: CONFIG.mode, sampleMs: CONFIG.sampleMs, idleSampleMs: CONFIG.idleSampleMs,
        maxChunkBytes: CONFIG.maxChunkBytes, horizonMs: CONFIG.horizonMs,
        keepAliveMs: CONFIG.keepAliveMs, coldStartMs: CONFIG.coldStartMs,
        predictor: CONFIG.predictor, graceDelayMs: GRACE_DELAY_MS,
      },
      startEpoch: session.startEpoch,
    },
  });
  const firstDef = taskDef(order[0]);
  logEvent('task_start', { extra: { task: order[0], task_index: 0, task_id: firstDef ? firstDef.id : `T${order[0]}` } });
  initTaskController(session);
  curRoute = '';
  curRouteT = null;
  navigate('/', 'init');
}

function initTaskController(s) {
  taskCtrl?.destroy();
  taskCtrl = null;
  if (!s) return;
  if (s.endLogged) { setTimeout(() => endSession(), 0); return; }
  let startIdx = s.taskIdx || 0;
  let startProg = s.taskProgress || emptyTaskProgress();
  if (s.pendingAdvance) {
    if (startIdx + 1 >= s.order.length) {
      store.update(x => { x.pendingAdvance = false; });
      setTimeout(() => endSession(), 0);
      return;
    }
    startIdx++;
    startProg = emptyTaskProgress();
    const nextNum = s.order[startIdx];
    const nextDef = taskDef(nextNum);
    store.update(x => { x.taskIdx = startIdx; x.taskProgress = startProg; x.pendingAdvance = false; });
    logEvent('task_start', { extra: { task: nextNum, task_index: startIdx, task_id: nextDef ? nextDef.id : `T${nextNum}` } });
  }
  taskCtrl = createTaskController({
    order: s.order,
    taskIdx: startIdx,
    progress: startProg,
    graceMs: GRACE_DELAY_MS,
    onTaskEnd(extra) {
      store.update(x => { x.pendingAdvance = true; });
      logEvent('task_end', { extra: { ...extra, cart: store.cartCount(), touch: isTouchSeen() } });
    },
    onTaskStart(extra) {
      store.update(x => { x.taskIdx = extra.task_index; x.taskProgress = emptyTaskProgress(); x.pendingAdvance = false; });
      logEvent('task_start', { extra });
      renderTaskbar();
      logLayout('task_change');
    },
    onFinish() {
      store.update(x => { x.pendingAdvance = false; });
      endSession();
    },
    onStateChange(st) {
      store.update(x => { x.taskIdx = st.taskIdx; x.taskProgress = st.progress; });
      renderTaskbar();
    },
  });
}

setOnFnCall(ev => {
  taskCtrl?.onFnCall(ev);
});

function renderTaskbar() {
  const bar = $('#taskbar');
  const s = store.getSession();
  if (!s || ['/start', '/done', '/declined'].includes(location.pathname)) {
    bar.hidden = true;
    bar.className = 'taskbar';
    return;
  }
  bar.hidden = false;
  const st = taskCtrl?.getState();
  const total = st ? st.order.length : s.order.length;
  const idx = st ? st.taskIdx : (s.taskIdx || 0);
  const doneSteps = st?.finished ? total : idx + (st?.bannerState ? 1 : 0);
  const pct = Math.min(100, Math.round((doneSteps / total) * 100));
  const progHtml = `<div class="tb-prog"><div class="tb-prog-fill" style="width:${pct}%"></div></div>`;

  if (st?.bannerState) {
    const b = st.bannerState;
    const isSkip = b.kind === 'skip';
    bar.className = isSkip ? 'taskbar taskbar-skip' : 'taskbar taskbar-done';
    const msg = b.final
      ? `<b>${isSkip ? '⏭ تم تخطي المهمة الأخيرة' : '✓ أحسنت! انتهت جميع المهام'}</b> — جارٍ تأكيد حفظ البيانات وإنهاء الجلسة...`
      : `<b>${isSkip ? `⏭ تم تخطي المهمة ${b.taskIndex + 1} من ${total}` : `✓ أحسنت! أتممت المهمة ${b.taskIndex + 1} من ${total}`}</b> — الانتقال للمهمة التالية...`;
    bar.innerHTML = `<div class="tt">${msg}</div>${progHtml}`;
    return;
  }
  if (st?.finished) {
    bar.className = 'taskbar taskbar-done';
    bar.innerHTML = `<div class="tt"><b>✓ انتهت جميع المهام</b> — جارٍ تأكيد حفظ البيانات...</div>${progHtml}`;
    return;
  }
  const num = st ? st.taskNum : s.order[idx];
  const def = taskDef(num);
  const prog = st ? st.progress : (s.taskProgress || emptyTaskProgress());
  const steps = taskSubSteps(num, prog);
  const stepsHtml = steps.length
    ? `<div class="tb-steps">${steps.map(x => `<span class="tb-step ${x.done ? 'ok' : ''}">${x.done ? '✓' : '○'} ${x.label}</span>`).join('<span class="tb-sep">·</span>')}</div>`
    : '';
  bar.className = 'taskbar';
  bar.innerHTML = `<div class="tt"><b>المهمة ${idx + 1} من ${total}:</b> ${def ? def.text : ''}</div>${stepsHtml}${progHtml}`;
}

async function endSession() {
  if (ending) return;
  const s = store.getSession(); if (!s) return;
  ending = true;
  taskCtrl?.destroy();
  taskCtrl = null;
  if (!s.endLogged) {
    resetHover('session_end');
    emitPageExit('session_end');
    logEvent('session_end', { extra: { tasks: s.order.length, free: 0, ...wheelStats(), ...inputSummary() } });
    store.update(x => { x.endLogged = true; });
  }
  session = s;
  stopSampling();
  const flushed = await flush();
  if (!flushed || pendingCount() > 0) {
    uploadStatus(false);
    resumeFlushTimer();
    ending = false;
    clearTimeout(endRetryTimer);
    endRetryTimer = setTimeout(() => { if (store.getSession()?.endLogged) endSession(); }, CONFIG.flushMs);
    return;
  }
  clearTimeout(endRetryTimer);
  endRetryTimer = null;
  stopLogger();
  endLogger();
  clearSessionDoc(s.sid);
  try { localStorage.setItem(COMPLETED_KEY, JSON.stringify({ code: s.participant || '', at: Date.now() })); } catch { /* تجاهل */ }
  store.clearSession();
  curRoute = '';
  curRouteT = null;
  ending = false;
  navigate('/done', 'session_end');
}

/* ---------- المسارات ---------- */
async function render(via = 'init', exitAlreadyEmitted = false) {
  const path = location.pathname, q = new URLSearchParams(location.search);
  const full = safeRoute(path + location.search);
  const s = store.getSession();
  if (!s && !['/start', '/declined', '/done'].includes(path)) return navigate('/start', 'guard', true);
  if (s && (path === '/start' || path === '/done')) return navigate('/', 'guard', true);

  if (!exitAlreadyEmitted) {
    resetHover('nav');
    if (curRoute) emitPageExit(via, full);
  }
  const fromRoute = curRoute || s?.lastRoute || '';
  const fromPath = fromRoute ? fromRoute.split('?')[0] : '';

  const t0 = performance.now();
  let handler = pages[path]; let arg = q;
  let m;
  if ((m = path.match(/^\/book\/([^/]+)\/reviews$/))) { handler = pages.reviews; arg = m[1]; }
  else if ((m = path.match(/^\/book\/([^/]+)$/))) { handler = pages.book; arg = m[1]; }
  else if (path.startsWith('/order/')) handler = pages.order;
  if (!handler) { app.innerHTML = '<main><h1>الصفحة غير موجودة</h1></main>'; return; }
  const html = await handler(arg);
  if (typeof html === 'string') app.innerHTML = html;
  scrollTo(0, 0);
  resetScroll();
  syncViewportBanner();
  syncHeaderStats();
  renderTaskbar();
  if (path === '/checkout') { lastConfirmDisabled = null; syncCheckoutButton(); }

  if (s && !['/start', '/declined', '/done'].includes(path)) {
    logEvent('pageview', {
      r: full,
      fn: fnForPath(path),
      extra: {
        from: fromRoute,
        from_tpl: fromPath ? routeTemplate(fromPath) : '',
        tpl: routeTemplate(path),
        ms: Math.round((performance.now() - t0) * 10) / 10,
        via,
        cart_n: store.cartCount(),
      },
    });
    logLayout('pageview');
    if (path === '/checkout' && $('#confirm')?.disabled) logLayout('form_state');
    curRoute = full;
    curRouteT = tNow();
    store.update(x => { x.lastRoute = full; });
  } else {
    curRoute = full;
    curRouteT = null;
  }
}

document.addEventListener('click', async e => {
  if (e.target.id === 'vp-close') { vpDismissed = true; syncViewportBanner(); return; }
  const wishBtn = e.target.closest('[data-wish]');
  if (wishBtn) {
    const id = wishBtn.dataset.wish;
    let nowOn = false;
    store.update(s => {
      const list = new Set(s.wishlist || []);
      if (list.has(id)) list.delete(id); else { list.add(id); nowOn = true; }
      s.wishlist = [...list];
    });
    document.querySelectorAll(`[data-wish="${CSS.escape(id)}"]`).forEach(el => {
      el.classList.toggle('on', nowOn);
      el.setAttribute('aria-pressed', nowOn ? 'true' : 'false');
      el.textContent = nowOn ? '♥' : '♡';
    });
    toast(nowOn ? '♥ أُضيف للمفضلة' : 'أُزيل من المفضلة', 1500);
    return;
  }
  const a = e.target.closest('a[data-link]');
  if (a) { e.preventDefault(); navigate(a.getAttribute('href'), 'link'); return; }
  if (e.target.id === 'again') { session = null; store.clearSession(); taskCtrl?.destroy(); taskCtrl = null; curRoute = ''; curRouteT = null; navigate('/start', 'again'); return; }
  if (e.target.id === 'newp') {
    if (store.getSession()) return;
    if (!confirm('بدء مشارك جديد؟ سيُمسح كود المشارك الحالي على هذا المتصفح.')) return;
    newParticipant(); navigate('/start', 'newp'); return;
  }
  const addBtn = e.target.closest('#add');
  if (addBtn) {
    await callFn('fn-cart', { action: 'add', id: addBtn.dataset.id });
    syncHeaderStats();
    toast('✓ تمت الإضافة إلى السلة', 1800);
    return;
  }
  const act = e.target.closest('[data-act]');
  if (act) {
    const d = await callFn('fn-cart', { action: act.dataset.act, id: act.dataset.id });
    syncHeaderStats();
    const mainEl = app.querySelector('main');
    if (mainEl) mainEl.innerHTML = cartBody(d);
    logLayout('cart_update');
    return;
  }
  if (e.target.closest('#confirm')) {
    const btn = e.target.closest('#confirm');
    const payMethod = selectedPayMethod();
    const check = validateCheckout(payMethod);
    if (btn.disabled || !check.ok) { syncCheckoutButton(); return; }
    const res = await callFn('fn-invoice', { create: true, payMethod });
    if (!res || res.ok === false || !store.getSession()?.invoice?.no) { syncCheckoutButton(); return; }
    syncHeaderStats();
    navigate('/order/' + store.getSession().invoice.no, 'action');
  }
});
document.addEventListener('keydown', e => {
  if (!taskCtrl) return;
  if (isModeratorSkipKey(e, document.activeElement?.tagName)) {
    e.preventDefault();
    taskCtrl.skip();
  }
});
document.addEventListener('submit', e => {
  if (e.target.id === 'checkout-form') { e.preventDefault(); return; }
  if (e.target.id !== 'sf') return;
  e.preventDefault();
  const v = e.target.q.value.trim();
  logEvent('search', { fn: 'fn-search', extra: { len: v.length } });
  navigate('/search?q=' + encodeURIComponent(v), 'submit');
});
document.addEventListener('change', e => {
  if (e.target.closest?.('#checkout-form')) syncCheckoutButton();
  if (e.target.id !== 'sort') return;
  const p = new URLSearchParams(location.search); p.set('sort', e.target.value); p.delete('page');
  navigate('/books?' + p, 'sort');
});
document.addEventListener('input', e => {
  if (e.target.closest?.('#checkout-form')) syncCheckoutButton();
});
addEventListener('resize', syncViewportBanner);
addEventListener('popstate', () => render('popstate'));

(async function boot() {
  const s = store.getSession();
  if (isLocal()) {
    uploadStatus(true);
    drainOrphanedPending(s ? s.sid : '').catch(() => {});
  }
  if (s) {
    try { sink = await createSink(); await startLogger(s, sink, uploadStatus); initTaskController(s); logEvent('session_resume'); }
    catch { uploadStatus(false); }
  }
  render('init');
})();
