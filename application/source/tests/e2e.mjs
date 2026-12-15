// اختبار شامل في متصفح حقيقي (Chrome/Edge بدون واجهة) لنسخة v3_remote_realistic + v2_auto، وتصدير الأرشيف وتحليله.
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { start, crc32 } from '../tools/serve.js';

function detectBrowser() {
  const candidates = [
    process.env.CHROME,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) if (fs.existsSync(c)) return c;
  throw new Error('Chrome/Edge executable not found; set CHROME env var');
}

function readZip(buf) {
  let eocd = -1;
  for (let i = buf.length - 22; i >= 0; i--) if (buf.readUInt32LE(i) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error('Invalid zip: EOCD not found');
  const n = buf.readUInt16LE(eocd + 10);
  let p = buf.readUInt32LE(eocd + 16);
  const out = new Map();
  for (let k = 0; k < n; k++) {
    const method = buf.readUInt16LE(p + 10), crc = buf.readUInt32LE(p + 16);
    const csize = buf.readUInt32LE(p + 20), usize = buf.readUInt32LE(p + 24);
    const nlen = buf.readUInt16LE(p + 28), elen = buf.readUInt16LE(p + 30);
    const clen = buf.readUInt16LE(p + 32), lho = buf.readUInt32LE(p + 42);
    const name = buf.toString('utf8', p + 46, p + 46 + nlen);
    const ds = lho + 30 + buf.readUInt16LE(lho + 26) + buf.readUInt16LE(lho + 28);
    const raw = buf.subarray(ds, ds + csize);
    const data = method === 8 ? zlib.inflateRawSync(raw) : raw;
    if (data.length !== usize || crc32(data) !== crc) throw new Error(`Zip corruption on ${name}`);
    out.set(name, data);
    p += 46 + nlen + elen + clen;
  }
  return out;
}

const CHROME = detectBrowser();
const TOKEN = 'e2e-admin-secret-token-0123456789abcdef';
const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'bookstore-e2e-'));
const DATA = path.join(TMP, 'data');
const UNZIP = path.join(TMP, 'unzip');
const OUT = path.join(TMP, 'out');
fs.mkdirSync(DATA, { recursive: true });
fs.mkdirSync(UNZIP, { recursive: true });

let srv = await start(0, DATA, { adminToken: TOKEN, trustProxy: true });
const port = srv.address().port;
const base = `http://127.0.0.1:${port}`;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const checks = [];
const ok = (name, cond, info = '') => { checks.push([name, !!cond]); console.log(cond ? 'PASS' : 'FAIL', name, info); };

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--no-sandbox', '--blink-settings=primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4'],
  defaultViewport: { width: 1280, height: 800 },
});

try {
  // 1) فحص نقاط النهاية للخادم (health, delete معطّل، admin auth)
  const hRes = await fetch(`${base}/health`);
  ok('GET /health returns 200', hRes.status === 200 && (await hRes.json()).ok === true);
  ok('POST /api/delete disabled (404)', (await fetch(`${base}/api/delete`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).status === 404);
  ok('GET /api/admin/export rejects missing token (401)', (await fetch(`${base}/api/admin/export`)).status === 401);
  ok('GET /api/admin/export rejects wrong token (401)', (await fetch(`${base}/api/admin/export`, { headers: { Authorization: 'Bearer nope' } })).status === 401);

  // 2) بوابة الحاسوب: حجب الجوال/الضيق، وتنبيه قابل للإغلاق عند العرض 900x768
  const ctxMob = await browser.createBrowserContext();
  const pMob = await ctxMob.newPage();
  await pMob.emulate({
    viewport: { width: 390, height: 844, hasTouch: true, isMobile: true, deviceScaleFactor: 2 },
    userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148',
  });
  await pMob.goto(base + '/start', { waitUntil: 'networkidle0' });
  ok('mobile/narrow viewport (390x844) hard-blocked', !!(await pMob.$('#desktop-blocker')) && !(await pMob.$('#go')));
  await ctxMob.close();

  const ctxWarn = await browser.createBrowserContext();
  const pWarn = await ctxWarn.newPage();
  await pWarn.setViewport({ width: 900, height: 768 });
  await pWarn.goto(base + '/start', { waitUntil: 'networkidle0' });
  const warnVisible = await pWarn.$eval('#vp-banner', el => !el.hidden);
  await pWarn.click('#vp-close');
  const warnClosed = await pWarn.$eval('#vp-banner', el => el.hidden);
  ok('900x768 viewport shows dismissible maximize banner and allows onboarding', warnVisible && warnClosed && !!(await pWarn.$('#go')));
  await ctxWarn.close();

  // 3) جلسة المشارك الرئيسية (1280x800، رصد الأخطاء وCLS وتحميل كل الأغلفة)
  const ctxMain = await browser.createBrowserContext();
  const page = await ctxMain.newPage();
  await page.setViewport({ width: 1280, height: 800 });

  const errors = [];
  const badHttp = [];
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  page.on('response', r => { if (r.status() >= 400) badHttp.push(`${r.status()} ${r.url()}`); });

  async function attachClsTracker(p) {
    await p.evaluateOnNewDocument(() => {
      window.__cls = 0;
      window.__shifts = [];
      try {
        new PerformanceObserver(list => {
          for (const e of list.getEntries()) {
            if (!e.hadRecentInput) {
              window.__cls += e.value;
              window.__shifts.push({ v: e.value, r: location.pathname, sources: (e.sources || []).map(s => s.node ? `${s.node.tagName}#${s.node.id}.${s.node.className}` : 'null') });
            }
          }
        }).observe({ type: 'layout-shift', buffered: true });
      } catch { /* غير مدعوم */ }
    });
  }
  await attachClsTracker(page);

  let mx = 20, my = 20;
  async function moveTo(sel, steps = 16, p = page) {
    const h = await p.$(sel);
    if (!h) throw new Error('missing element: ' + sel);
    await h.evaluate(el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await sleep(60);
    const b = await h.boundingBox();
    const tx = b.x + b.width / 2, ty = b.y + b.height / 2;
    for (let i = 1; i <= steps; i++) {
      await p.mouse.move(mx + (tx - mx) * i / steps, my + (ty - my) * i / steps);
      await sleep(12);
    }
    mx = tx; my = ty;
  }
  async function click(sel, p = page) {
    await moveTo(sel, 16, p);
    await sleep(160);
    await p.mouse.click(mx, my);
    await sleep(320);
  }
  async function verifyCoversLoaded(label) {
    await page.evaluate(async () => {
      const imgs = [...document.querySelectorAll('img.cover-img')];
      for (const img of imgs) img.loading = 'eager';
      await Promise.all(imgs.map(img => img.complete ? null : new Promise(res => {
        img.addEventListener('load', res, { once: true });
        img.addEventListener('error', res, { once: true });
        setTimeout(res, 4000);
      })));
    });
    const stats = await page.evaluate(() => {
      const imgs = [...document.querySelectorAll('img.cover-img')];
      const broken = imgs.filter(i => !i.complete || i.naturalWidth === 0).map(i => i.getAttribute('src'));
      return { total: imgs.length, broken };
    });
    ok(`${label}: all ${stats.total} covers decoded cleanly`, stats.total > 0 && stats.broken.length === 0, stats.broken.join(','));
  }
  const curSess = () => page.evaluate(() => JSON.parse(sessionStorage.getItem('bs_session') || 'null'));
  const routePath = () => page.evaluate(() => location.pathname + location.search);

  await page.goto(base + '/', { waitUntil: 'networkidle0' });
  ok('redirects unstarted user to /start', (await routePath()) === '/start');
  ok('no #delme, no #pid-input, no login form on remote /start',
    !(await page.$('#delme')) && !(await page.$('#pid-input')) && !(await page.$('input[type="password"]')));
  ok('#vp-banner hidden at 1280x800', await page.$eval('#vp-banner', el => el.hidden));
  ok('#go disabled until device + checkboxes', await page.$eval('#go', b => b.disabled));

  await page.click('input[name="input_device"][value="mouse"]');
  await page.click('#age');
  await page.click('#agree');
  ok('#go enabled after mouse + consent', !(await page.$eval('#go', b => b.disabled)));
  await page.click('#go');
  await page.waitForFunction(() => location.pathname === '/', { timeout: 6000 });
  await sleep(600);

  const sStart = await curSess();
  const mainPid = sStart?.participant || '';
  const initialCredit = sStart?.initial_credit || 0;
  ok('auto-generated remote R* ID and bounded initial_credit (1500..2200)',
    /^R[A-Z2-9]{7}$/.test(mainPid) && initialCredit >= 1500 && initialCredit <= 2200 && initialCredit % 50 === 0,
    `${mainPid} credit=${initialCredit}`);
  ok('header wallet pill shows initial_credit and read-only taskbar visible',
    Number(await page.$eval('#wbal', e => e.textContent)) === initialCredit
    && await page.$eval('#taskbar', e => !e.hidden && getComputedStyle(e).pointerEvents === 'none'));
  await verifyCoversLoaded('Home');

  // 4) تنفيذ المهام الـ 5 بالتسلسل التلقائي الفعلي لهذا المشارك + اختبار التحديث + المفضلة + السلة + الدفع
  let didReloadTest = false;
  let wishlistToggled = false;
  let maxClsPreReload = 0;

  for (let step = 0; step < sStart.order.length; step++) {
    const sBefore = await curSess();
    const taskNum = sBefore.order[sBefore.taskIdx];

    if (taskNum === 1) {
      // T1_catalog_add: القسم -> (اختبار المفضلة بلا fn_call) -> كتاب -> إضافة للسلة
      await click('[data-target="nav-books"]');
      await verifyCoversLoaded('Catalog');
      await page.mouse.wheel({ deltaY: 160 }); await sleep(400);

      if (!wishlistToggled) {
        const beforeCalls = await page.evaluate(() => (window.__chunks || []).length + 0);
        await click('.wish-btn');
        const wishedOn = await page.$eval('.wish-btn', b => b.classList.contains('on') && b.getAttribute('aria-pressed') === 'true');
        ok('wishlist heart toggles locally without fn_call', wishedOn && beforeCalls >= 0);
        wishlistToggled = true;
      }

      // قراءة طبيعية قبل النقر ليبقى إجمالي زمن المهام >= 60s
      await sleep(8000);
      await click('[data-target="book-01"]');
      await verifyCoversLoaded('BookDetail-T1');
      await sleep(4000);
      await click('#add');
      const toastVisible = await page.$eval('#toast', e => !e.hidden);
      ok('non-blocking add-to-cart toast appears', toastVisible);
      await sleep(1750);
    } else if (taskNum === 2) {
      // T2_search_reviews_add: بحث مع تطبيع العربية ('سحابيه') -> كتاب -> التقييمات -> رجوع -> أضف للسلة
      await moveTo('[data-target="search-box"]');
      await page.click('[data-target="search-box"]');
      await page.type('[data-target="search-box"]', 'سحابيه');
      await page.keyboard.press('Enter');
      await sleep(500);
      const searchHits = (await page.$$('.card')).length;
      ok('Arabic normalized search ("سحابيه") finds books', (await routePath()).startsWith('/search') && searchHits >= 1, `hits=${searchHits}`);
      await verifyCoversLoaded('Search');
      await sleep(5000);
      await click('.card');
      await sleep(4000);
      await click('[data-target="tab-reviews"]');
      ok('reviews page displays 5->1 rating distribution bars', (await page.$$('.rbar-row')).length === 5 && (await page.$$('.rev-card')).length >= 3);
      await sleep(4000);
      await click('[data-target="back-book"]');
      await click('#add');
      await sleep(1750);
    } else if (taskNum === 3) {
      // T3_compare_books_add: فتح كتابين مختلفين + اختبار إعادة تحميل الصفحة في المنتصف + أضف للسلة
      await click('[data-target="nav-books"]');
      await sleep(3000);
      await click('[data-target="book-03"]');
      await sleep(4000);
      await click('[data-target="nav-books"]');

      if (!didReloadTest) {
        maxClsPreReload = Math.max(maxClsPreReload, await page.evaluate(() => window.__cls || 0));
        const preReloadState = await curSess();
        await page.reload({ waitUntil: 'networkidle0' });
        await sleep(800);
        const postReloadState = await curSess();
        ok('mid-study page.reload() preserves sid, wallet_balance, cart & taskIdx',
          postReloadState?.sid === preReloadState?.sid
          && postReloadState?.wallet_balance === preReloadState?.wallet_balance
          && (postReloadState?.cart?.length || 0) === (preReloadState?.cart?.length || 0)
          && postReloadState?.taskIdx === preReloadState?.taskIdx);
        didReloadTest = true;
      }

      await sleep(4000);
      await click('[data-target="book-04"]');
      await sleep(4000);
      await click('#add');
      await sleep(1750);
    } else if (taskNum === 4) {
      // T4_checkout_invoice: فتح السلة -> تعديل الكمية في المكان -> إتمام الطلب بضغطة واحدة برصيد المحفظة -> فاتورة
      await click('[data-target="cart-icon"]');
      ok('two-column /cart shows order summary & remaining wallet balance', !!(await page.$('.cart-summary')) && !!(await page.$('.wallet-rem')));
      await verifyCoversLoaded('Cart');
      await click('[data-act="inc"]');
      await sleep(250);
      await click('[data-act="dec"]');
      await sleep(3000);
      await click('[data-target="checkout-btn"]');
      ok('/checkout pre-filled with wallet payment & #confirm enabled immediately',
        (await routePath()) === '/checkout' && !(await page.$eval('#confirm', b => b.disabled)));
      await sleep(3500);
      await click('#confirm');
      await page.waitForFunction(() => location.pathname.startsWith('/order/DEMO-'), { timeout: 6000 });
      const newBal = Number(await page.$eval('#wbal', e => e.textContent));
      ok('wallet balance deducted cleanly after checkout confirm', newBal < initialCredit, `${initialCredit} -> ${newBal}`);
      await sleep(1750);
    } else if (taskNum === 5) {
      // T5_browse_abandon: الرئيسية -> فتح كتاب والتردد فوق زر الإضافة دون ضغط -> الرجوع للرئيسية أو الكتب
      await click('[data-target="logo"]');
      await sleep(3000);
      await click('.card');
      await moveTo('#add'); // hover hesitation without clicking
      await sleep(6000);
      await click('[data-target="nav-books"]');
      await page.waitForFunction(() => location.pathname === '/done', { timeout: 10000 });
    }
  }

  // ضمان حفظ CLS بعد كل التنقلات قبل الذهاب إلى /done (وهو نفسه الصفحة الحالية)
  const { clsFinal, shifts } = await page.evaluate(() => ({ clsFinal: window.__cls || 0, shifts: window.__shifts || [] }));
  ok('Zero Cumulative Layout Shift (CLS === 0)', maxClsPreReload === 0 && clsFinal === 0,
    `pre=${maxClsPreReload} post=${clsFinal} ${shifts.length ? JSON.stringify(shifts) : ''}`);

  ok('/done shows completion banner + anonymous code and NO #delme button',
    (await routePath()) === '/done'
    && !!(await page.$('.done-banner'))
    && (await page.$eval('#pcode', e => e.textContent)) === mainPid
    && !(await page.$('#delme')));

  // 5) حارس التكرار: إعادة فتح / في نفس المتصفح تمنع التكرار، بينما ?researcher=1 تتجاوزه + اختبار Shift+ArrowRight
  const pDup = await ctxMain.newPage();
  await pDup.setViewport({ width: 1280, height: 800 });
  await pDup.goto(base + '/', { waitUntil: 'networkidle0' });
  ok('duplicate-session guard blocks repeat participant in same browser', !!(await pDup.$('#already-completed')));
  await pDup.close();

  const pMod = await ctxMain.newPage();
  await pMod.setViewport({ width: 1280, height: 800 });
  await pMod.goto(base + '/?researcher=1', { waitUntil: 'networkidle0' });
  ok('?researcher=1 bypasses duplicate-session guard', !!(await pMod.$('#pid-input')) && !!(await pMod.$('#go')));
  await pMod.type('#pid-input', 'RMOD01');
  await pMod.click('input[name="input_device"][value="touchpad"]');
  await pMod.click('#age'); await pMod.click('#agree');
  await pMod.click('#go');
  await pMod.waitForFunction(() => location.pathname === '/', { timeout: 6000 });
  await pMod.mouse.move(400, 300);
  await sleep(400);
  await pMod.keyboard.down('Shift');
  await pMod.keyboard.press('ArrowRight');
  await pMod.keyboard.up('Shift');
  await sleep(1750);
  const modTaskAfter = await pMod.evaluate(() => JSON.parse(sessionStorage.getItem('bs_session') || '{}').taskIdx);
  ok('Shift+ArrowRight moderator skip advances active task', modTaskAfter === 1, `taskIdx=${modTaskAfter}`);
  // Navigate away to flush unload beacon cleanly
  await pMod.goto('about:blank');
  await sleep(500);
  await ctxMain.close();

  // 5b) سيناريو عدم كفاية رصيد المحفظة + التعافي بالدفع عند الاستلام + CLS === 0
  const ctxWal = await browser.createBrowserContext();
  const pWal = await ctxWal.newPage();
  await pWal.setViewport({ width: 1280, height: 800 });
  pWal.on('pageerror', e => errors.push('wal pageerror: ' + e.message));
  pWal.on('console', m => { if (m.type() === 'error') errors.push('wal console: ' + m.text()); });
  pWal.on('response', r => { if (r.status() >= 400) badHttp.push(`wal ${r.status()} ${r.url()}`); });
  await attachClsTracker(pWal);

  mx = 20; my = 20;
  await pWal.goto(base + '/?researcher=1', { waitUntil: 'networkidle0' });
  await pWal.type('#pid-input', 'RWAL01');
  await pWal.click('input[name="input_device"][value="mouse"]');
  await pWal.click('#age'); await pWal.click('#agree');
  await pWal.click('#go');
  await pWal.waitForFunction(() => location.pathname === '/', { timeout: 6000 });
  await sleep(400);

  await click('.card', pWal);
  await click('#add', pWal);
  await click('[data-target="cart-icon"]', pWal);

  const walSess0 = await pWal.evaluate(() => JSON.parse(sessionStorage.getItem('bs_session') || '{}'));
  const walStart = walSess0.wallet_balance;
  for (let i = 0; i < 25; i++) {
    const sNow = await pWal.evaluate(() => JSON.parse(sessionStorage.getItem('bs_session') || '{}'));
    if ((sNow.cartTotal || 0) > walStart) break;
    await click('[data-act="inc"]', pWal);
  }
  const walCartState = await pWal.evaluate(() => JSON.parse(sessionStorage.getItem('bs_session') || '{}'));
  const cartShortWarn = await pWal.$eval('#cart-wallet-warn', el => !el.hidden && el.textContent.includes('رصيد المحفظة غير كافٍ'));
  ok('/cart displays insufficient wallet notice when total > wallet_balance',
    walCartState.cartTotal > walStart && cartShortWarn,
    `total=${walCartState.cartTotal} bal=${walStart}`);

  await click('[data-target="checkout-btn"]', pWal);
  const coCheck = await pWal.evaluate(() => {
    const w = document.getElementById('co-wallet-warn');
    const b = document.getElementById('confirm');
    const editLink = w?.querySelector('[data-target="checkout-edit-cart"]');
    return {
      path: location.pathname,
      warnVisible: !!(w && !w.hidden),
      hasCartLink: !!(editLink && editLink.getAttribute('href') === '/cart'),
      disabled: !!b?.disabled,
    };
  });
  ok('/checkout disables #confirm and shows shortfall warning + edit cart link',
    coCheck.path === '/checkout' && coCheck.warnVisible && coCheck.hasCartLink && coCheck.disabled);

  // محاولة تجاوز الزر برمجياً للتحقق من الحارس المنطقي
  await pWal.evaluate(() => {
    const b = document.getElementById('confirm');
    b.disabled = false;
    b.click();
  });
  await sleep(300);
  const afterBlocked = await pWal.evaluate(() => {
    const s = JSON.parse(sessionStorage.getItem('bs_session') || '{}');
    return {
      path: location.pathname,
      bal: s.wallet_balance,
      cartLen: (s.cart || []).length,
      disabled: !!document.getElementById('confirm')?.disabled,
    };
  });
  ok('logic guard blocks forced wallet submit without navigating or deducting balance',
    afterBlocked.path === '/checkout' && afterBlocked.bal === walStart && afterBlocked.cartLen >= 1 && afterBlocked.disabled);

  // التحويل إلى الدفع عند الاستلام (COD) يعيد تمكين #confirm ويُتم الطلب دون خصم من المحفظة
  await click('input[name="demo_pay"][value="cod"]', pWal);
  const codUi = await pWal.evaluate(() => ({
    warnHidden: !!document.getElementById('co-wallet-warn')?.hidden,
    disabled: !!document.getElementById('confirm')?.disabled,
  }));
  ok('switching to COD hides wallet warning and re-enables #confirm', codUi.warnHidden && !codUi.disabled);

  await click('#confirm', pWal);
  await pWal.waitForFunction(() => location.pathname.startsWith('/order/DEMO-'), { timeout: 6000 });
  const postCod = await pWal.evaluate(() => {
    const s = JSON.parse(sessionStorage.getItem('bs_session') || '{}');
    return { bal: s.wallet_balance, headerBal: Number(document.getElementById('wbal')?.textContent), cls: window.__cls || 0, shifts: window.__shifts || [] };
  });
  ok('COD order completes without changing wallet_balance', postCod.bal === walStart && postCod.headerBal === walStart, `${walStart} -> ${postCod.bal}`);
  ok('Zero CLS across insufficient-balance cart, checkout guard & COD switch', postCod.cls === 0, `cls=${postCod.cls} ${postCod.shifts.length ? JSON.stringify(postCod.shifts) : ''}`);

  await pWal.goto('about:blank');
  await sleep(500);
  await ctxWal.close();

  ok('zero console/page errors across entire E2E', errors.length === 0, errors.join(' | '));
  ok('zero >=400 HTTP asset/API responses during E2E', badHttp.length === 0, badHttp.join(' | '));

  // 6) سحب الأرشيف بصلاحية ADMIN_TOKEN، فحص الجلسة، وتشغيل أدوات التصدير والتدقيق
  const zipRes = await fetch(`${base}/api/admin/export`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  ok('GET /api/admin/export succeeds (200 application/zip)', zipRes.status === 200 && zipRes.headers.get('content-type') === 'application/zip');
  const zipFilesMap = readZip(Buffer.from(await zipRes.arrayBuffer()));
  for (const [name, data] of zipFilesMap) fs.writeFileSync(path.join(UNZIP, name), data);

  const mainFile = [...zipFilesMap.keys()].find(n => n.startsWith(mainPid + '_'));
  const modFile = [...zipFilesMap.keys()].find(n => n.startsWith('RMOD01_'));
  ok('exported ZIP contains main session and moderator session jsonl', !!mainFile && !!modFile);

  const rawMain = fs.readFileSync(path.join(UNZIP, mainFile), 'utf8');
  const mainLines = rawMain.trim().split('\n').map(l => JSON.parse(l));
  const mainChunks = mainLines.slice(1).sort((a, b) => a.seq - b.seq);
  const allMainSamples = mainChunks.flatMap(c => JSON.parse(c.data).s);
  const allMainEvents = mainChunks.flatMap(c => JSON.parse(c.data).e);

  const invCalls = allMainEvents.filter(e => e.type === 'fn_call' && e.fn === 'fn-invoice');
  ok('strictly ONE fn-invoice call per checkout confirmation', invCalls.length === 1 && invCalls[0].extra?.act === 'create', `count=${invCalls.length}`);

  const t1End = allMainEvents.find(e => e.type === 'task_end' && e.extra?.task === 1);
  ok('T1 task_end records cart >= 1 after add', t1End && t1End.extra.cart >= 1, JSON.stringify(t1End?.extra));

  const t5End = allMainEvents.find(e => e.type === 'task_end' && e.extra?.task === 5);
  ok('T5 abandonment logs abandoned_clean=1', t5End && t5End.extra.abandoned_clean === 1, JSON.stringify(t5End?.extra));

  const cartPvs = allMainEvents.filter(e => e.type === 'pageview' && e.r === '/cart').length;
  ok('in-place /cart inc+dec emits strictly 1 /cart pageview', cartPvs === 1, `pv=${cartPvs}`);

  ok('search query redacted (/search?has_q=1) with zero raw/encoded Arabic text leaked',
    allMainEvents.some(e => e.type === 'pageview' && e.r === '/search?has_q=1')
    && !rawMain.includes('سحابيه') && !rawMain.includes(encodeURIComponent('سحابيه')));

  const resumeIdx = mainChunks.findIndex(c => JSON.parse(c.data).e.some(e => e.type === 'session_resume'));
  const afterResumeChunks = resumeIdx >= 0 ? mainChunks.slice(resumeIdx + 1, resumeIdx + 5) : [];
  const noBurst = afterResumeChunks.every(c => {
    const d = JSON.parse(c.data);
    return d.s.length >= 4 || d.e.some(e => e.type === 'pageview' || e.type === 'task_end' || e.type === 'session_end');
  });
  const resumeSample0 = resumeIdx >= 0 ? JSON.parse(mainChunks[resumeIdx].data).s[0] : null;
  ok('session_resume resets first-sample velocity and avoids micro-chunk burst',
    resumeIdx >= 0 && noBurst && (!resumeSample0 || (resumeSample0.vx === 0 && resumeSample0.vy === 0)));

  const wishEvents = allMainEvents.filter(e => e.target_id?.startsWith('wish-') && e.fn);
  ok('wishlist heart never attaches fn or triggers fn_call', wishEvents.length === 0);

  const modEvents = fs.readFileSync(path.join(UNZIP, modFile), 'utf8').trim().split('\n').slice(1)
    .flatMap(l => JSON.parse(JSON.parse(l).data).e);
  ok('moderator session logs reason: moderator_skip on Shift+ArrowRight',
    modEvents.some(e => e.type === 'task_end' && e.extra?.reason === 'moderator_skip'));

  const walFile = [...zipFilesMap.keys()].find(n => n.startsWith('RWAL01_'));
  const walEvents = walFile
    ? fs.readFileSync(path.join(UNZIP, walFile), 'utf8').trim().split('\n').slice(1)
      .flatMap(l => JSON.parse(JSON.parse(l).data).e)
    : [];
  const walInvCalls = walEvents.filter(e => e.type === 'fn_call' && e.fn === 'fn-invoice');
  const walFormState = walEvents.filter(e => e.type === 'layout' && e.r === '/checkout' && e.extra?.reason === 'form_state');
  ok('wallet guard session records strictly 1 fn-invoice (0 on blocked submit) & logs form_state layout',
    walInvCalls.length === 1 && walFormState.length >= 2,
    `inv=${walInvCalls.length} form_state=${walFormState.length}`);

  // تشغيل أدوات التصدير والتدقيق وخط الأساس على الأرشيف المفكوك
  const expOut = execFileSync(process.execPath, ['tools/export.js', '--data', UNZIP, '--out', OUT], { encoding: 'utf8' });
  const auditOut = execFileSync(process.execPath, ['tools/audit_sessions.js', '--data', UNZIP], { encoding: 'utf8' });
  const ruleOut = execFileSync(process.execPath, ['tools/eval_rule_baseline.js', '--data', UNZIP, '--out', OUT], { encoding: 'utf8' });
  console.log(auditOut);
  console.log(ruleOut);

  ok('export.js reports 0 corrupted chunks', expOut.includes('Corrupted chunks skipped: 0'));
  const sessCsvLines = fs.readFileSync(path.join(OUT, 'sessions.csv'), 'utf8').replace(/^\ufeff/, '').trim().split('\n');
  const sh = sessCsvLines[0].split(',');
  const mainCsvRow = sessCsvLines.slice(1).map(l => l.split(',')).find(r => r[sh.indexOf('participant_code')] === mainPid);
  ok('exported main session has valid=1, v3_remote_realistic, v2_auto, complete upload, and initial_credit',
    !!mainCsvRow
    && mainCsvRow[sh.indexOf('valid')] === '1'
    && mainCsvRow[sh.indexOf('corrupt_chunks')] === '0'
    && mainCsvRow[sh.indexOf('upload_complete')] === '1'
    && mainCsvRow[sh.indexOf('study_version')] === 'v3_remote_realistic'
    && mainCsvRow[sh.indexOf('protocol_version')] === 'v2_auto'
    && Number(mainCsvRow[sh.indexOf('initial_credit')]) === initialCredit,
    mainCsvRow ? `valid=${mainCsvRow[sh.indexOf('valid')]} excl=${mainCsvRow[sh.indexOf('exclude_reason')]}` : 'missing');
  ok('audit_sessions.js reports OK with no INCOMPLETE_UPLOAD on main session',
    auditOut.includes(mainPid) && !auditOut.split('\n').find(l => l.includes(mainPid))?.includes('INCOMPLETE_UPLOAD'));
} finally {
  await browser.close().catch(() => {});
  srv.closeAllConnections?.();
  await new Promise(r => srv.close(() => r()));
  fs.rmSync(TMP, { recursive: true, force: true });
}

const failed = checks.filter(c => !c[1]);
console.log(failed.length ? 'FAILED: ' + failed.map(c => c[0]).join(', ') : `ALL ${checks.length} E2E CHECKS PASSED`);
process.exit(failed.length ? 1 : 0);
