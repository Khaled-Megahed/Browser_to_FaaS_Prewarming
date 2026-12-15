// خادم الدراسة: يقدّم مجلد public ويحفظ الجلسات على القرص (ملف NDJSON واحد لكل جلسة). بلا اعتماديات خارجية.
// الملف: DATA_DIR/<كود المشارك>_<UUID الجلسة>.jsonl ، السطر الأول بيانات الجلسة وكل سطر بعده دفعة (chunk).
// متغيرات البيئة: PORT, HOST, DATA_DIR, ADMIN_TOKEN, TRUST_PROXY (انظر .env.example).
// ملاحظة: يفترض نسخة واحدة فقط من الخادم لكل DATA_DIR (التسلسل والإزالة المكررة داخل العملية).
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { promisify } from 'node:util';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';

const deflateRaw = promisify(zlib.deflateRaw);
const here = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_ROOT = path.resolve(path.join(here, '..', 'public'));
export const DATA_DIR = process.env.DATA_DIR || path.join(here, '..', 'data');

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.svg': 'image/svg+xml',
  '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8', '.woff2': 'font/woff2',
};
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const CODE = /^[A-Z0-9_-]{1,16}$/;
const MAX_SEQ = 1_000_000;

/* ---------- الإعدادات ---------- */
const envInt = (v, d) => { const n = Number(v); return Number.isFinite(n) && n > 0 ? Math.floor(n) : d; };
const truthy = v => /^(1|true|yes|on)$/i.test(String(v || ''));

// تُقرأ من البيئة، ويمكن تجاوزها عبر opts (للاختبار).
export function loadConfig(env = process.env, o = {}) {
  return {
    host: o.host ?? env.HOST ?? '127.0.0.1',
    adminToken: o.adminToken ?? env.ADMIN_TOKEN ?? '',
    trustProxy: o.trustProxy ?? truthy(env.TRUST_PROXY),
    root: path.resolve(o.root ?? DEFAULT_ROOT),
    portFallback: o.portFallback ?? !env.PORT,
    maxSessionBodyBytes: o.maxSessionBodyBytes ?? envInt(env.MAX_SESSION_BODY_BYTES, 32 * 1024),
    maxChunkBodyBytes: o.maxChunkBodyBytes ?? envInt(env.MAX_CHUNK_BODY_BYTES, 128 * 1024),
    maxSessionBytes: o.maxSessionBytes ?? envInt(env.MAX_SESSION_BYTES, 100 * 1024 * 1024),
    cspConnectExtra: o.cspConnectExtra ?? env.CSP_CONNECT_EXTRA ?? '',
    // حدود سخية افتراضياً: دفعة كل 5 ثوانٍ لكل مشارك + إعادات المحاولة، وقد يتشارك عدة مشاركين عنوان وكيل واحد.
    rate: {
      windowMs: 60_000,
      session: envInt(env.RATE_SESSION_PER_MIN, 120),
      chunk: envInt(env.RATE_CHUNK_PER_MIN, 1500),
      admin: envInt(env.RATE_ADMIN_PER_MIN, 20),
      ...(o.rate || {}),
    },
  };
}

/* ---------- تحديد المعدل وعنوان العميل ---------- */
function createRateLimiter(windowMs, maxKeys = 20000) {
  const hits = new Map();
  let lastSweep = Date.now();
  return function hit(key, limit) {
    const now = Date.now();
    if (now - lastSweep > windowMs) {
      for (const [k, v] of hits) if (now - v.start >= windowMs) hits.delete(k);
      lastSweep = now;
    }
    let e = hits.get(key);
    if (!e || now - e.start >= windowMs) {
      if (hits.size >= maxKeys) hits.clear();
      e = { start: now, n: 0 };
      hits.set(key, e);
    }
    e.n++;
    return { ok: e.n <= limit, retryAfterS: Math.max(1, Math.ceil((e.start + windowMs - now) / 1000)) };
  };
}

const cleanIp = v => {
  const s = String(v || '').trim();
  return s && s.length <= 64 && /^[0-9a-fA-F:.]+$/.test(s) ? s.toLowerCase() : '';
};
const firstHeader = v => (Array.isArray(v) ? v[0] : v);

// خلف Cloudflare Tunnel أو وكيل سحابي يجمع remoteAddress كل المستخدمين في عنوان واحد؛ مع TRUST_PROXY=1 نقرأ رأس الوكيل.
export function clientIp(req, trustProxy = false) {
  if (trustProxy) {
    const cf = cleanIp(firstHeader(req.headers['cf-connecting-ip']));
    if (cf) return cf;
    const xff = cleanIp(String(firstHeader(req.headers['x-forwarded-for']) || '').split(',')[0]);
    if (xff) return xff;
  }
  return req.socket?.remoteAddress || 'unknown';
}

/* ---------- ZIP (بدون اعتماديات): deflate عبر node:zlib ---------- */
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
export function crc32(buf) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
function dosDateTime(ms) {
  const d = new Date(ms || Date.now());
  const y = Math.max(1980, d.getFullYear());
  return {
    time: (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1),
    date: ((y - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(),
  };
}
// files: [{ name, mtime, read: async () => Buffer }]. write: async (Buffer) => void. ملف واحد في الذاكرة كل مرة.
export async function zipFiles(files, write) {
  if (files.length > 0xFFFF) throw new Error('too many files for zip');
  const central = [];
  let offset = 0;
  for (const f of files) {
    const data = await f.read();
    const comp = await deflateRaw(data);
    const nameBuf = Buffer.from(f.name, 'utf8');
    const crc = crc32(data);
    const { time, date } = dosDateTime(f.mtime);
    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(0x0800, 6); lh.writeUInt16LE(8, 8);
    lh.writeUInt16LE(time, 10); lh.writeUInt16LE(date, 12); lh.writeUInt32LE(crc, 14);
    lh.writeUInt32LE(comp.length, 18); lh.writeUInt32LE(data.length, 22); lh.writeUInt16LE(nameBuf.length, 26);
    await write(lh); await write(nameBuf); await write(comp);
    central.push({ nameBuf, crc, csize: comp.length, usize: data.length, time, date, offset });
    offset += 30 + nameBuf.length + comp.length;
    if (offset > 0xFFFFFFFF) throw new Error('zip exceeds 4 GiB');
  }
  const cdStart = offset;
  let cdSize = 0;
  for (const c of central) {
    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0); ch.writeUInt16LE(0x031E, 4); ch.writeUInt16LE(20, 6); ch.writeUInt16LE(0x0800, 8);
    ch.writeUInt16LE(8, 10); ch.writeUInt16LE(c.time, 12); ch.writeUInt16LE(c.date, 14); ch.writeUInt32LE(c.crc, 16);
    ch.writeUInt32LE(c.csize, 20); ch.writeUInt32LE(c.usize, 24); ch.writeUInt16LE(c.nameBuf.length, 28);
    ch.writeUInt32LE(((0o100644 << 16) >>> 0), 38); ch.writeUInt32LE(c.offset, 42);
    await write(ch); await write(c.nameBuf);
    cdSize += 46 + c.nameBuf.length;
  }
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0); eocd.writeUInt16LE(central.length, 8); eocd.writeUInt16LE(central.length, 10);
  eocd.writeUInt32LE(cdSize, 12); eocd.writeUInt32LE(cdStart, 16);
  await write(eocd);
}

/* ---------- التخزين: طابور كتابة لكل جلسة + إزالة تكرار (sid, seq) ---------- */
function sidOfFile(f) { return f.slice(-('.jsonl'.length + 36), -'.jsonl'.length).toLowerCase(); }

function createStore(dir, cfg) {
  const fileBySid = new Map();
  const states = new Map(); // sid -> { file, seqs, bytes, queue }

  function findFile(sid) {
    const cached = fileBySid.get(sid);
    if (cached && fs.existsSync(path.join(dir, cached))) return cached;
    fileBySid.delete(sid); states.delete(sid);
    if (!fs.existsSync(dir)) return undefined;
    const found = fs.readdirSync(dir).find(f => f.endsWith('.jsonl') && f.toLowerCase().endsWith('_' + sid + '.jsonl'));
    if (found) fileBySid.set(sid, found);
    return found;
  }
  function stateFor(sid, file) {
    let st = states.get(sid);
    if (!st || st.file !== file) { st = { file, seqs: null, bytes: 0, queue: Promise.resolve() }; states.set(sid, st); }
    return st;
  }
  const run = (st, fn) => { const p = st.queue.then(fn); st.queue = p.catch(() => {}); return p; };

  // تحميل أرقام الدفعات الموجودة (بعد إعادة تشغيل الخادم) كي تبقى إزالة التكرار صحيحة.
  async function load(st) {
    const full = path.join(dir, st.file);
    const text = await fsp.readFile(full, 'utf8');
    const seqs = new Set();
    const lines = text.split('\n');
    // السطر الأخير بلا نهاية سطر = كتابة مقطوعة: لا نعتبر رقمها محفوظاً كي تُقبل إعادتها من العميل.
    if (text.length && !text.endsWith('\n')) lines.pop();
    for (const line of lines) {
      if (!line.startsWith('{')) continue;
      try {
        const o = JSON.parse(line);
        if (o.type === 'chunk' && Number.isInteger(o.seq)) seqs.add(o.seq);
      } catch { /* سطر تالف */ }
    }
    st.seqs = seqs;
    st.bytes = Buffer.byteLength(text);
    // لو انقطعت كتابة سابقة في منتصف سطر، ننهيه كي لا يلتصق به السطر التالي.
    if (text.length && !text.endsWith('\n')) { await fsp.appendFile(full, '\n'); st.bytes += 1; }
  }

  return {
    // إنشاء ذري: 'wx' يفشل إن وُجد الملف، فلا تُستبدل جلسة موجودة أبداً.
    createSession(b) {
      const id = b.id;
      if (findFile(id)) return 'exists';
      const code = CODE.test(b.participant || '') ? b.participant : 'NOCODE';
      const fname = `${code}_${id}.jsonl`;
      const meta = { ...b, type: 'session', id, createdAt: new Date().toISOString() };
      fs.mkdirSync(dir, { recursive: true });
      try { fs.writeFileSync(path.join(dir, fname), JSON.stringify(meta) + '\n', { flag: 'wx' }); }
      catch (e) { if (e.code === 'EEXIST') return 'exists'; throw e; }
      fileBySid.set(id, fname);
      return 'created';
    },
    async writeChunk(sid, c) {
      const file = findFile(sid);
      if (!file) return 'nosession';
      const st = stateFor(sid, file);
      return run(st, async () => {
        if (!st.seqs) await load(st);
        if (st.seqs.has(c.seq)) return 'dup';
        const line = JSON.stringify({ type: 'chunk', seq: c.seq, tStart: c.tStart, data: c.data }) + '\n';
        const len = Buffer.byteLength(line);
        if (st.bytes + len > cfg.maxSessionBytes) return 'full';
        let fh;
        try { fh = await fsp.open(path.join(dir, file), fs.constants.O_WRONLY | fs.constants.O_APPEND); }
        catch (e) { if (e.code === 'ENOENT') { fileBySid.delete(sid); states.delete(sid); return 'nosession'; } throw e; }
        try { await fh.write(line); } finally { await fh.close(); }
        st.seqs.add(c.seq); st.bytes += len;
        return 'ok';
      });
    },
    listFiles() { return fs.existsSync(dir) ? fs.readdirSync(dir).filter(f => f.endsWith('.jsonl')).sort() : []; },
    // ننتظر انتهاء الكتابات الجارية لهذه الجلسة قبل قراءة ملفها (تصدير ZIP متّسق).
    async settle(file) { const st = states.get(sidOfFile(file)); if (st) await st.queue.catch(() => {}); },
    idle: () => Promise.all([...states.values()].map(s => s.queue.catch(() => {}))),
  };
}

/* ---------- الخادم ---------- */
class HttpError extends Error { constructor(status, msg) { super(msg || String(status)); this.status = status; } }

function readBody(req, limit) {
  return new Promise((ok, no) => {
    const declared = Number(req.headers['content-length']);
    if (Number.isFinite(declared) && declared > limit) return no(new HttpError(413, 'too large'));
    let n = 0; const parts = []; let done = false;
    req.on('data', c => {
      if (done) return;
      n += c.length;
      if (n > limit) { done = true; no(new HttpError(413, 'too large')); } else parts.push(c);
    });
    req.on('end', () => { if (!done) { done = true; ok(Buffer.concat(parts).toString('utf8')); } });
    req.on('error', e => { if (!done) { done = true; no(e); } });
  });
}

const isObj = v => !!v && typeof v === 'object' && !Array.isArray(v);

export function start(port = Number(process.env.PORT || process.argv[2] || 5173), dir = DATA_DIR, opts = {}) {
  const cfg = loadConfig(process.env, opts);
  const limiter = createRateLimiter(cfg.rate.windowMs);
  const store = createStore(dir, cfg);
  const csp = [
    "default-src 'self'", "script-src 'self' https://www.gstatic.com", "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:", "font-src 'self'",
    `connect-src 'self' https://*.googleapis.com https://*.firebaseio.com ${cfg.cspConnectExtra}`.trim(),
    "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'", "form-action 'self'",
  ].join('; ');

  function securityHeaders(req, res) {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'DENY');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=(), payment=(), usb=()');
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Content-Security-Policy', csp);
    if (cfg.trustProxy && firstHeader(req.headers['x-forwarded-proto']) === 'https') {
      res.setHeader('Strict-Transport-Security', 'max-age=15552000');
    }
  }
  const send = (res, code, obj = {}, extra = {}) => {
    res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...extra });
    res.end(JSON.stringify(obj));
  };
  const limited = (req, res, bucket) => {
    const r = limiter(`${bucket}:${clientIp(req, cfg.trustProxy)}`, cfg.rate[bucket]);
    if (r.ok) return false;
    send(res, 429, { error: 'rate_limited' }, { 'Retry-After': String(r.retryAfterS) });
    return true;
  };

  async function api(req, res, pathname) {
    if (req.method !== 'POST') return send(res, 405, {}, { Allow: 'POST' });
    const bucket = pathname === '/api/chunk' ? 'chunk' : pathname === '/api/session' ? 'session' : null;
    if (!bucket) return send(res, 404);
    if (limited(req, res, bucket)) return;
    let b;
    try {
      const raw = await readBody(req, pathname === '/api/chunk' ? cfg.maxChunkBodyBytes : cfg.maxSessionBodyBytes);
      b = JSON.parse(raw);
    } catch (e) {
      if (e instanceof HttpError) {
        res.setHeader('Connection', 'close');
        res.writeHead(413, { 'Content-Type': 'application/json; charset=utf-8' });
        return res.end(JSON.stringify({ error: 'too_large' }), () => req.destroy());
      }
      return send(res, 400, { error: 'bad_json' });
    }
    if (!isObj(b)) return send(res, 400, { error: 'bad_body' });

    if (pathname === '/api/session') {
      const id = String(b.id || '').toLowerCase();
      if (!UUID.test(id)) return send(res, 400, { error: 'bad_id' });
      const r = store.createSession({ ...b, id });
      return send(res, 200, { ok: true, created: r === 'created' });
    }
    const sid = String(b.sid || '').toLowerCase();
    if (!UUID.test(sid)) return send(res, 400, { error: 'bad_sid' });
    if (pathname === '/api/chunk') {
      if (!Number.isInteger(b.seq) || b.seq < 0 || b.seq > MAX_SEQ || typeof b.data !== 'string') return send(res, 400, { error: 'bad_chunk' });
      let d;
      try { d = JSON.parse(b.data); } catch { return send(res, 400, { error: 'bad_data' }); }
      if (!isObj(d) || (d.s !== undefined && !Array.isArray(d.s)) || (d.e !== undefined && !Array.isArray(d.e))) return send(res, 400, { error: 'bad_data' });
      const r = await store.writeChunk(sid, { seq: b.seq, tStart: Number.isFinite(b.tStart) ? b.tStart : null, data: b.data });
      if (r === 'nosession') return send(res, 404, { error: 'no_session' });
      if (r === 'full') return send(res, 413, { error: 'session_full' });
      return send(res, 200, { ok: true, dup: r === 'dup' });
    }
    return send(res, 404);
  }

  const tokenOk = got => {
    const h = s => crypto.createHash('sha256').update(String(s)).digest();
    return crypto.timingSafeEqual(h(got), h(cfg.adminToken));
  };

  async function adminExport(req, res) {
    if (req.method !== 'GET') return send(res, 405, {}, { Allow: 'GET' });
    if (limited(req, res, 'admin')) return;
    if (!cfg.adminToken) return send(res, 503, { error: 'admin_disabled' });
    // الرمز عبر الرأس فقط (لا عبر الرابط كي لا يُسجَّل في سجلات الوكلاء).
    const auth = String(firstHeader(req.headers.authorization) || '');
    const got = /^Bearer\s+(.+)$/i.exec(auth)?.[1] || firstHeader(req.headers['x-admin-token']) || '';
    if (!got || !tokenOk(got)) return send(res, 401, { error: 'unauthorized' }, { 'WWW-Authenticate': 'Bearer' });

    const names = store.listFiles();
    const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-');
    const files = names.map(name => ({
      name,
      mtime: (() => { try { return fs.statSync(path.join(dir, name)).mtimeMs; } catch { return Date.now(); } })(),
      read: async () => { await store.settle(name); return fsp.readFile(path.join(dir, name)); },
    }));
    const manifest = Buffer.from(JSON.stringify({ exported_at: new Date().toISOString(), sessions: names.length, files: names }, null, 2));
    files.push({ name: 'MANIFEST.json', mtime: Date.now(), read: async () => manifest });
    res.writeHead(200, {
      'Content-Type': 'application/zip',
      'Content-Disposition': `attachment; filename="bookstore-sessions-${stamp}.zip"`,
      'Cache-Control': 'no-store',
    });
    try {
      await zipFiles(files, async buf => {
        if (res.destroyed) throw new Error('client closed');
        if (!res.write(buf)) await once(res, 'drain');
      });
      res.end();
    } catch { res.destroy(); }
  }

  function serveStatic(req, res, pathname) {
    if (req.method !== 'GET' && req.method !== 'HEAD') return send(res, 405, {}, { Allow: 'GET, HEAD' });
    let p;
    try { p = decodeURIComponent(pathname); } catch { res.writeHead(400); return res.end('Bad Request'); }
    if (p.includes('\0') || p.split('/').some(s => s.startsWith('.'))) { res.writeHead(404); return res.end('Not Found'); }
    let f = path.resolve(cfg.root, p.replace(/^\/+/, ''));
    if (f !== cfg.root && !f.startsWith(cfg.root + path.sep)) { res.writeHead(404); return res.end('Not Found'); }
    let st = null;
    try { st = fs.statSync(f); } catch { /* غير موجود */ }
    if (!st || st.isDirectory()) {
      // أصل ناقص (صورة/سكربت) يعيد 404 حقيقي؛ وأي مسار تطبيق آخر يرجع إلى index.html (SPA).
      if (path.extname(p)) { res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }); return res.end('Not Found'); }
      f = path.join(cfg.root, 'index.html');
      try { st = fs.statSync(f); } catch { res.writeHead(404); return res.end('Not Found'); }
    }
    const immutable = p.startsWith('/covers/');
    res.writeHead(200, {
      'Content-Type': TYPES[path.extname(f).toLowerCase()] || 'application/octet-stream',
      'Content-Length': st.size,
      'Cache-Control': immutable ? 'public, max-age=31536000, immutable' : 'no-store',
    });
    if (req.method === 'HEAD') return res.end();
    const rs = fs.createReadStream(f);
    rs.on('error', () => res.destroy());
    rs.pipe(res);
  }

  async function handle(req, res) {
    securityHeaders(req, res);
    const pathname = (req.url || '/').split('?')[0];
    if (pathname === '/health') {
      if (req.method !== 'GET' && req.method !== 'HEAD') return send(res, 405, {}, { Allow: 'GET, HEAD' });
      let writable = true;
      try { fs.mkdirSync(dir, { recursive: true }); fs.accessSync(dir, fs.constants.W_OK); } catch { writable = false; }
      return send(res, writable ? 200 : 503, { ok: writable, uptime_s: Math.round(process.uptime()) });
    }
    if (pathname === '/api/admin/export') return adminExport(req, res);
    if (pathname.startsWith('/api/')) return api(req, res, pathname);
    return serveStatic(req, res, pathname);
  }

  const srv = http.createServer((req, res) => {
    handle(req, res).catch(() => { try { if (!res.headersSent) send(res, 500, { error: 'server_error' }); else res.destroy(); } catch { /* تجاهل */ } });
  });
  srv.headersTimeout = 15_000;
  srv.requestTimeout = 30_000;
  srv.keepAliveTimeout = 65_000; // أطول من مهلة معظم موازنات الأحمال (60s)
  srv.store = store;
  srv.drain = () => store.idle();

  // لو المنفذ مشغول نجرّب التالي (محلياً فقط) بدل الانهيار؛ مع PORT صريح لا نغيّره.
  return new Promise((ok, no) => {
    let p = port;
    const tryListen = () => {
      srv.once('error', e => {
        if (e.code === 'EADDRINUSE' && cfg.portFallback && p < port + 10) { console.log(`المنفذ ${p} مشغول، أجرّب ${p + 1}...`); p++; tryListen(); }
        else no(e);
      });
      srv.listen(p, cfg.host, () => { srv.removeAllListeners('error'); ok(srv); });
    };
    tryListen();
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  (async () => {
    const cfg = loadConfig();
    const srv = await start();
    console.log(`http://${cfg.host === '0.0.0.0' ? 'localhost' : cfg.host}:${srv.address().port}\nالبيانات تُحفظ في: ${DATA_DIR}`);
    console.log(cfg.adminToken
      ? 'تصدير الإدارة: مفعّل (GET /api/admin/export مع ترويسة Authorization: Bearer <ADMIN_TOKEN>)'
      : 'تصدير الإدارة: معطّل (عيّن ADMIN_TOKEN لتفعيله)');
    if (cfg.adminToken && cfg.adminToken.length < 16) console.warn('تحذير: ADMIN_TOKEN قصير. استخدم رمزاً عشوائياً من 32 حرفاً على الأقل.');
    if (cfg.trustProxy) console.log('TRUST_PROXY مفعّل: يُقرأ عنوان العميل من CF-Connecting-IP / X-Forwarded-For (فعّله فقط خلف وكيل موثوق).');
    let closing = false;
    const shutdown = async () => {
      if (closing) return; closing = true;
      setTimeout(() => process.exit(1), 10_000).unref();
      srv.close(); srv.closeIdleConnections?.();
      await srv.drain();
      process.exit(0);
    };
    process.on('SIGTERM', shutdown);
    process.on('SIGINT', shutdown);
  })().catch(e => { console.error('تعذر تشغيل الخادم:', e.message); process.exit(1); });
}
