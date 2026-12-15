// دالة Knative واحدة. تُنشر منها ثماني خدمات بتغيير متغير FN فقط.
// INIT_MS يحاكي كلفة التهيئة عند البداية الباردة (قبل أن يبدأ الخادم بالاستماع).
import http from 'node:http';
const FN = process.env.FN || 'fn-home';
const INIT_MS = Number(process.env.INIT_MS || 500);
const PORT = Number(process.env.PORT || 8080);
const t0 = Date.now();
const heavy = INIT_MS; // محاكاة تحميل/بناء فهرس
const end = Date.now() + heavy;
while (Date.now() < end) { /* busy wait: تهيئة اصطناعية */ }
let cold = true;
const srv = http.createServer((req, res) => {
  const headers = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Content-Type': 'application/json',
  };
  if (req.method === 'OPTIONS') { res.writeHead(204, headers); res.end(); return; }
  const warm = req.url.startsWith('/prewarm');
  const wasCold = cold;
  cold = false;
  res.writeHead(200, headers);
  res.end(JSON.stringify({ fn: FN, ok: true, warm, cold: wasCold, init_ms: INIT_MS, uptime_ms: Date.now() - t0 }));
});
srv.listen(PORT, () => console.log(`${FN} ready after ${Date.now() - t0}ms`));
process.on('SIGTERM', () => srv.close(() => process.exit(0)));
