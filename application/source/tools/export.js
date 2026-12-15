// تصدير الجلسات إلى ملفات CSV. الافتراضي: من مجلد data (الحفظ المحلي). أو من Firestore أو من ملف dump.
// الاستخدام:
//   node tools/export.js                         (يقرأ data ويكتب out)
//   node tools/export.js --data data --out out
//   node tools/export.js --current-config   (يقيّم الوضع الظلي بإعداد config.js الحالي بدل اللقطة المسجلة)
//   node tools/export.js --exclude RLBB7CHB,XY34ZW   (استبعاد جلسات تجريبية، افتراضياً تُستبعد الجلسات غير الصالحة وقائمة data/exclude_sessions.json)
//   node tools/export.js --include-invalid           (تضمين الجلسات غير الصالحة لأغراض الفحص)
//   node tools/export.js serviceAccount.json     (من Firestore)
//   node tools/export.js --dump dump.json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildAll, filterSessions, loadDiskSessions, loadExcludeList } from './lib.js';
import { CONFIG } from '../public/js/config.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const outDir = opt('--out', 'out');
const horizonMs = Number(opt('--horizon', CONFIG.horizonMs));
const dumpFile = opt('--dump');
const dataDir = opt('--data');
const cliIds = [opt('--exclude', ''), opt('--exclude-code', '')].join(',').split(',').map(x => x.trim()).filter(Boolean);
const excludeFile = opt('--exclude-file');
const noDefaultExcludeFile = args.includes('--no-exclude-file');
const includeInvalid = args.includes('--include-invalid');
const keyFile = args.find(a => a.endsWith('.json') && a !== dumpFile && a !== excludeFile);
const defaultData = process.env.DATA_DIR || path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'data');

async function fromFirestore(key) {
  const admin = (await import('firebase-admin')).default;
  admin.initializeApp({ credential: admin.credential.cert(JSON.parse(fs.readFileSync(key, 'utf8'))) });
  const db = admin.firestore();
  const sessions = [];
  for (const doc of (await db.collection('sessions').get()).docs) {
    const meta = doc.data();
    if (meta.createdAt?.toDate) meta.createdAt = meta.createdAt.toDate().toISOString();
    const rawChunks = (await doc.ref.collection('chunks').orderBy('seq').get()).docs.map(c => c.data());
    const bySeq = new Map();
    for (const c of rawChunks) bySeq.set(c.seq, c);
    sessions.push({ id: doc.id, meta, chunks: [...bySeq.values()].sort((a, b) => a.seq - b.seq) });
  }
  return sessions;
}
function fromDump(file) {
  const d = JSON.parse(fs.readFileSync(file, 'utf8'));
  const list = Array.isArray(d) ? d : [d];
  return list.map(x => {
    const bySeq = new Map();
    for (const c of x.chunks || []) bySeq.set(c.seq, c);
    return { id: x.session.id, meta: x.session, chunks: [...bySeq.values()].sort((a, b) => a.seq - b.seq) };
  });
}

// يقرأ ملفات data/*.jsonl من ./lib.js
const fromDisk = dir => loadDiskSessions(dir, { warn: true });

const useDisk = !dumpFile && !keyFile;
if (useDisk && !fs.existsSync(dataDir || defaultData)) { console.error('لا يوجد مجلد بيانات: ' + (dataDir || defaultData) + '. شغّل الخادم (node tools/serve.js) وأجرِ جلسة أولاً، أو حدد --dump أو ملف مفتاح الخدمة.'); process.exit(1); }
const sessions = dumpFile ? fromDump(dumpFile) : keyFile ? await fromFirestore(keyFile) : fromDisk(dataDir || defaultData);
if (!sessions.length) { console.error('لا توجد جلسات للتصدير.'); process.exit(1); }
const excludeCodes = loadExcludeList(useDisk ? (dataDir || defaultData) : '', cliIds, { excludeFile, noDefaultExcludeFile });
const { kept, excluded, invalid } = filterSessions(sessions, {
  excludeCodes,
  includeInvalid,
  horizonMs,
  keepAliveMs: CONFIG.keepAliveMs,
  coldStartMs: CONFIG.coldStartMs,
});
if (excluded.length || invalid.length) {
  const parts = [];
  if (excluded.length) parts.push(`excluded(${excluded.length}): ${excluded.map(x => x.code).join(',')}`);
  if (invalid.length && !includeInvalid) parts.push(`invalid(${invalid.length}): ${invalid.map(x => `${x.code}[${x.reason}]`).join(',')} (pass --include-invalid to keep)`);
  if (parts.length) console.log('Filtered out ->', parts.join(' | '));
}
if (!kept.length) { console.error('لا توجد جلسات صالحة للتصدير بعد التصفية.'); process.exit(1); }
const res = buildAll(kept, { horizonMs, keepAliveMs: CONFIG.keepAliveMs, coldStartMs: CONFIG.coldStartMs, excludeCodes, ignoreSnapshot: args.includes('--current-config') });
fs.mkdirSync(outDir, { recursive: true });
for (const [name, content] of Object.entries(res)) if (name.endsWith('.csv')) fs.writeFileSync(path.join(outDir, name), '\ufeff' + content);
console.log('تم التصدير إلى', outDir, res._summary);
const h = res._health;
console.log('\n--- Data Health Summary ---');
console.log(`Sessions valid: ${h.sessions_valid}/${h.sessions_total} | Participants: ${h.participants_unique} | Corrupted chunks skipped: ${h.corrupted_chunks_skipped}`);
console.log(`Exclusions: ${Object.keys(h.exclude_reasons).length ? JSON.stringify(h.exclude_reasons) : 'none'}`);
console.log(`Median active dt: ${h.median_active_dt_ms ?? '-'} ms | is_task_ui: ${h.pct_is_task_ui}% | Valid 'none' class: ${h.pct_none_valid}%`);
console.log('Primary fn_calls:', h.fn_calls_primary);
if (h.zero_count_fns.length) console.warn('WARNING: 0-count functions:', h.zero_count_fns.join(', '));
if (res._ruleSummary) {
  const rs = res._ruleSummary;
  console.log(`Rule baseline (partial enabled): cold=${rs.cold_requests} | hits=${rs.full_hits + rs.partial_hits} (full=${rs.full_hits}, partial=${rs.partial_hits}) | recall=${rs.overall_recall_pct}% | motion_recall=${rs.motion_recall_pct}% | precision=${rs.precision_pct}% | mean_saved=${rs.mean_saved_per_cold_ms}ms`);
}
