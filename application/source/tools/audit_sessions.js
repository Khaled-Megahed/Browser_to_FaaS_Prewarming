// تدقيق سريع لكل مشارك في data/*.jsonl: النسخة والجهاز والأبعاد ومعدل العينات واكتمال الرفع وتغطية الدوال الـ 8.
// الاستخدام: node tools/audit_sessions.js [--data data] [--exclude A,B] [--min-hz 25]
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FUNCTIONS, CONFIG } from '../public/js/config.js';
import { buildAll, classifySession, loadDiskSessions, loadExcludeList, parseSession, sessionRow, auditWarnings, LOW_HZ_THRESHOLD } from './lib.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const defaultData = process.env.DATA_DIR || path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'data');
const dataDir = opt('--data', defaultData);
const cliIds = [opt('--exclude', ''), opt('--exclude-code', '')].join(',').split(',').map(x => x.trim()).filter(Boolean);
const excludeCodes = loadExcludeList(dataDir, cliIds, {
  excludeFile: opt('--exclude-file'),
  noDefaultExcludeFile: args.includes('--no-exclude-file'),
});
const minHz = Number(opt('--min-hz', LOW_HZ_THRESHOLD));

const sessions = loadDiskSessions(dataDir, { warn: false });
if (!sessions.length) {
  console.error('لا توجد جلسات في:', dataDir);
  process.exit(1);
}

const shortFn = f => f.replace('fn-', '');
const pad = (v, w) => String(v).padEnd(w);
const rpad = (v, w) => String(v).padStart(w);

const header = [
  pad('participant', 12),
  pad('study', 20),
  pad('protocol', 10),
  pad('pointer/device', 15),
  pad('viewport', 11),
  rpad('dpr', 5),
  rpad('hz', 5),
  pad('upload', 8),
  pad('status', 8),
  rpad('valid', 5),
  rpad('valid_ratio', 18),
  ...FUNCTIONS.map(f => rpad(shortFn(f), 8)),
  'warnings',
].join(' | ');

console.log(header);
console.log('-'.repeat(header.length));

let warned = 0;
const countsByStatus = { VALID: 0, INVALID: 0, EXCLUDED: 0 };
for (const s of sessions) {
  const opts = { horizonMs: CONFIG.horizonMs, keepAliveMs: CONFIG.keepAliveMs, coldStartMs: CONFIG.coldStartMs, excludeCodes };
  const sRow = sessionRow(s, parseSession(s), opts);
  const status = classifySession(sRow, excludeCodes);
  countsByStatus[status] = (countsByStatus[status] || 0) + 1;
  const res = buildAll([s], opts);
  const labeledRows = res['labeled.csv'].trim().split('\n').slice(1);
  const labelValidIdx = res['labeled.csv'].trim().split('\n')[0].split(',').indexOf('label_valid');
  const validLabels = labeledRows.filter(line => line.split(',')[labelValidIdx] === '1').length;
  const validRatio = labeledRows.length ? `${(validLabels / labeledRows.length).toFixed(3)} (${validLabels}/${labeledRows.length})` : '0.000';
  const counts = res._health.fn_calls_primary;
  const zeros = FUNCTIONS.filter(f => !counts[f]);
  const warns = [];
  if (status === 'EXCLUDED') warns.push(`EXCLUDED(${sRow.exclude_reason || 'excluded_code'})`);
  else if (!sRow.valid) warns.push(`INVALID(${sRow.exclude_reason})`);
  warns.push(...auditWarnings(sRow, { minHz }));
  if (zeros.length) warns.push(`0-calls: ${zeros.join(',')}`);
  if (warns.length) warned++;
  const reclassNote = sRow.device_reclassified ? `RECLASSIFIED(${sRow.declared_device || 'mouse'}->${sRow.input_device})` : '';

  const dprStr = typeof sRow.dpr === 'number' && Number.isFinite(sRow.dpr) ? sRow.dpr.toFixed(2) : String(sRow.dpr ?? '?');
  const line = [
    pad(sRow.participant_code || '?', 12),
    pad(sRow.study_version, 20),
    pad(sRow.protocol_version || 'v1_manual', 10),
    pad(`${sRow.pointer_type || '?'}/${sRow.input_device || '?'}`, 15),
    pad(`${sRow.viewport_w ?? '?'}x${sRow.viewport_h ?? '?'}`, 11),
    rpad(dprStr, 5),
    rpad(sRow.effective_hz === '' ? '-' : sRow.effective_hz, 5),
    pad(sRow.upload_complete ? 'complete' : 'PARTIAL', 8),
    pad(status, 8),
    rpad(sRow.valid, 5),
    rpad(validRatio, 18),
    ...FUNCTIONS.map(f => rpad(counts[f] || 0, 8)),
    warns.length
      ? 'WARN: ' + warns.join('; ') + (reclassNote ? '; ' + reclassNote : '')
      : (reclassNote ? 'OK; ' + reclassNote : 'OK'),
  ].join(' | ');
  console.log(line);
}
console.log(`\nSessions: ${sessions.length} (VALID: ${countsByStatus.VALID} | INVALID: ${countsByStatus.INVALID} | EXCLUDED: ${countsByStatus.EXCLUDED}) | with warnings: ${warned} | min effective rate: ${minHz} Hz`);
