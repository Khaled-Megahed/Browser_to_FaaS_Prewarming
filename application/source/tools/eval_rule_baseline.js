// تقييم خط الأساس القائم على القواعد مع تفعيل التسخين المسبق الجزئي (بدون رفض too-late-deadline).
// الاستخدام: node tools/eval_rule_baseline.js [--data data] [--out out] [--exclude A,B] [--include-invalid] [--current-config] [--threshold 0.5]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CONFIG } from '../public/js/config.js';
import { evaluateRuleBaseline, filterSessions, loadDiskSessions, loadExcludeList, RULE_HIT_COLS, RULE_ISSUE_COLS, toCsv } from './lib.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const defaultData = process.env.DATA_DIR || path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'data');
const dataDir = opt('--data', defaultData);
const outDir = opt('--out', 'out');
const cliIds = [opt('--exclude', ''), opt('--exclude-code', '')].join(',').split(',').map(x => x.trim()).filter(Boolean);
const excludeFile = opt('--exclude-file');
const noDefaultExcludeFile = args.includes('--no-exclude-file');
const includeInvalid = args.includes('--include-invalid');
const thresholdOpt = opt('--threshold');
const ignoreSnapshot = args.includes('--current-config');

const rawSessions = loadDiskSessions(dataDir, { warn: true });
if (!rawSessions.length) {
  console.error('لا توجد جلسات للتقييم في:', dataDir);
  process.exit(1);
}
const excludeCodes = loadExcludeList(dataDir, cliIds, { excludeFile, noDefaultExcludeFile });
const { kept: sessions, excluded, invalid } = filterSessions(rawSessions, {
  excludeCodes,
  includeInvalid,
  horizonMs: CONFIG.horizonMs,
  keepAliveMs: CONFIG.keepAliveMs,
  coldStartMs: CONFIG.coldStartMs,
});
if (excluded.length || invalid.length) {
  const parts = [];
  if (excluded.length) parts.push(`excluded(${excluded.length}): ${excluded.map(x => x.code).join(',')}`);
  if (invalid.length && !includeInvalid) parts.push(`invalid(${invalid.length}): ${invalid.map(x => `${x.code}[${x.reason}]`).join(',')} (pass --include-invalid to keep)`);
  if (parts.length) console.log('Filtered out ->', parts.join(' | '));
}
if (!sessions.length) {
  console.error('لا توجد جلسات صالحة للتقييم بعد التصفية في:', dataDir);
  process.exit(1);
}

const res = evaluateRuleBaseline(sessions, {
  horizonMs: CONFIG.horizonMs,
  keepAliveMs: CONFIG.keepAliveMs,
  coldStartMs: CONFIG.coldStartMs,
  ignoreSnapshot,
  ...(thresholdOpt !== undefined ? { threshold: Number(thresholdOpt) } : {}),
});

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'rule_baseline_hits.csv'), '\ufeff' + toCsv(RULE_HIT_COLS, res.hits));
fs.writeFileSync(path.join(outDir, 'rule_baseline_issues.csv'), '\ufeff' + toCsv(RULE_ISSUE_COLS, res.issues));

const sm = res.summary;
console.log('--- Offline Rule-Based Baseline (Partial Prewarming Enabled) ---');
console.log(`Sessions evaluated: ${sessions.length}`);
console.log(`Total deduped fn_calls: ${sm.total_requests} (already_warm=${sm.already_warm_requests}, cold=${sm.cold_requests})`);
console.log(`Cold requests breakdown: motion_preceded=${sm.motion_cold_requests}, zero_motion=${sm.zero_motion_cold_requests}`);
console.log(`Cold-request hits: ${sm.full_hits + sm.partial_hits}/${sm.cold_requests} (full=${sm.full_hits}, partial=${sm.partial_hits}, miss=${sm.misses})`);
console.log(`Overall cold recall: ${sm.overall_recall_pct}% | Motion-preceded cold recall: ${sm.motion_recall_pct}%`);
console.log(`Prewarms issued: ${sm.issues_total} | Hit: ${sm.issues_hit} | Wasted: ${sm.issues_wasted} | Precision: ${sm.precision_pct}%`);
console.log(`Cold-start latency saved: total=${sm.total_saved_ms} ms | mean/cold=${sm.mean_saved_per_cold_ms} ms | mean/hit=${sm.mean_saved_per_hit_ms} ms`);
console.log(`Cold-request latency (Reactive vs Rule+Partial): median ${sm.reactive_median_ms} -> ${sm.rule_median_ms} ms | p95 ${sm.reactive_p95_ms} -> ${sm.rule_p95_ms} ms`);
console.log(`Written: ${path.join(outDir, 'rule_baseline_hits.csv')}, ${path.join(outDir, 'rule_baseline_issues.csv')}`);
