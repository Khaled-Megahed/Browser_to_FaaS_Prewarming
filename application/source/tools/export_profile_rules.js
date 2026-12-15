// tools/export_profile_rules.js
import fs from "node:fs";
import path from "node:path";
import { CONFIG } from "../public/js/config.js";
import {
  evaluateRuleBaseline,
  filterSessions,
  loadDiskSessions,
  loadExcludeList,
  toCsv,
  RULE_HIT_COLS,
  RULE_ISSUE_COLS,
} from "./lib.js";

const args = process.argv.slice(2);
const opt = (k, d) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : d;
};
const dataDir = opt("--data", "remote_data");
const outDir = opt("--out", "out_remote");

const sessions = loadDiskSessions(dataDir, { warn: true });
const excludeCodes = loadExcludeList(dataDir, []);
const { kept } = filterSessions(sessions, {
  excludeCodes,
  includeInvalid: false,
  horizonMs: CONFIG.horizonMs,
  keepAliveMs: CONFIG.keepAliveMs,
  coldStartMs: CONFIG.coldStartMs,
});

const scaleCold = (s) =>
  Object.fromEntries(
    Object.entries(CONFIG.coldStartMs).map(([k, v]) => [k, Math.round(v * s)]),
  );
const profiles = [
  { name: "knative", keepAliveMs: 60000, coldStartMs: scaleCold(1.15) },
  { name: "openwhisk", keepAliveMs: 300000, coldStartMs: scaleCold(0.9) },
];

for (const pr of profiles) {
  const res = evaluateRuleBaseline(kept, {
    keepAliveMs: pr.keepAliveMs,
    coldStartMs: pr.coldStartMs,
    ignoreSnapshot: true, // يتجاوز لقطة 90s لتطبيق إعداد المنصة الفعلي
  });
  fs.writeFileSync(
    path.join(outDir, `rule_baseline_hits_${pr.name}.csv`),
    "\ufeff" + toCsv(RULE_HIT_COLS, res.hits),
  );
  fs.writeFileSync(
    path.join(outDir, `rule_baseline_issues_${pr.name}.csv`),
    "\ufeff" + toCsv(RULE_ISSUE_COLS, res.issues),
  );
  console.log(pr.name, res.summary);
}
