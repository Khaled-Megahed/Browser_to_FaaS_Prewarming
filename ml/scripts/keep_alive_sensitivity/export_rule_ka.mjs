import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CONFIG } from "../../../application/source/public/js/config.js";
import {
  evaluateRuleBaseline,
  filterSessions,
  loadDiskSessions,
  loadExcludeList,
  toCsv,
  RULE_HIT_COLS,
  RULE_ISSUE_COLS,
} from "../../../application/source/tools/lib.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..", "..");
const dataDir = process.env.RAW_DATA_DIR || path.join(repoRoot, "data", "raw_sessions");
const outDir = process.env.RULE_KA_OUT_DIR || path.join(repoRoot, "experiments", "keep_alive", "rule_native_ka");
fs.mkdirSync(outDir, { recursive: true });

const sessions = loadDiskSessions(dataDir, { warn: true });
const excludeCodes = loadExcludeList(dataDir, []);
const { kept } = filterSessions(sessions, {
  excludeCodes,
  includeInvalid: false,
  horizonMs: CONFIG.horizonMs,
  keepAliveMs: CONFIG.keepAliveMs,
  coldStartMs: CONFIG.coldStartMs,
});

const kaGrid = [15000, 30000, 60000, 90000];
for (const kaMs of kaGrid) {
  const res = evaluateRuleBaseline(kept, {
    keepAliveMs: kaMs,
    coldStartMs: CONFIG.coldStartMs,
    ignoreSnapshot: true,
  });
  const tag = `${Math.round(kaMs / 1000)}s`;
  fs.writeFileSync(
    path.join(outDir, `rule_hits_${tag}.csv`),
    "\ufeff" + toCsv(RULE_HIT_COLS, res.hits),
  );
  fs.writeFileSync(
    path.join(outDir, `rule_issues_${tag}.csv`),
    "\ufeff" + toCsv(RULE_ISSUE_COLS, res.issues),
  );
  console.log(`Rule KA=${tag}:`, JSON.stringify(res.summary));
}
