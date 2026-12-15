"""Rule, oracle, Markov, and page-level ASIP-style baseline helpers."""

from collections import Counter, defaultdict
import pandas as pd

from .config import DEFAULT_KEEP_ALIVE_MS
from .features import normalize_route_tpl


def generate_no_prewarm(requests_df):
    return {str(sid): [] for sid in requests_df["session_id"].unique()}


def generate_oracle_prewarms(requests_df, keep_alive_ms=DEFAULT_KEEP_ALIVE_MS, cold_scale=1.0, rtt_ms=0.0):
    out = {}
    for sid, grp in requests_df.groupby("session_id", sort=False):
        g = grp.sort_values("request_t_ms")
        reqs = list(zip(g["request_t_ms"].to_numpy(float), g["fn"].astype(str).to_numpy(), g["cold_start_ms"].to_numpy(float)))
        pws = []
        for idx, (ct, fn, bc) in enumerate(reqs):
            if not any(reqs[j][1] == fn and (ct - reqs[j][0]) <= keep_alive_ms for j in range(idx)):
                pws.append((max(0.0, ct - (bc * cold_scale + rtt_ms + 1.0)), fn, 1.0))
        out[str(sid)] = sorted(pws, key=lambda x: x[0])
    return out


def extract_page_entries(events_df, labeled_df):
    entries = {}
    if events_df is not None and len(events_df) > 0 and "route_tpl" in events_df.columns:
        ev = events_df.copy()
        ev["session_id"] = ev["session_id"].astype(str)
        ev["t_ms"] = pd.to_numeric(ev["t_ms"], errors="coerce")
        for sid, g in ev.dropna(subset=["t_ms"]).sort_values(["session_id", "t_ms"]).groupby("session_id", sort=False):
            prev, seq = None, []
            for t, rr in zip(g["t_ms"].to_numpy(float), g["route_tpl"].fillna("").astype(str)):
                rt = normalize_route_tpl(rr)
                if rt not in ("other", "/start") and rt != prev:
                    seq.append((t, rt))
                    prev = rt
            entries[str(sid)] = seq
    else:
        for sid, g in labeled_df.sort_values(["session_id", "t_ms"]).groupby("session_id", sort=False):
            prev, seq = None, []
            for t, rt in zip(g["t_ms"].to_numpy(float), g["route_tpl"].astype(str)):
                if rt not in ("other", "/start") and rt != prev:
                    seq.append((t, rt))
                    prev = rt
            entries[str(sid)] = seq
    return entries


def fit_markov_transitions(train_reqs_df):
    counts, totals = defaultdict(Counter), Counter()
    for _, g in train_reqs_df.groupby("session_id", sort=False):
        fns = g.sort_values("request_t_ms")["fn"].astype(str).tolist()
        for a, b in zip(fns[:-1], fns[1:]):
            counts[a][b] += 1
            totals[a] += 1
    return {a: {b: cnt / totals[a] for b, cnt in c.items()} for a, c in counts.items()}


def predict_markov_prewarms(test_reqs_df, trans_probs, threshold):
    out = {}
    for sid, g in test_reqs_df.groupby("session_id", sort=False):
        pws = []
        gs = g.sort_values("request_t_ms")
        for rt, fn in zip(gs["request_t_ms"].to_numpy(float), gs["fn"].astype(str)):
            for nfn, p in sorted(trans_probs.get(fn, {}).items(), key=lambda kv: kv[1], reverse=True):
                if nfn != fn and p >= threshold:
                    pws.append((rt + 1.0, nfn, p))
        out[str(sid)] = pws
    return out


def fit_asip_page_probs(train_reqs_df, page_entries):
    vis, hits = Counter(), defaultdict(Counter)
    for sid, g in train_reqs_df.groupby("session_id", sort=False):
        entries = page_entries.get(str(sid), [])
        reqs = list(zip(g["request_t_ms"].to_numpy(float), g["fn"].astype(str).to_numpy()))
        for i, (ts, rt) in enumerate(entries):
            te = entries[i + 1][0] if i + 1 < len(entries) else float("inf")
            vis[rt] += 1
            # Count functions triggered during visit or at outgoing navigation transition.
            for fn in {rfn for r_t, rfn in reqs if ts < r_t <= (te + 100.0)}:
                hits[rt][fn] += 1
    return {rt: {fn: cnt / nv for fn, cnt in hits[rt].items()} for rt, nv in vis.items()}


def predict_asip_prewarms(test_sids, page_entries, page_probs, threshold):
    out = {}
    for sid in test_sids:
        pws = []
        for te, rt in page_entries.get(str(sid), []):
            for fn, p in sorted(page_probs.get(rt, {}).items(), key=lambda kv: kv[1], reverse=True):
                if p >= threshold:
                    pws.append((te, fn, p))
        out[str(sid)] = pws
    return out
