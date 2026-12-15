"""Feature construction for browser-side pointer-intent prediction."""

import numpy as np
import pandas as pd

from .config import FUNCTIONS, KNOWN_ROUTE_TPLS


def _series(df: pd.DataFrame, column: str, default):
    """Return a column or an index-aligned default Series."""
    if column in df.columns:
        return df[column]
    return pd.Series(default, index=df.index)


def normalize_route_tpl(route: str) -> str:
    if not isinstance(route, str) or not route.strip():
        return "other"
    r = route.strip().split("?")[0].split("#")[0].rstrip("/")
    if r == "":
        return "/"
    parts = [p.lower() for p in r.split("/") if p]
    if not parts:
        return "/"
    if parts[0] == "books":
        return "/books"
    if parts[0] == "book":
        if len(parts) >= 3 and parts[2] == "reviews":
            return "/book/:id/reviews"
        return "/book/:id"
    if parts[0] == "order":
        return "/order/:id"
    head = "/" + parts[0]
    return head if head in KNOWN_ROUTE_TPLS else "other"


def build_target_fn_lookup(tmap_df: pd.DataFrame):
    smap, gmap = {}, {}
    if tmap_df is None or len(tmap_df) == 0:
        return smap, gmap
    clean = tmap_df.dropna(subset=["target_id", "target_fn"])
    for sid, tid, tfn in zip(
        clean["session_id"].astype(str),
        clean["target_id"].astype(str),
        clean["target_fn"].astype(str),
    ):
        if tfn in FUNCTIONS:
            smap[(sid, tid)] = tfn
            gmap.setdefault(tid, tfn)
    return smap, gmap


def _map_id_to_fn(sids, tids, smap, gmap):
    out = np.empty(len(tids), dtype=object)
    for i, (sid, tid) in enumerate(zip(sids.astype(str), tids.fillna("").astype(str))):
        out[i] = "" if not tid else smap.get((sid, tid), gmap.get(tid, ""))
    return out


def build_feature_matrix(labeled_df: pd.DataFrame, sessions_df: pd.DataFrame, target_map_df: pd.DataFrame):
    """Build the project's ordered feature matrix.

    The transformations match the supplied feature-builder logic. The small
    _series helper only protects optional metadata fields from scalar-default
    errors; when the source columns exist, their values and calculations are
    unchanged.
    """
    df = labeled_df.copy()
    df["session_id"] = df["session_id"].astype(str)
    df["participant_code"] = df["participant_code"].astype(str)
    df["t_ms"] = pd.to_numeric(df["t_ms"], errors="coerce")
    df = df.sort_values(["session_id", "t_ms"]).reset_index(drop=True)

    scols = [c for c in ["session_id", "viewport_w", "viewport_h", "dpr", "input_device"] if c in sessions_df.columns]
    smeta = sessions_df[scols].copy()
    smeta["session_id"] = smeta["session_id"].astype(str)
    df = df.merge(smeta.drop_duplicates("session_id"), on="session_id", how="left")

    vw = pd.to_numeric(_series(df, "viewport_w", 1536.0), errors="coerce").fillna(1536.0).clip(lower=320.0)
    vh = pd.to_numeric(_series(df, "viewport_h", 864.0), errors="coerce").fillna(864.0).clip(lower=320.0)
    diag = np.sqrt(vw.to_numpy(float) ** 2 + vh.to_numpy(float) ** 2)

    dt_ms = pd.to_numeric(df["dt_ms"], errors="coerce").fillna(25.0).clip(1.0, 2000.0).to_numpy(float)
    speed = pd.to_numeric(df["speed"], errors="coerce").fillna(0.0).to_numpy(float)
    speed_norm = speed / diag
    heading_rad = np.deg2rad(pd.to_numeric(df["heading_deg"], errors="coerce").fillna(0.0).to_numpy(float))
    scroll_v = pd.to_numeric(df["scroll_v"], errors="coerce").fillna(0.0)
    hover_ms = pd.to_numeric(df["hover_ms"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
    dom_hover_ms = pd.to_numeric(df["dom_hover_ms"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
    input_device = _series(df, "input_device", "")

    feats = {
        "x_norm": (pd.to_numeric(df["x"], errors="coerce").fillna(0.0) / vw).to_numpy(float),
        "y_norm": (pd.to_numeric(df["y"], errors="coerce").fillna(0.0) / vh).to_numpy(float),
        "vx_norm": (pd.to_numeric(df["vx"], errors="coerce").fillna(0.0) / vw).to_numpy(float),
        "vy_norm": (pd.to_numeric(df["vy"], errors="coerce").fillna(0.0) / vh).to_numpy(float),
        "speed_norm": speed_norm,
        "speed_log": np.log1p(np.clip(speed, 0.0, None)),
        "heading_sin": np.sin(heading_rad),
        "heading_cos": np.cos(heading_rad),
        "dt_ms_log": np.log1p(dt_ms),
        "scroll_v_norm": (scroll_v / vh).to_numpy(float),
        "abs_scroll_v_norm": np.abs((scroll_v / vh).to_numpy(float)),
        "scroll_depth": pd.to_numeric(df["scroll_depth"], errors="coerce").fillna(0.0).to_numpy(float),
        "hover_ms_log": np.log1p(hover_ms),
        "dom_hover_ms_log": np.log1p(dom_hover_ms),
        "is_moving": (speed_norm > 0.02).astype(float),
        "is_mouse": (input_device.astype(str).str.lower() == "mouse").astype(float).to_numpy(),
    }

    tmp = pd.DataFrame({"sid": df["session_id"], "sp": speed_norm, "sc": feats["abs_scroll_v_norm"]})
    g = tmp.groupby("sid", sort=False)
    feats["speed_roll5_mean"] = g["sp"].transform(lambda s: s.rolling(5, min_periods=1).mean()).to_numpy()
    feats["speed_roll12_mean"] = g["sp"].transform(lambda s: s.rolling(12, min_periods=1).mean()).to_numpy()
    feats["speed_roll12_max"] = g["sp"].transform(lambda s: s.rolling(12, min_periods=1).max()).to_numpy()
    feats["accel_norm"] = np.clip(g["sp"].diff().fillna(0.0).to_numpy() / (dt_ms / 1000.0), -20.0, 20.0)
    feats["scroll_roll12_mean"] = g["sc"].transform(lambda s: s.rolling(12, min_periods=1).mean()).to_numpy()

    rtpl = df["route"].map(normalize_route_tpl)
    df["route_tpl"] = rtpl
    for rt in KNOWN_ROUTE_TPLS:
        slug = rt.strip("/").replace("/:id", "_id").replace("/", "_") if rt != "/" else "home"
        feats["route_" + slug] = (rtpl == rt).astype(float).to_numpy()

    cart = pd.to_numeric(df["cart_count"], errors="coerce").fillna(0.0)
    feats["cart_count"] = cart.to_numpy(float)
    feats["cart_nonempty"] = (cart > 0).astype(float).to_numpy()
    fr = pd.to_numeric(df["form_filled_ratio"], errors="coerce")
    feats["form_filled_missing"] = fr.isna().astype(float).to_numpy()
    feats["form_filled_ratio"] = fr.fillna(-1.0).to_numpy(float)
    feats["search_len"] = pd.to_numeric(df["search_len"], errors="coerce").fillna(0.0).to_numpy(float)
    feats["search_focused"] = pd.to_numeric(df["search_focused"], errors="coerce").fillna(0.0).to_numpy(float)

    smap, gmap = build_target_fn_lookup(target_map_df)
    d_norms, cos_arrs, id_fns = [], [], []
    for k in range(1, 6):
        d_norms.append(pd.to_numeric(df[f"d{k}"], errors="coerce").fillna(2.0 * pd.Series(diag)).to_numpy(float) / diag)
        cos_arrs.append(pd.to_numeric(df[f"cos{k}"], errors="coerce").fillna(0.0).to_numpy(float))
        id_fns.append(_map_id_to_fn(df["session_id"], df[f"id{k}"], smap, gmap))

    feats["d1_norm"], feats["d2_norm"] = d_norms[0], d_norms[1]
    feats["d1_d2_gap"] = d_norms[1] - d_norms[0]
    feats["cos1"], feats["cos2"] = cos_arrs[0], cos_arrs[1]
    feats["top1_approach"] = cos_arrs[0] / (d_norms[0] + 0.05)

    h_fn = _map_id_to_fn(df["session_id"], df["hover_id"], smap, gmap)
    dh_fn = _map_id_to_fn(df["session_id"], df["dom_hover_id"], smap, gmap)
    max_h = np.maximum(hover_ms, dom_hover_ms)
    n = len(df)

    for fn in FUNCTIONS:
        sh = fn.replace("fn-", "")
        md, mc, top5, app = np.full(n, 2.0), np.full(n, -1.0), np.zeros(n), np.zeros(n)
        for k in range(5):
            m = id_fns[k] == fn
            if np.any(m):
                top5[m] = 1.0
                md[m] = np.minimum(md[m], d_norms[k][m])
                mc[m] = np.maximum(mc[m], cos_arrs[k][m])
                app[m] = np.maximum(app[m], np.maximum(0.0, cos_arrs[k][m]) / (d_norms[k][m] + 0.05))
        hov = ((h_fn == fn) | (dh_fn == fn)).astype(float)
        feats[f"fn_min_dist_{sh}"] = md
        feats[f"fn_max_cos_{sh}"] = mc
        feats[f"fn_in_top5_{sh}"] = top5
        feats[f"fn_approach_{sh}"] = app
        feats[f"fn_hover_{sh}"] = hov
        feats[f"fn_hover_ms_{sh}"] = np.where(hov > 0.5, np.log1p(max_h), 0.0)
        feats[f"fn_dist_delta_{sh}"] = np.clip(
            pd.Series(md).groupby(df["session_id"], sort=False).diff(4).fillna(0.0).to_numpy(),
            -1.5, 1.5,
        )

    fcols = list(feats.keys())
    if "input_device" not in df.columns:
        df["input_device"] = "unknown"
    keep = [
        "session_id", "participant_code", "t_ms", "route_tpl", "is_task_ui",
        "next_target_fn", "label_valid", "session_valid", "input_device",
    ]
    return pd.concat([df[keep], pd.DataFrame(feats, index=df.index)], axis=1), fcols
