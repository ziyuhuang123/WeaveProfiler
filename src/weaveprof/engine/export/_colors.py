"""Region family classification and the publication palette.

Responsible for: turning a declared region into a semantic family, and families into
distinct, low-saturation hex colours (with CIELAB separation and cross-hue overflow).
Not responsible for: drawing anything, or knowing which panel a colour lands on.
"""

import colorsys
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

PANEL_B_UNOBSERVED_RGB = (232, 236, 241)  # #E8ECF1: active CTA with no probed regions


PANEL_B_WAIT_RGB = (216, 192, 154)  # #D8C09A: calm low-saturation waiting tone


UNOBSERVED_BG = "#EFEFEF"  # soft grey row backdrop for unobserved warps in Panels C/D


ZOOM_ACCENT = "#B81D56"  # crisp publication crimson-magenta for synchronized zoom highlight


ZOOM_FILL = "#FCE7F0"


CLOCK_COLOR = "#7C3AED"


POWER_COLOR = "#B42318"


ASYNC_PIN_COLOR = "#4338CA"


ASYNC_RAIL_BG = "#F4F6F8"


ASYNC_RAIL_EDGE = "#CBD5E1"


_ASYNC_DEPTH_TABLE: tuple[tuple[int, str, str], ...] = (
    (0, "d=0", ASYNC_RAIL_BG),
    (2, "d=1-2", "#C7D2FE"),
    (4, "d=3-4", "#9AA7FB"),
    (6, "d=5-6", "#5B5FE8"),
    (10**9, "d=7+", "#312E81"),
)


ASYNC_DEPTH_STOPS: tuple[tuple[str, str], ...] = tuple(
    (lbl, col) for _, lbl, col in _ASYNC_DEPTH_TABLE
)


# Low-saturation scientific publication palette: max 2 shades per semantic family,
# cross-hue contrast pool for overflow/uncategorized stages, distinct from Panel A navy.
_SEMANTIC_SHADES: dict[str, tuple[str, ...]] = {
    "compute": ("#3B83B8", "#7FB7DC"),
    "load": ("#34804E", "#7BBD92"),
    "epilogue": ("#D89A32", "#E8C07A"),
    "store": ("#C24F3E", "#DF9486"),
    "wait": (
        "#E8D5AE", "#B68344", "#8D9DAE", "#A8B38B", "#B88374", "#A999B6", "#7E5A34",
        "#C8D4DE", "#DFC0C7", "#7B9388", "#7E748D", "#D6B484", "#5E5341", "#9E836D",
    ),
    "barrier": ("#4A5E75", "#8FA3B8"),
    "comm": ("#7A548A", "#AE8CBE"),
    "dispatch": ("#228290", "#6CB7C2"),
    "reduce": ("#94446B", "#62538C"),
}


_FALLBACK_HEX: tuple[str, ...] = (
    "#3B83B8", "#34804E", "#D89A32", "#C24F3E", "#228290", "#7C8F3D", "#7A548A", "#94446B",
    "#62538C", "#4A5E75", "#7FB7DC", "#7BBD92", "#E8C07A", "#AE8CBE", "#6CB7C2", "#DF9486",
    "#CA84A6", "#8FA3B8", "#D6742B", "#488F7A", "#265E8A", "#215C37", "#9C5E1F", "#533566",
    "#175D68", "#8A3828", "#6E2B4C", "#46386B", "#566725", "#364A61", "#5EA0CC", "#5AA273",
    "#DC9E56", "#946CA8", "#469EAB", "#CF7563", "#B2648A", "#7C6FA6", "#9AA958", "#3E7966",
    "#2F6E7E", "#8A6D4A", "#5A7D56", "#785D88",
)


_CATEGORY_ALIASES: dict[str, str] = {
    "compute": "compute", "mma": "compute", "gemm": "compute", "matmul": "compute",
    "math": "compute", "alu": "compute", "dequant": "compute",
    "load": "load", "memory": "load", "copy": "load", "gather": "load", "prefetch": "load",
    "epilogue": "epilogue", "quant": "epilogue", "activation": "epilogue",
    "store": "store", "write": "store", "writeback": "store",
    "wait": "wait", "stall": "wait",
    "barrier": "barrier", "sync": "barrier",
    "comm": "comm", "communication": "comm",
    "dispatch": "dispatch", "sched": "dispatch", "schedule": "dispatch",
    "reduce": "reduce", "reduction": "reduce", "softmax": "reduce",
}


# --- Color palette & word-boundary classification ----------------------------


def _hex_to_rgb_u8(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgb_f(hex_color: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb_u8(hex_color)
    return (r / 255.0, g / 255.0, b / 255.0)


def _rgb_f_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        *(max(0, min(255, round(c * 255))) for c in rgb)
    )


def _synth_non_grey_hex(index: int) -> str:
    hue = (index * 0.6180339887498949 + 0.11) % 1.0
    sat = 0.40 + 0.14 * ((index % 3) / 2.0)
    val = 0.58 + 0.18 * ((index // 3) % 2)
    return _rgb_f_to_hex(colorsys.hsv_to_rgb(hue, sat, val))


def _tokenize_ident(text: str) -> tuple[str, ...]:
    """Identifier tokens, deduplicated in declaration order.

    Order is the contract: `_region_family` returns the first token it recognises, so a
    set here would let the interpreter's hash seed pick the family (and the colour).
    """
    if not text:
        return ()
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw = [t.lower() for t in re.split(r"[^0-9A-Za-z]+", spaced) if t]
    tokens: dict[str, None] = {}
    for tok in raw:
        tokens[tok] = None
        stripped = re.sub(r"\d+$", "", tok)
        if len(stripped) >= 2:
            tokens[stripped] = None
    return tuple(tokens)


_NAME_FAMILY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("barrier", frozenset({"barrier", "bar", "sync", "fence", "gridsync", "ctasync"})),
    ("dispatch", frozenset({
        "dispatch", "scatter", "sched", "scheduler", "route", "routing", "clc",
    })),
    ("comm", frozenset({
        "comm", "pull", "push", "allreduce", "allgather", "alltoall",
        "p2p", "link", "send", "recv", "exchange",
    })),
    ("reduce", frozenset({
        "reduce", "reduction", "combine", "softmax", "cumsum", "scan", "hist", "histogram",
    })),
    ("store", frozenset({"store", "write", "writeback", "drain", "output", "emit"})),
    # `dequant`/`dequantize`/`unpack` MUST precede `quant` so `dequant_quant` -> compute.
    ("compute", frozenset({"dequant", "dequantize", "unpack"})),
    ("epilogue", frozenset({
        "epilogue", "epi", "quant", "quantize", "swiglu", "gelu", "silu", "relu",
        "act", "activation", "scale", "rescale", "post", "postproc",
    })),
    ("load", frozenset({"load", "fetch", "copy", "prefetch", "dma", "tma", "gather", "prefill"})),
    ("compute", frozenset({
        "gemm", "mma", "umma", "wgmma", "kloop", "mainloop", "matmul", "compute", "math",
        "attn", "attention", "conv", "mlp", "qk", "sv", "pv", "score", "backward", "forward",
    })),
    ("wait", frozenset({"wait", "poll", "throttle", "idle"})),
)


_ROLE_FAMILY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("wait", frozenset({"wait", "poll", "stall", "throttle"})),
    ("barrier", frozenset({"barrier", "bar", "sync", "fence"})),
    ("comm", frozenset({
        "comm", "allreduce", "allgather", "alltoall", "p2p", "link", "send", "recv",
    })),
    ("load", frozenset({"load", "loader", "producer", "dma"})),
    ("compute", frozenset({"math", "compute", "consumer", "mma", "dequant"})),
    ("dispatch", frozenset({"dispatch", "sched", "scheduler"})),
    ("epilogue", frozenset({"epilogue", "epi"})),
    ("store", frozenset({"store", "writeback"})),
    ("reduce", frozenset({"reduce", "softmax", "hist", "filter"})),
)


def _region_family(region: Any) -> str | None:
    """Classify a region via explicit `category`, `waiting`, then word-boundary tokens."""
    raw_cat = getattr(region, "category", None)
    if raw_cat is not None and str(raw_cat).strip():
        cat_key = str(raw_cat).strip().lower()
        if cat_key in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[cat_key]
        for tok in _tokenize_ident(cat_key):
            if tok in _CATEGORY_ALIASES:
                return _CATEGORY_ALIASES[tok]

    if bool(getattr(region, "waiting", False)):
        return "wait"

    name_toks = _tokenize_ident(str(getattr(region, "name", "")))
    for fam, vocab in _NAME_FAMILY_RULES:
        if any(tok in vocab for tok in name_toks):
            return fam

    role_toks = _tokenize_ident(str(getattr(region, "role", "") or ""))
    for fam, vocab in _ROLE_FAMILY_RULES:
        if any(tok in vocab for tok in role_toks):
            return fam
    return None


def _srgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert sRGB `[0, 1]^3` to CIELAB (D65) for perceptual color distance."""

    def _lin(c: float) -> float:
        c = max(0.0, min(1.0, float(c)))
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_delta_e(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _is_non_grey_rgb(rgb: tuple[float, float, float]) -> bool:
    return (max(rgb) - min(rgb)) >= 0.08


def _wait_hsl_neighbors() -> list[str]:
    h0, _l0, _s0 = colorsys.rgb_to_hls(*_hex_to_rgb_f(_SEMANTIC_SHADES["wait"][0]))
    out: list[str] = []
    for dh in (0.0, 0.025, -0.025, -0.055, 0.045, -0.085, 0.065):
        for lum in (0.78, 0.56, 0.40, 0.86, 0.30, 0.67):
            for sat in (0.34, 0.22, 0.46):
                rgb = colorsys.hls_to_rgb((h0 + dh) % 1.0, lum, sat)
                if _is_non_grey_rgb(rgb):
                    out.append(_rgb_f_to_hex(rgb))
    return out


def _hue_deg(hex_color: str) -> float:
    return colorsys.rgb_to_hls(*_hex_to_rgb_f(hex_color))[0] * 360.0


def _hue_dist_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _has_neighbor_clash(
    fam: str | None,
    lab: tuple[float, float, float],
    hue: float,
    nbs: Sequence[int],
    families: Sequence[str | None],
    labs: Mapping[int, tuple[float, float, float]],
    hues: Mapping[int, float],
) -> bool:
    min_h = 22.0 if fam == "wait" else 38.0
    min_l = 14.0 if fam == "wait" else 18.0
    for j in nbs:
        if (fam == "wait") == (families[j] == "wait"):
            if _hue_dist_deg(hue, hues[j]) < min_h and abs(lab[0] - labs[j][0]) < min_l:
                return True
    return False


def _region_hex_colours(regions: Sequence[Any]) -> list[str]:
    """Assign distinct muted non-grey colors with max-2-per-family cap & cross-hue separation."""
    n_tot = len(regions)
    if n_tot == 0:
        return []
    min_de = 18.0 if n_tot <= 10 else (15.5 if n_tot <= 20 else (13.0 if n_tot <= 30 else 10.0))
    families = [_region_family(r) for r in regions]
    fam_seen: dict[str, int] = {}
    primary, overflow, waits = [], [], []
    for i, fam in enumerate(families):
        if fam == "wait":
            waits.append(i)
        elif fam is not None and fam_seen.get(fam, 0) < 2:
            primary.append(i)
            fam_seen[fam] = fam_seen.get(fam, 0) + 1
        else:
            overflow.append(i)
    synth_pool = [_synth_non_grey_hex(k) for k in range(max(64, n_tot * 3))]
    wait_cands = list(_SEMANTIC_SHADES["wait"]) + _wait_hsl_neighbors() + list(_FALLBACK_HEX)
    chosen_hex, used_hex = [""] * n_tot, set()
    labs: dict[int, tuple[float, float, float]] = {}
    hues: dict[int, float] = {}
    used_fam: dict[str, int] = {}

    for idx in primary + overflow + waits:
        fam = families[idx]
        use_primary = fam is not None and fam != "wait" and used_fam.get(fam, 0) < 2
        if fam == "wait":
            cands = wait_cands + synth_pool
        elif use_primary:
            cands = list(_SEMANTIC_SHADES[fam][:2]) + list(_FALLBACK_HEX) + synth_pool
        else:
            cands = list(_FALLBACK_HEX) + synth_pool

        nbs = [j for j in (idx - 1, idx + 1) if 0 <= j < n_tot and j in labs]
        nbs_nw = [j for j in nbs if families[j] != "wait"]
        prev_nw = (idx - 1) if (idx - 1) in labs and families[idx - 1] != "wait" else None
        picked: tuple[str, tuple[float, float, float], float] | None = None
        for strict in (True, False):
            seen: set[str] = set()
            pool: list[tuple[float, str, tuple[float, float, float], float]] = []
            for rank, cand in enumerate(cands):
                if cand in used_hex or cand in seen:
                    continue
                seen.add(cand)
                rgb = _hex_to_rgb_f(cand)
                if not _is_non_grey_rgb(rgb):
                    continue
                lab = _srgb_to_lab(rgb)
                min_all = min(_lab_delta_e(lab, p) for p in labs.values()) if labs else 60.0
                if labs and min_all < min_de:
                    continue
                h = _hue_deg(cand)
                if strict and nbs and _has_neighbor_clash(fam, lab, h, nbs, families, labs, hues):
                    continue
                if fam == "wait" or (use_primary and rank < 2) or not nbs_nw:
                    picked = (cand, lab, h)
                    break
                # Score overflow/fallback stages by neighbor contrast + warm/cool complementarity.
                min_nb = min(_lab_delta_e(lab, labs[j]) for j in nbs_nw)
                temp_bonus = 0.0
                if prev_nw is not None and 42.0 <= lab[0] <= 70.0:
                    ph = hues[prev_nw]
                    if (120.0 <= ph <= 270.0) and (h <= 65.0 or h >= 340.0):
                        temp_bonus = 24.0
                    elif (ph <= 65.0 or ph >= 340.0) and (120.0 <= h <= 270.0):
                        temp_bonus = 18.0
                tier_pen = 0.0 if rank < 10 else 45.0
                score = 0.5 * min_nb + 0.5 * min_all + temp_bonus - tier_pen - 0.6 * rank
                pool.append((score, cand, lab, h))
                if len(pool) >= 12:
                    break
            if picked is not None:
                break
            if pool:
                _, cand, lab, h = max(pool, key=lambda item: item[0])
                picked = (cand, lab, h)
                break

        if picked is None:
            best_d = -1.0
            for cand in cands:
                if cand in used_hex or not _is_non_grey_rgb(rgb := _hex_to_rgb_f(cand)):
                    continue
                lab = _srgb_to_lab(rgb)
                d = min(_lab_delta_e(lab, p) for p in labs.values()) if labs else 999.0
                if d > best_d:
                    best_d, picked = d, (cand, lab, _hue_deg(cand))
            if picked is None:
                k = n_tot
                while (cand := _synth_non_grey_hex(k)) in used_hex:
                    k += 1
                picked = (cand, _srgb_to_lab(_hex_to_rgb_f(cand)), _hue_deg(cand))

        cand, lab, h = picked
        used_hex.add(cand)
        labs[idx], hues[idx], chosen_hex[idx] = lab, h, cand
        if fam is not None and fam != "wait":
            used_fam[fam] = used_fam.get(fam, 0) + 1
    return chosen_hex


def _colours(n: int) -> list[tuple[float, float, float]]:
    used: set[str] = set()
    out: list[tuple[float, float, float]] = []
    synth_idx = 0
    for i in range(n):
        hex_c = _FALLBACK_HEX[i] if i < len(_FALLBACK_HEX) and _FALLBACK_HEX[i] not in used else ""
        while not hex_c or hex_c in used:
            hex_c = _synth_non_grey_hex(synth_idx)
            synth_idx += 1
        used.add(hex_c)
        out.append(_hex_to_rgb_f(hex_c))
    return out


def _region_colours(regions_or_probe: Any) -> list[tuple[float, float, float]]:
    regions = getattr(regions_or_probe, "regions", regions_or_probe)
    return [_hex_to_rgb_f(h) for h in _region_hex_colours(regions)]


def _depth_color(depth: int) -> str:
    for limit, _lbl, col in _ASYNC_DEPTH_TABLE:
        if depth <= limit:
            return col
    return _ASYNC_DEPTH_TABLE[-1][2]
