"""Shapes in 3D ray-traced through a grid of bricks (prototype).

All the shapes, in any plane (parallel or not), go into one uniform 3D grid
of bricks. Each brick lists the shapes that pass through it: whether the
projection of the brick center onto the shape's plane is inside (even-odd),
and the edges near the brick.

One box around the grid is drawn (its back faces: one fragment per pixel).
Each fragment walks the bricks along its view ray, front to back. In a
brick, each shape contributes where the ray hits its plane (fill), or passes
near an edge (stroke), if that point of the ray is in the brick. The
contributions of a brick are sorted by depth, so crossing shapes composite
in the right order; the walk stops once the pixel is opaque.
"""

from __future__ import annotations

import numpy as np
from vispy import gloo
from vispy.visuals import Visual
from vispy.visuals.filters import Alpha

from napari._vispy.visuals.shapes_tiles import (
    _box_template,
    _matrix,
    _project,
    edge_kinds,
    flatten,
)

_TEX_WIDTH = 4096
_BRICKS = 32  # along the longest side
_MAX_K = 16  # contributions sorted per brick
_PAD = 0.05  # room around the shapes for edits (of their size)

_VERT = """
uniform vec3 u_lo;
uniform vec3 u_hi;
uniform mat4 u_vis_to_render;
attribute vec2 a_corner;
void main() {
    float k = a_corner.x;
    float u = (k < 0.5 || k > 2.5) ? 1.0 : 0.0;
    float v = k < 1.5 ? 1.0 : 0.0;
    vec3 pos = mix(u_lo, u_hi, vec3(u, v, a_corner.y));
    gl_Position = u_vis_to_render * vec4(pos, 1.0);
}
"""

_FRAG = """
uniform sampler2D u_data;
uniform vec2 u_tex_shape;
uniform sampler2D u_bricks;
uniform vec2 u_bricks_shape;
uniform vec3 u_g0;
uniform float u_b;
uniform vec3 u_n;
// relative to the anchor (the center of the grid): visual - anchor <->
// framebuffer - the anchor's
uniform mat4 u_fb_to_vis;
uniform mat4 u_vis_to_fb;
uniform vec3 u_fb_anchor;
uniform float u_dz;
uniform float u_opacity;
uniform float u_margin;  // of the lists, beyond the half widths
// coarse level: entries in each block of 4x4x4 bricks (empty: skipped)
uniform sampler2D u_coarse;
uniform vec2 u_coarse_shape;
uniform vec3 u_nc;

const int MAX_K = %(max_k)d;

// u_data: shapes (5 texels: origin, half width; x axis, closed; y axis,
// reach; fill; edge), segments (ax, ay, bx, by, in the shape's plane),
// entries (2 texels: +-(shape + 1) (negative: the reference point is
// inside), first segment, segments; the reference point in the plane)
vec4 fetch(float i) {
    float row = floor(i / u_tex_shape.x);
    float col = i - row * u_tex_shape.x;
    return texture2D(u_data, (vec2(col, row) + 0.5) / u_tex_shape);
}

vec3 from_fb(vec3 d) {
    vec4 q = u_fb_to_vis * vec4(d, 1.0);
    return q.xyz / q.w;
}

float orient(vec2 a, vec2 b, vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

vec3 g_dn;
vec3 g_df;
float g_tf;
float px_at(float t) {
    return length(g_dn + (t / g_tf) * (g_df - g_dn));
}

void main() {
    // the ray from the depth of the anchor (t = 0), relative to it
    vec2 px = gl_FragCoord.xy - u_fb_anchor.xy;
    vec3 ro = from_fb(vec3(px, 0.0));
    vec3 fa = from_fb(vec3(px, u_dz));
    vec3 rd = (fa - ro) * sign(u_dz);
    float tf = length(rd);
    rd /= tf;
    g_tf = tf * sign(u_dz);
    g_dn = from_fb(vec3(px + vec2(1.0, 0.0), 0.0)) - ro;
    g_df = from_fb(vec3(px + vec2(1.0, 0.0), u_dz)) - fa;
    // between the near and far planes
    float t_near = dot(from_fb(vec3(px, -1.0 - u_fb_anchor.z)) - ro, rd);
    float t_far = dot(from_fb(vec3(px, 1.0 - u_fb_anchor.z)) - ro, rd);

    // the ray in bricks, and its part in the grid
    vec3 o = (ro - u_g0) / u_b;
    vec3 d = rd / u_b;
    float t0 = t_near;
    float t1 = t_far;
    for (int ax = 0; ax < 3; ax++) {
        float oa = ax == 0 ? o.x : ax == 1 ? o.y : o.z;
        float da = ax == 0 ? d.x : ax == 1 ? d.y : d.z;
        float na = ax == 0 ? u_n.x : ax == 1 ? u_n.y : u_n.z;
        if (abs(da) < 1e-20) {
            if (oa < 0.0 || oa > na) discard;
        } else {
            float ta = -oa / da;
            float tb = (na - oa) / da;
            t0 = max(t0, min(ta, tb));
            t1 = min(t1, max(ta, tb));
        }
    }
    if (t0 >= t1) discard;
    vec3 c = clamp(floor(o + t0 * d), vec3(0.0), u_n - 1.0);
    vec3 st = vec3(d.x >= 0.0 ? 1.0 : -1.0, d.y >= 0.0 ? 1.0 : -1.0,
                   d.z >= 0.0 ? 1.0 : -1.0);
    vec3 inv = 1.0 / max(abs(d), vec3(1e-20));
    vec3 tm = ((c + max(st, 0.0)) - o) * st * inv;
    float t_in = t0;
    vec4 acc = vec4(0.0);
    float t_hit = 1e30;
    // the nearest MAX_K contributions of the brick, sorted as they come
    // (one more slot: the overflow is merged under the last one)
    vec4 col[MAX_K + 1];
    float tk[MAX_K + 1];
    float sk[MAX_K + 1];
    vec3 cblk = vec3(-1.0);
    float coarse_n = 0.0;
    for (int it = 0; it < 2048; it++) {
        // the block of 4x4x4 bricks: empty, jump past it
        vec3 blk = floor(c * 0.25);
        if (blk != cblk) {
            cblk = blk;
            coarse_n = texture2D(u_coarse, (vec2(blk.x, blk.y + u_nc.y * blk.z)
                + 0.5) / u_coarse_shape).x;
        }
        if (coarse_n < 0.5) {
            vec3 b_lo = blk * 4.0;
            vec3 b_hi = b_lo + 4.0;
            vec3 face = mix(b_lo, b_hi, max(st, 0.0));
            vec3 te = (face - o) * st * inv;
            float t_exit = min(min(te.x, te.y), te.z);
            if (t_exit >= t1) break;
            vec3 q = clamp(floor(o + t_exit * d), b_lo, b_hi - 1.0);
            if (te.x <= te.y && te.x <= te.z) {
                q.x = st.x > 0.0 ? b_hi.x : b_lo.x - 1.0;
            } else if (te.y <= te.z) {
                q.y = st.y > 0.0 ? b_hi.y : b_lo.y - 1.0;
            } else {
                q.z = st.z > 0.0 ? b_hi.z : b_lo.z - 1.0;
            }
            c = q;
            if (any(lessThan(c, vec3(0.0))) || any(greaterThanEqual(c, u_n))) break;
            tm = ((c + max(st, 0.0)) - o) * st * inv;
            t_in = t_exit;
            continue;
        }
        float t_out = min(min(tm.x, tm.y), min(tm.z, t1));
        vec4 bk = texture2D(u_bricks,
            (vec2(c.x, c.y + u_n.y * c.z) + 0.5) / u_bricks_shape);
        int nk = 0;
        float cnt = floor(bk.y + 0.5);
        for (int e = 0; e < 256; e++) {
            if (float(e) >= cnt) break;
            float ei = bk.x + 2.0 * float(e);
            vec4 ent = fetch(ei);
            float shape = floor(abs(ent.x) + 0.5) - 1.0;
            float sh = 5.0 * shape;
            vec4 s0 = fetch(sh);
            vec4 s1 = fetch(sh + 1.0);
            vec4 s2 = fetch(sh + 2.0);
            vec3 O = s0.xyz;
            vec3 UX = s1.xyz;
            vec3 UY = s2.xyz;
            vec3 N = cross(UX, UY);
            float hw0 = s0.w;
            float dn = dot(N, rd);
            float tp = abs(dn) > 1e-9 ? dot(N, O - ro) / dn : 1e30;
            bool home = tp >= t_in && tp < t_out;
            if (!home) {
                // the ray in the brick, all on one side of the plane, too
                // far for a stroke
                float s_in = dot(N, ro + t_in * rd - O);
                float s_out = dot(N, ro + t_out * rd - O);
                float px_far = px_at(t_out);
                if (s_in * s_out > 0.0
                    && min(abs(s_in), abs(s_out)) > hw0 + px_far) continue;
            }
            vec4 fill = fetch(sh + 3.0);
            vec4 edge = fetch(sh + 4.0);
            fill.a *= u_opacity;
            edge.a *= u_opacity;
            bool do_fill = home && s1.w > 0.5 && fill.a > 0.0;
            bool do_stroke = hw0 > 0.0 && edge.a > 0.0;
            if (!do_fill && !do_stroke) continue;
            float pxs = px_at(home ? tp : 0.5 * (t_in + t_out));
            float hw = max(hw0, 0.5 * pxs);
            vec3 rel = ro - O;
            vec3 rop = vec3(dot(rel, UX), dot(rel, UY), dot(rel, N));
            vec3 rdp = vec3(dot(rd, UX), dot(rd, UY), dn);
            vec2 p = rop.xy + tp * rdp.xy;
            vec2 ref = fetch(ei + 1.0).xy;
            bool inside = ent.x < 0.0;
            float d2p = 1e30;
            float dray = 1e30;
            float tray = 0.0;
            float seg0 = floor(ent.y + 0.5);
            float n_seg = floor(ent.z + 0.5);
            for (int k = 0; k < 4096; k++) {
                if (float(k) >= n_seg) break;
                vec4 ab = fetch(seg0 + float(k));
                vec2 a = ab.xy;
                vec2 b = ab.zw;
                vec2 ev = b - a;
                float ee = max(dot(ev, ev), 1e-30);
                if (do_fill) {
                    if (((orient(a, b, ref) > 0.0) != (orient(a, b, p) > 0.0))
                        && ((orient(ref, p, a) > 0.0)
                            != (orient(ref, p, b) > 0.0))) {
                        inside = !inside;
                    }
                    vec2 pa = p - a;
                    vec2 dv = pa - clamp(dot(pa, ev) / ee, 0.0, 1.0) * ev;
                    d2p = min(d2p, dot(dv, dv));
                }
                if (do_stroke) {
                    vec3 A = vec3(a, 0.0);
                    vec3 E = vec3(ev, 0.0);
                    vec3 w0 = rop - A;
                    float re = dot(rdp, E);
                    float den = ee - re * re;
                    float sq = den > 1e-9 * ee
                        ? clamp((dot(E, w0) - re * dot(rdp, w0)) / den, 0.0, 1.0)
                        : 0.0;
                    vec3 q = A + sq * E;
                    float t = dot(q - rop, rdp);
                    float dist = length(rop + t * rdp - q);
                    // a point of the stroke at the plane: the brick of the
                    // plane hit (with the fill); else the brick of t
                    // (within the margin: that brick lists this edge)
                    bool at_plane = abs(t - tp) <= u_margin;
                    bool mine = at_plane ? home : (t >= t_in && t < t_out);
                    if (mine && dist < dray) {
                        dray = dist;
                        tray = t;
                    }
                }
            }
            float fill_a = 0.0;
            if (do_fill) {
                float dd = sqrt(d2p);
                fill_a = fill.a * clamp(0.5 - (inside ? -dd : dd) / pxs, 0.0, 1.0);
            }
            float edge_a = 0.0;
            if (do_stroke) {
                float pe = px_at(tray);
                float hwe = max(hw0, 0.5 * pe);
                edge_a = edge.a * min(hw0 / hwe, 1.0)
                    * clamp(0.5 - (dray - hwe) / pe, 0.0, 1.0);
            }
            float a = edge_a + (1.0 - edge_a) * fill_a;
            if (a <= 0.0) continue;
            vec3 rgb = edge_a * edge.rgb + (1.0 - edge_a) * fill_a * fill.rgb;
            float tt = fill_a > 0.0 ? tp : tray;
            // insert by depth (ties: the shape on top first)
            int j = nk;
            for (int jj = 0; jj < MAX_K; jj++) {
                if (j <= 0) break;
                if (!(tk[j - 1] > tt || (tk[j - 1] == tt && sk[j - 1] < shape)))
                    break;
                col[j] = col[j - 1];
                tk[j] = tk[j - 1];
                sk[j] = sk[j - 1];
                j--;
            }
            col[j] = vec4(rgb, a);
            tk[j] = tt;
            sk[j] = shape;
            nk++;
            if (nk > MAX_K) {
                // full: the farthest two as one (the last under the other)
                col[MAX_K - 1] += (1.0 - col[MAX_K - 1].a) * col[MAX_K];
                nk = MAX_K;
            }
        }

        // composite
        for (int i = 0; i < MAX_K; i++) {
            if (i >= nk) break;
            acc.rgb += (1.0 - acc.a) * col[i].rgb;
            acc.a += (1.0 - acc.a) * col[i].a;
            t_hit = min(t_hit, tk[i]);
        }
        if (acc.a > 0.998 || t_out >= t1) break;
        if (tm.x <= tm.y && tm.x <= tm.z) {
            c.x += st.x;
            tm.x += inv.x;
        } else if (tm.y <= tm.z) {
            c.y += st.y;
            tm.y += inv.y;
        } else {
            c.z += st.z;
            tm.z += inv.z;
        }
        if (any(lessThan(c, vec3(0.0))) || any(greaterThanEqual(c, u_n))) break;
        t_in = t_out;
    }
    if (acc.a <= 1.0 / 512.0) discard;
    gl_FragColor = vec4(acc.rgb / acc.a, acc.a);
    vec4 hit = u_vis_to_fb * vec4(ro + t_hit * rd, 1.0);
    gl_FragDepth = 0.5 * (hit.z / hit.w + u_fb_anchor.z) + 0.5;
}
"""


def _frag():
    return _FRAG % {'max_k': _MAX_K}


def _expand3(lo, hi):
    """All the integer points of the boxes lo..hi (inclusive): (item, ijk)."""
    dims = np.maximum(hi - lo + 1, 0)
    cnt = dims.prod(1)
    item = np.repeat(np.arange(len(lo)), cnt)
    local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    dx, dy = dims[item, 0], dims[item, 1]
    ijk = np.column_stack([local % dx, (local // dx) % dy, local // (dx * dy)])
    return item, lo[item] + ijk


def _seg_dist3(c, a, b):
    e = b - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(((c - a) * e).sum(1) / ee, 0, 1)
    return np.linalg.norm(c - a - t[:, None] * e, axis=1)


def make_grid(v3, hw, margin_frac=0.125, n_long=_BRICKS):
    """Bricks (size b, from g0, n along x, y, z) around points v3, with
    room for edits (_PAD)."""
    lo3, hi3 = v3.min(0), v3.max(0)
    size = float((hi3 - lo3).max()) or 1.0
    pad = _PAD * size
    b = size / n_long
    # (at least the widest stroke: see the ownership of strokes in _FRAG)
    margin = max(margin_frac * b, 2.0 * float(np.max(hw, initial=0.0)))
    rmax = float(np.max(hw, initial=0.0)) + margin
    g0 = lo3 - pad - rmax - 1e-6 * size
    n = np.maximum(
        np.ceil((hi3 + pad + rmax + 1e-6 * size - g0) / b), 1
    ).astype(np.int64)
    return {'g0': g0, 'b': b, 'n': n, 'margin': margin}


def build_bricks(shapes, grid, rect=None):
    """The lists of the bricks of rect.

    shapes: dict of per-shape arrays (draw order, bottom first): o, ux, uy
    (n, 3): origin and axes of the plane; paths (list of (m, 2), in the
    plane); closed, hw; ids: the index of each (default: 0..n-1). grid: see
    make_grid; rect: (lo, hi) bricks (inclusive, (3,) each; None: all).
    The shapes must include all those within reach of rect.
    """
    o, ux, uy = shapes['o'], shapes['ux'], shapes['uy']
    nrm = np.cross(ux, uy)
    closed, hw = shapes['closed'], shapes['hw']
    verts, lengths = flatten(shapes['paths'])
    n_s = len(lengths)
    ids = shapes.get('ids')
    ids = np.arange(n_s) if ids is None else np.asarray(ids, np.int64)
    g0, b, n, margin = grid['g0'], grid['b'], grid['n'], grid['margin']
    rlo, rhi = (np.zeros(3, np.int64), n - 1) if rect is None else rect
    reach = hw + margin
    half = 0.5 * np.sqrt(3) * b
    empty = {
        'segs': np.zeros((0, 4), np.float32),
        'ent': tuple(np.zeros(0, t) for t in (int, int, bool, int, int))
        + (np.zeros((0, 2)),),
    }
    if not len(verts):
        return empty
    kind = edge_kinds(verts, lengths, closed)
    sid = np.repeat(np.arange(n_s), lengths)
    first = np.cumsum(lengths) - lengths
    nxt = np.arange(1, len(verts) + 1)
    nxt[first + lengths - 1] = first
    v3 = o[sid] + verts[:, :1] * ux[sid] + verts[:, 1:] * uy[sid]

    # --- edges (stroked; fill-only bridge pairs cancel) -> bricks nearby
    e = np.flatnonzero(kind > 1.5)
    a3, b3 = v3[e], v3[nxt[e]]
    r = reach[sid[e]] + half
    elo = np.floor((np.minimum(a3, b3) - r[:, None] - g0) / b).astype(np.int64)
    ehi = np.floor((np.maximum(a3, b3) + r[:, None] - g0) / b).astype(np.int64)
    elo, ehi = np.maximum(elo, rlo), np.minimum(ehi, rhi)
    item, ijk = _expand3(elo, ehi)
    cen = g0 + (ijk + 0.5) * b
    ok = _seg_dist3(cen, a3[item], b3[item]) <= r[item]
    item, ijk = item[ok], ijk[ok]
    brick_e = (ijk[:, 2] * n[1] + ijk[:, 1]) * n[0] + ijk[:, 0]
    pe = e[item]

    # --- closed shapes -> the bricks their plane crosses (inside refs)
    cl = np.flatnonzero(closed & (lengths > 2))
    slo, shi = _boxes(v3, lengths)
    qlo = np.maximum(np.floor((slo[cl] - g0) / b).astype(np.int64), rlo)
    qhi = np.minimum(np.floor((shi[cl] - g0) / b).astype(np.int64), rhi)
    item2, ijk2 = _expand3(qlo, qhi)
    k2 = cl[item2]
    cen2 = g0 + (ijk2 + 0.5) * b
    dpl = np.abs(((cen2 - o[k2]) * nrm[k2]).sum(1))
    ok = dpl <= 0.5 * b * np.abs(nrm[k2]).sum(1)
    k2, ijk2 = k2[ok], ijk2[ok]
    brick_s = (ijk2[:, 2] * n[1] + ijk2[:, 1]) * n[0] + ijk2[:, 0]

    # --- entries: (brick, shape by id), segments sorted with them
    key_e = brick_e * n_s + sid[pe]
    key_s = brick_s * n_s + k2
    keys = np.unique(np.concatenate([key_e, key_s]))
    ent_brick, ent_local = keys // n_s, keys % n_s
    # (by brick, then by id)
    order = np.lexsort((ids[ent_local], ent_brick))
    keys, ent_brick, ent_local = (
        keys[order],
        ent_brick[order],
        ent_local[order],
    )
    by_key = np.argsort(key_e, kind='stable')
    pe, key_e = pe[by_key], key_e[by_key]
    pos = np.searchsorted(key_e, keys)
    cnt = np.searchsorted(key_e, keys, side='right') - pos
    # the reference point: the brick center projected onto the plane
    ijk_e = np.column_stack(
        [
            ent_brick % n[0],
            (ent_brick // n[0]) % n[1],
            ent_brick // (n[0] * n[1]),
        ]
    )
    cen_e = g0 + (ijk_e + 0.5) * b
    rel = cen_e - o[ent_local]
    ref = np.column_stack(
        [(rel * ux[ent_local]).sum(1), (rel * uy[ent_local]).sum(1)]
    )
    inside = np.zeros(len(keys), bool)
    fe = np.flatnonzero(kind > 0)
    fa, fb = verts[fe], verts[nxt[fe]]
    fs = sid[fe]
    by_shape = np.argsort(ent_local, kind='stable')
    bounds = np.searchsorted(ent_local[by_shape], np.arange(n_s + 1))
    ebounds = np.searchsorted(fs, np.arange(n_s + 1))
    for k in np.flatnonzero(closed):
        sel = by_shape[bounds[k] : bounds[k + 1]]
        if not len(sel):
            continue
        A, B = fa[ebounds[k] : ebounds[k + 1]], fb[ebounds[k] : ebounds[k + 1]]
        p = ref[sel]
        ay, by_ = A[None, :, 1], B[None, :, 1]
        py = p[:, None, 1]
        cross = (ay > py) != (by_ > py)
        with np.errstate(divide='ignore', invalid='ignore'):
            x = A[None, :, 0] + (py - ay) * (B[None, :, 0] - A[None, :, 0]) / (
                by_ - ay
            )
        inside[sel] = ((cross & (x > p[:, None, 0])).sum(1) & 1).astype(bool)
    keep = inside | (cnt > 0)
    ent_brick, ent_local = ent_brick[keep], ent_local[keep]
    pos, cnt, ref, inside = pos[keep], cnt[keep], ref[keep], inside[keep]
    segs = np.hstack([verts[pe], verts[nxt[pe]]]).astype(np.float32)
    return {
        'segs': segs,
        'ent': (ent_brick, ids[ent_local], inside, pos, cnt, ref),
    }


def _boxes(v3, lengths):
    """(lo, hi) of the runs of points (lengths each; empty: inf, -inf)."""
    lo = np.full((len(lengths), 3), np.inf)
    hi = np.full((len(lengths), 3), -np.inf)
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        lo[ne] = np.minimum.reduceat(v3, first, axis=0)
        hi[ne] = np.maximum.reduceat(v3, first, axis=0)
    return lo, hi


def _gather(planes):
    """Per-shape arrays of all the stacks (in order), and their sources."""
    cols = {k: [] for k in ('o', 'ux', 'uy', 'closed', 'hw', 'fill', 'edge')}
    paths, sources = [], []
    for _key, matrix, data in planes:
        m = np.asarray(matrix, np.float64)
        ps = data['paths']
        k = len(ps)
        z = data.get('z')
        z = np.zeros(k) if z is None else np.asarray(z, np.float64)
        org = (m @ np.column_stack([np.zeros((k, 2)), z, np.ones(k)]).T).T
        cols['o'].append(org[:, :3] / org[:, 3:])
        cols['ux'].append(np.tile(m[:3, 0], (k, 1)))
        cols['uy'].append(np.tile(m[:3, 1], (k, 1)))
        cols['closed'].append(np.asarray(data['closed'], bool).reshape(-1))
        cols['hw'].append(
            np.asarray(data['edge_width'], np.float64).reshape(-1) / 2
        )
        cols['fill'].append(
            np.asarray(data['fill_color'], np.float32).reshape(-1, 4)
        )
        cols['edge'].append(
            np.asarray(data['edge_color'], np.float32).reshape(-1, 4)
        )
        paths += [np.asarray(q, np.float64).reshape(-1, 2) for q in ps]
        src = data.get('sources')
        sources += list(src) if src is not None else [None] * k
    if not paths:
        return None
    sh = {k: np.concatenate(v) for k, v in cols.items()}
    sh['paths'] = paths
    sh['sources'] = sources
    return sh


def _aabb(sh, ks):
    """Bounding boxes (3D) of shapes ks (lo, hi: (n, 6)) and their points."""
    ks = np.asarray(ks, np.int64)
    verts, lengths = flatten([sh['paths'][k] for k in ks])
    sid = ks[np.repeat(np.arange(len(ks)), lengths)]
    o, ux, uy = sh['o'], sh['ux'], sh['uy']
    v3 = o[sid] + verts[:, :1] * ux[sid] + verts[:, 1:] * uy[sid]
    lo, hi = _boxes(v3, lengths)
    return np.hstack([lo, hi]), v3


def _subset(sh, ks):
    out = {k: sh[k][ks] for k in ('o', 'ux', 'uy', 'closed', 'hw')}
    out['paths'] = [sh['paths'][k] for k in ks]
    out['ids'] = ks
    return out


class ShapesBricksVisual(Visual):
    """Shapes in any planes, ray-traced through 3D bricks (prototype)."""

    def __init__(self) -> None:
        super().__init__(vcode=_VERT, fcode=_frag())
        self._corner_vbo = gloo.VertexBuffer(_box_template())
        self._draw_mode = 'triangles'
        p = self.shared_program
        p['a_corner'] = self._corner_vbo
        p['u_opacity'] = 1.0
        self.set_gl_state('translucent', depth_test=True)
        self._n = 0
        self._box = None
        self._anchor = np.zeros(3)
        self._sh = None
        self._grid = None
        self.stats = {}
        self.last_edit = None  # ('full' or 'incremental', bricks rebuilt)
        self._cap = 0
        self._top = 0
        self._rows = 0
        self._d = np.zeros((0, 4), np.float32)
        self._bricks = np.zeros((0, 4), np.float32)
        self._tex = self._tex_bricks = self._tex_coarse = None
        self.freeze()

    # --- data

    def set_planes(self, planes):
        """Same input as ShapesTilesVisual.set_planes. Edits of a few shapes
        (by their sources) rebuild only the bricks around them."""
        sh = _gather(planes)
        if sh is None:
            self._n = 0
            self._sh = None
            self.update()
            return
        if not self._try_incremental(sh):
            self._full(sh)
        self.update()

    def _full(self, sh):
        all_k = np.arange(len(sh['paths']))
        sh['aabb'], v3 = _aabb(sh, all_k)
        grid = make_grid(v3, sh['hw'])
        out = build_bricks(_subset(sh, np.arange(len(sh['paths']))), grid)
        n = grid['n']
        self._grid = grid
        self._sh = sh
        self._anchor = grid['g0'] + 0.5 * n * grid['b']
        n_s = len(sh['paths'])
        self._cap = n_s + max(64, n_s // 4)
        self._top = 5 * self._cap
        need = self._top + len(out['segs']) + 2 * len(out['ent'][0])
        self._rows = -(-int(need * 1.5) // _TEX_WIDTH) + 1
        self._d = np.zeros((self._rows * _TEX_WIDTH, 4), np.float32)
        self._bricks = np.zeros((n[2] * n[1] * n[0], 4), np.float32)
        self._write_shapes(np.arange(n_s), upload=False)
        self._append(out, (np.zeros(3, np.int64), n - 1), upload=False)
        p = self.shared_program
        self._tex = gloo.Texture2D(
            self._d.reshape(self._rows, _TEX_WIDTH, 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        p['u_data'] = self._tex
        p['u_tex_shape'] = (_TEX_WIDTH, self._rows)
        self._tex_bricks = gloo.Texture2D(
            self._bricks.reshape(n[2] * n[1], n[0], 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        p['u_bricks'] = self._tex_bricks
        p['u_bricks_shape'] = (float(n[0]), float(n[2] * n[1]))
        self._tex_coarse = None
        self._upload_coarse()
        p['u_margin'] = float(grid['margin'])
        p['u_g0'] = (grid['g0'] - self._anchor).astype(np.float32)
        p['u_b'] = float(grid['b'])
        p['u_n'] = n.astype(np.float32)
        lo = grid['g0']
        hi = grid['g0'] + n * grid['b']
        p['u_lo'] = (lo - self._anchor).astype(np.float32)
        p['u_hi'] = (hi - self._anchor).astype(np.float32)
        self._box = (lo, hi)
        self._n = n_s
        self.last_edit = ('full', len(self._bricks))
        self._stats()

    def _stats(self):
        cnt = self._bricks[:, 1]
        self.stats = {
            'grid': tuple(self._grid['n'].tolist()),
            'entries': int(cnt.sum()),
            'texels': int(self._top),
            'max_per_brick': int(cnt.max(initial=0)),
            'over_max_k': int((cnt > _MAX_K).sum()),
        }

    def _write_shapes(self, ks, upload=True):
        ks = np.asarray(ks, np.int64)
        if not len(ks):
            return
        sh = self._sh
        tab = self._d[: 5 * self._cap].reshape(self._cap, 5, 4)
        tab[ks, 0, :3] = sh['o'][ks] - self._anchor
        tab[ks, 0, 3] = sh['hw'][ks]
        tab[ks, 1, :3] = sh['ux'][ks]
        tab[ks, 1, 3] = sh['closed'][ks]
        tab[ks, 2, :3] = sh['uy'][ks]
        tab[ks, 2, 3] = sh['hw'][ks] + self._grid['margin']
        tab[ks, 3] = sh['fill'][ks]
        tab[ks, 4] = sh['edge'][ks]
        if upload:
            self._upload(5 * int(ks.min()), 5 * int(ks.max()) + 5)

    def _upload(self, lo, hi):
        r0, r1 = lo // _TEX_WIDTH, (hi - 1) // _TEX_WIDTH + 1
        self._tex.set_data(
            self._d[r0 * _TEX_WIDTH : r1 * _TEX_WIDTH].reshape(
                r1 - r0, _TEX_WIDTH, 4
            ),
            offset=(r0, 0),
        )

    def _append(self, out, rect, upload=True):
        """Write the lists of the bricks of rect (all of them: empty ones
        too) at the top. False: no room."""
        segs = out['segs']
        ent_brick, ent_shape, inside, pos, cnt, ref = out['ent']
        n_e = len(ent_brick)
        o_seg = self._top
        o_ent = o_seg + len(segs)
        end = o_ent + 2 * n_e
        if end > len(self._d):
            return False
        d = self._d
        d[o_seg:o_ent] = segs
        ent = d[o_ent:end].reshape(n_e, 2, 4)
        ent[:, 0, 0] = np.where(inside, -(ent_shape + 1), ent_shape + 1)
        ent[:, 0, 1] = pos + o_seg
        ent[:, 0, 2] = cnt
        ent[:, 0, 3] = 0
        ent[:, 1, :2] = ref
        ent[:, 1, 2:] = 0
        self._top = end
        # the bricks of rect: their new lists (or none)
        n = self._grid['n']
        lo, hi = rect
        _, ijk = _expand3(lo[None], hi[None])
        bi = (ijk[:, 2] * n[1] + ijk[:, 1]) * n[0] + ijk[:, 0]
        self._bricks[bi, :2] = 0
        if n_e:
            run = np.flatnonzero(np.diff(ent_brick, prepend=-1) != 0)
            counts = np.diff(np.append(run, n_e))
            self._bricks[ent_brick[run], 0] = o_ent + 2 * run
            self._bricks[ent_brick[run], 1] = counts
        if upload and end > o_seg:
            self._upload(o_seg, end)
        return True

    def _upload_coarse(self):
        n = self._grid['n']
        nc = -(-n // 4)
        occ = np.zeros((nc[2] * 4, nc[1] * 4, nc[0] * 4), np.float32)
        occ[: n[2], : n[1], : n[0]] = self._bricks[:, 1].reshape(
            n[2], n[1], n[0]
        )
        occ = occ.reshape(nc[2], 4, nc[1], 4, nc[0], 4).sum((1, 3, 5))
        coarse = np.zeros((nc[2] * nc[1], nc[0], 4), np.float32)
        coarse[..., 0] = occ.reshape(nc[2] * nc[1], nc[0])
        p = self.shared_program
        if self._tex_coarse is None:
            self._tex_coarse = gloo.Texture2D(
                coarse, internalformat='rgba32f', interpolation='nearest'
            )
            p['u_coarse'] = self._tex_coarse
        else:
            self._tex_coarse.set_data(coarse)
        p['u_coarse_shape'] = (float(nc[0]), float(nc[2] * nc[1]))
        p['u_nc'] = nc.astype(np.float32)

    def _try_incremental(self, sh):
        old = self._sh
        if old is None or self._grid is None:
            return False
        n_old, n = len(old['paths']), len(sh['paths'])
        if n not in (n_old, n_old + 1) or n > self._cap:
            return False
        m = n_old
        grid = self._grid
        tol = 1e-9 * float(np.max(grid['n']) * grid['b'])
        changed = np.flatnonzero(
            np.array(
                [
                    sh['sources'][k] is None
                    or sh['sources'][k] is not old['sources'][k]
                    for k in range(m)
                ],
                bool,
            )
            | (sh['closed'][:m] != old['closed'][:m])
            | (sh['hw'][:m] != old['hw'][:m])
            | np.any(np.abs(sh['o'][:m] - old['o'][:m]) > tol, axis=1)
            | np.any(np.abs(sh['ux'][:m] - old['ux'][:m]) > 1e-12, axis=1)
            | np.any(np.abs(sh['uy'][:m] - old['uy'][:m]) > 1e-12, axis=1)
        ).tolist()
        if n > m:
            changed.append(m)
        if len(changed) > max(8, n // 64):
            return False
        aabb = np.vstack([old['aabb'][:m], np.full((n - m, 6), np.nan)])
        if changed:
            aabb[changed] = _aabb(sh, changed)[0]
        sh['aabb'] = aabb
        # (the grid stays: strokes within the margin, shapes in the grid)
        if float(sh['hw'].max(initial=0.0)) * 2.0 > grid['margin'] + 1e-12:
            return False
        g0, b, nb = grid['g0'], grid['b'], grid['n']
        reach = sh['hw'] + grid['margin']
        half = 0.5 * np.sqrt(3) * b
        if changed:
            box = sh['aabb'][changed]
            r = reach[changed][:, None]
            if np.any(box[:, :3] - r < g0) or np.any(
                box[:, 3:] + r > g0 + nb * b
            ):
                return False
        recolor = np.flatnonzero(
            np.any(sh['fill'][:m] != old['fill'][:m], axis=1)
            | np.any(sh['edge'][:m] != old['edge'][:m], axis=1)
        )
        self._sh = sh
        self._n = n
        if not changed:
            if len(recolor):
                self._write_shapes(recolor)
            self.last_edit = ('incremental', 0)
            return True
        # the bricks around the old and new outlines
        boxes = [sh['aabb'][changed]]
        rr = [reach[changed]]
        olds = [k for k in changed if k < m]
        if olds:
            boxes.append(old['aabb'][olds])
            rr.append(old['hw'][olds] + grid['margin'])
        boxes = np.vstack(boxes)
        rr = np.concatenate(rr)[:, None] + half
        ok = np.all(np.isfinite(boxes), axis=1)
        boxes, rr = boxes[ok], rr[ok]
        lo = np.floor((boxes[:, :3] - rr - g0) / b).astype(np.int64).min(0)
        hi = np.floor((boxes[:, 3:] + rr - g0) / b).astype(np.int64).max(0)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, nb - 1)
        # the shapes within reach of those bricks
        wlo, whi = g0 + lo * b, g0 + (hi + 1) * b
        rs = (reach + half)[:, None]
        near = np.flatnonzero(
            np.all(sh['aabb'][:, :3] - rs <= whi, axis=1)
            & np.all(sh['aabb'][:, 3:] + rs >= wlo, axis=1)
        )
        out = build_bricks(_subset(sh, near), grid, (lo, hi))
        self._write_shapes(sorted(set(changed) | set(recolor.tolist())))
        if not self._append(out, (lo, hi)):
            return False  # (no room: rebuilt)
        n_b = int(np.prod(hi - lo + 1))
        self._tex_bricks.set_data(
            self._bricks.reshape(nb[2] * nb[1], nb[0], 4)
        )
        self._upload_coarse()
        self.last_edit = ('incremental', n_b)
        self._stats()
        return True

    @property
    def n_shapes(self):
        return self._n

    def _prepare_transforms(self, view) -> None:
        pass

    def _prepare_draw(self, view):
        return True

    def draw(self):
        if not self.visible or not self._n:
            return
        vis_to_fb = _matrix(
            self.transforms.get_transform('visual', 'framebuffer')
        )
        fb_to_render = _matrix(self.transforms.framebuffer_transform)
        vis_to_render = fb_to_render @ vis_to_fb
        p = self.shared_program
        # relative to the anchor (in float64, then float32)
        to_anchor = np.eye(4)
        to_anchor[:3, 3] = self._anchor
        a_fb = _project(vis_to_fb, self._anchor[None])[0]
        from_fb_anchor = np.eye(4)
        from_fb_anchor[:3, 3] = -a_fb
        rel_to_fb = from_fb_anchor @ vis_to_fb @ to_anchor
        p['u_vis_to_render'] = (vis_to_render @ to_anchor).T.astype(np.float32)
        p['u_vis_to_fb'] = rel_to_fb.T.astype(np.float32)
        p['u_fb_to_vis'] = np.linalg.inv(rel_to_fb).T.astype(np.float32)
        p['u_fb_anchor'] = a_fb.astype(np.float32)
        dz = 0.5 * (1.0 - a_fb[2]) if a_fb[2] < 0.5 else -0.5 * (1.0 + a_fb[2])
        p['u_dz'] = float(dz) or 0.5
        # back faces (one per pixel, the eye inside too)
        lo, hi = self._box
        c = 0.5 * (lo + hi)
        eps = 1e-3 * float(np.max(hi - lo))
        pts = c + np.vstack([np.zeros(3), np.eye(3) * eps])
        mapped = _project(vis_to_render, pts)
        det = np.linalg.det(mapped[1:] - mapped[0])
        filters = [
            f
            for f in [*self._vshare.filters, *self._filters]
            if isinstance(f, Alpha)
        ]
        alphas = [f.alpha for f in filters]
        p['u_opacity'] = float(np.prod(alphas))
        for f in filters:
            f.fshader['alpha'] = 1.0
        try:
            self.update_gl_state(
                cull_face=True,
                front_face='ccw' if det > 0 else 'cw',
                depth_func='lequal',
            )
            super().draw()
        finally:
            for f, a in zip(filters, alphas, strict=True):
                f.fshader['alpha'] = float(a)

    def _compute_bounds(self, axis, view):
        return None
