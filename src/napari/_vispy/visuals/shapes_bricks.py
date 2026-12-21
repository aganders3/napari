"""Shapes ray-traced through a grid of bricks (experimental).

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

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from vispy import gloo
from vispy.visuals import Visual
from vispy.visuals.filters import Alpha, Clipper, PickingFilter
from vispy.visuals.filters.clipping_planes import PlanesClipper

_TEX_WIDTH = 4096
_BRICKS = 32  # along the longest side
_MAX_K = 16  # contributions sorted per brick
_PAD = 0.05  # room around the shapes for edits (of their size)
_EDGES = 8  # (stacks) edges per brick, in each plane
_MAX_BRICKS = 1 << 21
_THREADS = min(8, os.cpu_count() or 1)  # building the bricks
_PER_THREAD = 25000  # points, at least, per thread of building
# texels of data (indices are float32: exact up to 2**24)
_MAX_TEXELS = (1 << 24) - _TEX_WIDTH
_ROW = 6  # texels of a shape (row 0 = bounding ball)
# direct quad path: shapes with at most this many edges get one tight AABB
# quad each (no brick duplication, no ray march); larger shapes use brick
# quads with the same shader
_DIRECT_MAX_SEG = 64
# minimum |dot(view_dir, stack_normal)| for the direct quad path in 3D
# (more edge-on views fall back to the ray-marcher for exact 3D tubes)
_DIRECT_MIN_COS = 0.15
# Dense translucent stacks benefit from compositing front-to-back and
# terminating rays when their accumulated alpha reaches one.
_DIRECT_MAX_OVERDRAW = 32
_QUAD_TRIS = np.array([0, 1, 2, 2, 1, 3], np.uint32)
_QUAD_CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)

# stacks of planes: planes per brick along the stack; the shapes of one
# plane (a brick of one plane, or a slab thinner than the planes' spacing)
# composited in their order, front to back, without sorting
_STACK_PLANES = 2
_ORDERED = True
# stacks: the bricks of an edge reach less far along the stack axis (this
# much of the margin, beyond the half width), so that a brick seldom lists
# the shapes of the planes of its neighbours
_STACK_MARGIN = 0.25


def _box_template():
    """(corner, top) of the vertices of the outward-facing triangles of a box.

    Corners 0..3 are counter-clockwise: (1, 1), (0, 1), (0, 0), (1, 0).
    """
    tris = []
    for k in range(1, 3):
        tris += [(0, 1), (k, 1), (k + 1, 1)]  # top (+z)
        tris += [(0, 0), (k + 1, 0), (k, 0)]  # bottom (-z)
    for k in range(4):
        k1 = (k + 1) % 4
        tris += [(k, 0), (k1, 0), (k1, 1), (k, 0), (k1, 1), (k, 1)]
    return np.array(tris, dtype=np.float32)


def _radix_argsort(keys, n_bits):
    """Stable argsort of non-negative integers (16 bit radix passes)."""
    keys = np.asarray(keys)
    order = np.argsort((keys & 0xFFFF).astype(np.uint16), kind='stable')
    for shift in range(16, max(n_bits, 1), 16):
        digit = ((keys[order] >> shift) & 0xFFFF).astype(np.uint16)
        order = order[np.argsort(digit, kind='stable')]
    return order


def flatten(paths):
    """Vertices (float64) and number of vertices of each path."""
    lengths = np.array([len(p) for p in paths], dtype=np.int64)
    if not len(paths):
        return np.zeros((0, 2)), lengths
    return np.concatenate(paths).astype(np.float64, copy=False), lengths


def edge_kinds(verts, lengths, closed):
    """Kind of the edge from each vertex to the next one of its shape.

    0: no edge, 1: fill only, 2: fill and stroke. Edges that appear twice
    in a shape (the bridges to holes) are not stroked: with an even number
    of them, all are 1 (and are left out of the cells: they cross any
    segment an even number of times), with an odd number, all but one.
    """
    n_v = len(verts)
    lengths = np.asarray(lengths, np.int64)
    first = np.cumsum(lengths) - lengths
    sid = np.repeat(np.arange(len(lengths)), lengths)
    closed = np.asarray(closed, bool)
    nz = lengths > 0
    nxt = np.arange(1, n_v + 1)
    last = first + lengths - 1
    nxt[last[nz]] = first[nz]
    valid = np.ones(n_v, bool)
    valid[last[nz & ~closed]] = False
    a_all, b_all = verts, verts[nxt] if n_v else verts
    valid &= np.any(a_all != b_all, axis=1)
    kind = 2.0 * valid
    # Duplicate edges (either direction, same shape): hash the edges, then
    # compare exactly only those whose hashes collide.
    cand = np.flatnonzero(valid & (lengths[sid] > 2))
    if len(cand):
        ab = np.ascontiguousarray(np.hstack([a_all[cand], b_all[cand]])).view(
            np.uint64
        )
        mix = np.array(
            [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F], dtype=np.uint64
        )
        with np.errstate(over='ignore'):
            ha = ab[:, 0] * mix[0] ^ ab[:, 1] * mix[1]
            hb = ab[:, 2] * mix[0] ^ ab[:, 3] * mix[1]
            # symmetric in a, b
            h = (ha + hb) ^ (ha * hb) ^ sid[cand].astype(np.uint64) * mix[1]
        h >>= np.uint64(16)  # 48 bits: 3 radix passes
        order = _radix_argsort(h, 48)
        hs = h[order]
        same = hs[1:] == hs[:-1]
        dup = np.zeros(len(cand), bool)
        dup[1:] |= same
        dup[:-1] |= same
        maybe = cand[order[dup]]
        if len(maybe):
            a_m, b_m = a_all[maybe], b_all[maybe]
            swap = (a_m[:, 0] > b_m[:, 0]) | (
                (a_m[:, 0] == b_m[:, 0]) & (a_m[:, 1] > b_m[:, 1])
            )
            ends = np.where(
                swap[:, None], np.hstack([b_m, a_m]), np.hstack([a_m, b_m])
            )
            keys = np.column_stack([sid[maybe], ends])
            _, first, inv, counts = np.unique(
                keys,
                axis=0,
                return_index=True,
                return_inverse=True,
                return_counts=True,
            )
            kind[maybe[counts[inv.ravel()] > 1]] = 1.0
            odd = (counts > 1) & (counts % 2 == 1)
            kind[maybe[first[odd]]] = 2.0
    return kind


def _matrix(transform):
    """4x4 (column vectors) of a linear (projective) vispy transform."""
    return np.asarray(transform.map(np.eye(4)), np.float64).T


def _project(matrix, pts):
    """(N, 3) points through a 4x4 (homogeneous) matrix."""
    q = np.asarray(pts, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    w = np.asarray(pts, np.float64) @ matrix[3, :3] + matrix[3, 3]
    return q / w[:, None]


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
uniform vec2 u_tex_inv;
uniform sampler2D u_bricks;
uniform vec2 u_bricks_shape;
uniform vec2 u_bricks_inv;
// the anchor (the origin of rays and positions here): in brick u_ca (exact),
// at u_fa in it
uniform vec3 u_ca;
uniform vec3 u_fa;
uniform vec3 u_b;  // the size of a brick (x, y, z)
uniform vec3 u_n;
// relative to the anchor: visual - anchor <-> framebuffer - the anchor's
uniform mat4 u_fb_to_vis;
uniform mat4 u_vis_to_fb;
uniform vec3 u_fb_anchor;
uniform float u_dz;
uniform float u_opacity;
uniform float u_margin;  // of the lists, beyond the half widths
// coarse level: entries in each block of 4x4x4 bricks (empty: skipped)
uniform sampler2D u_coarse;
uniform vec2 u_coarse_shape;
uniform vec2 u_coarse_inv;
uniform vec3 u_nc;
// a slab (if u_slab.w > 0.5): its axis (unit), its range along it (from the
// anchor); hits fade by u_fade from its middle to its ends
uniform vec4 u_slab;
uniform vec2 u_slab_range;
uniform float u_fade;
// a stack of planes normal to an axis (if u_stack.w > 0.5): each brick has
// the range of its planes along it; the widest stroke
uniform vec4 u_stack;
uniform float u_hw_max;
// the depth of all the fragments (framebuffer z; > 1.5: of their hits)
uniform float u_flat_depth;
// shapes being dragged (if u_move.w > 0.5; flagged in their first texel):
// drawn translated by u_move.xyz, from the bricks they were built in (a
// grid one brick deep, seen along it: one brick per pixel)
uniform vec4 u_move;
// > 0.5: the shapes of a brick of one plane (> 1.5: of any brick, a slab
// meeting one plane of the stack), top first, composited as they come
uniform float u_ordered;
// > 0.5: the slab is along the stack axis (only the entries of its planes:
// sorted by plane, the .w of their first texel, then found by a search)
uniform float u_slab_stack;

const int MAX_K = %(max_k)d;

// u_data: shapes (6 texels: bounding ball (center from grid origin, radius);
// moving, -, -, half width; x axis, closed; y axis, -; fill; edge),
// segments (ax, ay, bx, by, in the shape's plane, from the entry's reference
// point), entries (2 texels: +-(shape + 1) (negative: the reference point is
// inside), first segment, segments, plane offset; the reference point (the
// brick center projected onto the plane), from the brick center)
vec4 fetch(float i) {
    float row = floor(i * u_tex_inv.x);
    float col = i - row * u_tex_shape.x;
    return texture2D(u_data, (vec2(col, row) + 0.5) * u_tex_inv);
}

// the bricks and the blocks: one texel each, in rows (linear index)
vec4 fetch_brick(float i) {
    float row = floor(i * u_bricks_inv.x);
    float col = i - row * u_bricks_shape.x;
    return texture2D(u_bricks, (vec2(col, row) + 0.5) * u_bricks_inv);
}

float fetch_block(float i) {
    float row = floor(i * u_coarse_inv.x);
    float col = i - row * u_coarse_shape.x;
    return texture2D(u_coarse, (vec2(col, row) + 0.5) * u_coarse_inv).x;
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
    vec3 o = ro / u_b + u_ca + u_fa;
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
    // and in the slab
    bool slab = u_slab.w > 0.5;
    float ts0 = -1e30;
    float ts1 = 1e30;
    float s_mid = 0.5 * (u_slab_range.x + u_slab_range.y);
    float s_half = max(0.5 * (u_slab_range.y - u_slab_range.x), 1e-30);
    if (slab) {
        float sa = dot(u_slab.xyz, rd);
        float s0 = dot(u_slab.xyz, ro);
        if (abs(sa) < 1e-12) {
            if (s0 < u_slab_range.x || s0 > u_slab_range.y) discard;
        } else {
            float ta = (u_slab_range.x - s0) / sa;
            float tb = (u_slab_range.y - s0) / sa;
            ts0 = min(ta, tb);
            ts1 = max(ta, tb);
            t0 = max(t0, ts0);
            t1 = min(t1, ts1);
        }
    }
    if (t0 >= t1) discard;
    vec3 c = clamp(floor(o + t0 * d), vec3(0.0), u_n - 1.0);
    vec3 st = vec3(d.x >= 0.0 ? 1.0 : -1.0, d.y >= 0.0 ? 1.0 : -1.0,
                   d.z >= 0.0 ? 1.0 : -1.0);
    vec3 inv = 1.0 / max(abs(d), vec3(1e-20));
    vec3 tm = ((c + max(st, 0.0)) - o) * st * inv;
    float t_in = t0;
    // the anchor, from the grid's origin (float32: the balls, with slack)
    vec3 ag = (u_ca + u_fa) * u_b;
    float slack = 1e-5 * length(u_n * u_b);
    vec4 acc = vec4(0.0);
    float t_hit = 1e30;
    // the nearest MAX_K contributions of the brick, sorted as they come
    // (one more slot: the overflow is merged under the last one)
%(sort_decl)s
    vec3 cblk = vec3(-1.0);
    float coarse_n = 0.0;
    for (int it = 0; it < 2048; it++) {
        // the block of 4x4x4 bricks: empty, jump past it
        vec3 blk = floor(c * 0.25);
        if (blk != cblk) {
            cblk = blk;
            coarse_n = fetch_block((blk.z * u_nc.y + blk.y) * u_nc.x + blk.x);
        }
        if (coarse_n < 0.5 && u_move.w < 0.5) {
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
        vec4 bk = fetch_brick((c.z * u_n.y + c.y) * u_n.x + c.x);
        // the brick center, from the anchor
        vec3 bc = (c + 0.5 - u_ca - u_fa) * u_b;
        int nk = 0;
        float cnt = floor(bk.y + 0.5);
        if (u_stack.w > 0.5 && cnt > 0.0) {
            // (a stack: the ray too far from the planes of the brick)
            float zc = dot(u_stack.xyz, bc);
            float za = dot(u_stack.xyz, ro + t_in * rd) - zc;
            float zb = dot(u_stack.xyz, ro + t_out * rd) - zc;
            float gap = max(bk.z - max(za, zb), min(za, zb) - bk.w);
            if (gap > u_hw_max + 1.5 * px_at(t_out)) cnt = 0.0;
        }
        // pass 0: the shapes being dragged, from the brick under the pixel
        // less their offset; pass 1: the others, from this brick
        bool ordered = u_move.w < 0.5 && u_stack.w > 0.5
            && (u_ordered > 1.5 || (u_ordered > 0.5 && bk.z == bk.w));
        bool opaque = false;
        for (int pass = 0; pass < 2; pass++) {
            vec4 pbk = bk;
            vec3 pbc = bc;
            vec3 rro = ro;
            float pcnt = cnt;
            if (pass == 0) {
                if (u_move.w < 0.5 || it > 0) continue;
                vec3 c2 = floor(o + 0.5 * (t_in + t_out) * d - u_move.xyz / u_b);
                if (any(lessThan(c2, vec3(0.0))) || any(greaterThanEqual(c2, u_n))) continue;
                pbk = fetch_brick((c2.z * u_n.y + c2.y) * u_n.x + c2.x);
                pbc = (c2 + 0.5 - u_ca - u_fa) * u_b;
                rro = ro - u_move.xyz;
                pcnt = floor(pbk.y + 0.5);
            }
            // (a slab along the stack: only the run of entries of its
            // planes, sorted by plane, found by binary searches)
            float e0 = 0.0;
            if (u_slab_stack > 0.5 && pass == 1 && pcnt > 0.0) {
                float zc = dot(u_slab.xyz, pbc);
                float eps = 1e-5 * u_b.z;
                vec2 zr = u_slab_range - zc + vec2(-eps, eps);
                float l0 = 0.0, h0 = pcnt, l1 = 0.0, h1 = pcnt;
                for (int i = 0; i < 24; i++) {
                    if (l0 >= h0 && l1 >= h1) break;
                    if (l0 < h0) {
                        float m = floor(0.5 * (l0 + h0));
                        if (fetch(pbk.x + 2.0 * m).w < zr.x) l0 = m + 1.0; else h0 = m;
                    }
                    if (l1 < h1) {
                        float m = floor(0.5 * (l1 + h1));
                        if (fetch(pbk.x + 2.0 * m).w <= zr.y) l1 = m + 1.0; else h1 = m;
                    }
                }
                e0 = l0;
                pcnt = max(l1 - l0, 0.0);
            }
            for (int e = 0; e < 65536; e++) {
                if (float(e) >= pcnt || opaque) break;
                float ei = pbk.x + 2.0 * (e0 + (ordered ? pcnt - 1.0 - float(e) : float(e)));
                vec4 ent = fetch(ei);
                float shape = floor(abs(ent.x) + 0.5) - 1.0;
                float sh = %(row)d.0 * shape;
                // (the ray past the bounding ball of the shape: skip it)
                vec4 ball = fetch(sh);
                vec3 wc = ball.xyz - ag - rro;
                float tc = dot(wc, rd);
                vec3 pc = wc - tc * rd;
                float rb = ball.w + 2.0 * px_at(clamp(tc + ball.w, t0, t1)) + slack;
                if (dot(pc, pc) > rb * rb) continue;
                vec4 s0 = fetch(sh + 1.0);
                if ((pass == 0) != (s0.x > 0.5)) continue;
                vec4 s1 = fetch(sh + 2.0);
                vec4 s2 = fetch(sh + 3.0);
                vec3 R = pbc + fetch(ei + 1.0).xyz;
                vec3 UX = s1.xyz;
                vec3 UY = s2.xyz;
                vec3 N = u_stack.w > 0.5 ? u_stack.xyz : cross(UX, UY);
                float hw0 = s0.w;
                float dn = dot(N, rd);
                float tp = abs(dn) > 1e-9 ? dot(N, R - rro) / dn : 1e30;
                // the fill point: the plane hit, or (a slab) the point of the
                // ray in the slab nearest to the plane
                float tq = tp;
                if (slab) {
                    tq = abs(dn) > 1e-6 ? clamp(tp, ts0, ts1) : 0.5 * (ts0 + ts1);
                }
                bool home = tq >= t_in && tq < t_out;
                if (!home) {
                    // the ray in the brick, all on one side of the plane, too
                    // far for a stroke
                    float s_in = dot(N, rro + t_in * rd - R);
                    float s_out = dot(N, rro + t_out * rd - R);
                    float px_far = px_at(t_out);
                    if (s_in * s_out > 0.0
                        && min(abs(s_in), abs(s_out)) > hw0 + px_far) continue;
                }
                vec4 fill = fetch(sh + 4.0);
                vec4 edge = fetch(sh + 5.0);
                fill.a *= u_opacity;
                edge.a *= u_opacity;
                bool do_fill = home && s1.w > 0.5 && fill.a > 0.0;
                bool do_stroke = hw0 > 0.0 && edge.a > 0.0;
                if (!do_fill && !do_stroke) continue;
                float n_seg = floor(ent.z + 0.5);
                bool inside = ent.x < 0.0;
                // Interior brick fast-path (no segments nearby)
                if (n_seg < 0.5) {
                    if (!do_fill || !inside) continue;
                    float pxs = px_at(tq);
                    float cover = 1.0;
                    if (tq != tp) {
                        float sd = abs(dot(N, rro + tq * rd - R));
                        float sn = sqrt(max(1.0 - dn * dn, 1e-12));
                        cover = clamp(1.5 - sd / (sn * pxs), 0.0, 1.0);
                    }
                    float a = fill.a * cover;
                    if (a <= 0.0) continue;
                    vec3 rgb = a * fill.rgb;
                    float tt = tq;
                    if (slab && u_fade > 0.0) {
                        float sd = abs(dot(u_slab.xyz, rro + tt * rd) - s_mid);
                        float f = 1.0 - u_fade * clamp(sd / s_half, 0.0, 1.0);
                        a *= f;
                        rgb *= f;
                    }
%(emit_fast)s
                    continue;
                }
                float pxs = px_at(home ? tq : 0.5 * (t_in + t_out));
                // (off the plane, in a slab: covered by the distance to it, on
                // the screen; edge-on cuts at least a pixel wide)
                float cover = 1.0;
                if (do_fill && tq != tp) {
                    float sd = abs(dot(N, rro + tq * rd - R));
                    float sn = sqrt(max(1.0 - dn * dn, 1e-12));
                    cover = clamp(1.5 - sd / (sn * pxs), 0.0, 1.0);
                    do_fill = cover > 0.0;
                    if (!do_fill && !do_stroke) continue;
                }
                vec3 rel = rro - R;
                vec3 rop = vec3(dot(rel, UX), dot(rel, UY), dot(rel, N));
                vec3 rdp = vec3(dot(rd, UX), dot(rd, UY), dn);
                vec2 p = rop.xy + tq * rdp.xy;
                // (the reference point is the origin of the segments)
                vec2 ref = vec2(0.0);
                // the plane along the slab axis (strokes are cut to the slab)
                float sR = dot(u_slab.xyz, R);
                float aux = dot(u_slab.xyz, UX);
                float auy = dot(u_slab.xyz, UY);
                float d2p = 1e30;
                float dray = 1e30;
                float tray = 0.0;
                bool ray_at = false;
                float seg0 = floor(ent.y + 0.5);
                // the segments are sorted by distance from the reference
                // point: past rq, none can change the result. The fill: a
                // crossing of p -> ref, or within the antialiasing of p. The
                // stroke: within reach of the ray's points it may take, in
                // the plane (along [ta, tb]; at the ends of the ray, any)
                float rq = do_fill ? length(p) + 0.5 * pxs : 0.0;
                if (do_stroke) {
                    float ta = home ? min(t_in, tq - u_margin) : t_in;
                    float tb = home ? max(t_out, tq + u_margin) : t_out;
                    float pe = max(px_at(max(ta, t0)), px_at(min(tb, t1)));
                    float rs = max(length(rop.xy + ta * rdp.xy),
                                   length(rop.xy + tb * rdp.xy));
                    if (t_in <= t0 || t_out >= t1) {
                        float g = length(u_n * u_b) + length(rop);
                        rs = max(rs, length(rop.xy) + g * length(rdp.xy));
                    }
                    rq = max(rq, rs + max(hw0, 0.5 * pe) + pe);
                }
                // (float32 rounding of the order)
                rq += 1e-5 * length(u_b);
                float rq2 = rq * rq;
                float srow = floor(seg0 * u_tex_inv.x);
                float scol = seg0 - srow * u_tex_shape.x;
                vec2 suv = (vec2(scol, srow) + 0.5) * u_tex_inv;
                for (int k = 0; k < 1048576; k++) {
                    if (float(k) >= n_seg) break;
                    vec4 ab = texture2D(u_data, suv);
                    suv.x += u_tex_inv.x;
                    if (suv.x >= 1.0) { suv.x -= 1.0; suv.y += u_tex_inv.y; }
                    vec2 a = ab.xy;
                    vec2 b = ab.zw;
                    vec2 ev = b - a;
                    float ee = max(dot(ev, ev), 1e-30);
                    vec2 cn = a + clamp(-dot(a, ev) / ee, 0.0, 1.0) * ev;
                    if (dot(cn, cn) > rq2) break;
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
                        float q_lo = 0.0;
                        float q_hi = 1.0;
                        if (slab) {
                            float da = sR + a.x * aux + a.y * auy;
                            float de = ev.x * aux + ev.y * auy;
                            if (abs(de) > 1e-12) {
                                float qa = (u_slab_range.x - da) / de;
                                float qb = (u_slab_range.y - da) / de;
                                q_lo = max(q_lo, min(qa, qb));
                                q_hi = min(q_hi, max(qa, qb));
                            } else if (da < u_slab_range.x || da > u_slab_range.y) {
                                q_hi = -1.0;
                            }
                        }
                        if (q_lo > q_hi) continue;
                        vec3 A = vec3(a, 0.0);
                        vec3 E = vec3(ev, 0.0);
                        vec3 w0 = rop - A;
                        float re = dot(rdp, E);
                        float den = ee - re * re;
                        float sq = den > 1e-9 * ee
                            ? clamp((dot(E, w0) - re * dot(rdp, w0)) / den, q_lo, q_hi)
                            : q_lo;
                        vec3 q = A + sq * E;
                        float t = dot(q - rop, rdp);
                        float dist = length(rop + t * rdp - q);
                        // a point of the stroke at the plane: the brick of the
                        // plane hit (with the fill); else the brick of t
                        // (within the margin: that brick lists this edge)
                        bool at_plane = abs(t - tq) <= u_margin;
                        t = clamp(t, t0, t1);
                        bool mine = at_plane ? home : (t >= t_in && t < t_out);
                        if (mine && dist < dray) {
                            dray = dist;
                            tray = t;
                            ray_at = at_plane;
                        }
                    }
                }
                float fill_a = 0.0;
                if (do_fill) {
                    float dd = sqrt(d2p);
                    fill_a = fill.a * cover
                        * clamp(0.5 - (inside ? -dd : dd) / pxs, 0.0, 1.0);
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
                // (a stack, a stroke at its plane: at the plane, as its fill,
                // so that the shapes of a plane are in their order, as when
                // composited in it, see ordered)
                float tt = fill_a > 0.0 || (ray_at && u_stack.w > 0.5) ? tq : tray;
                if (slab && u_fade > 0.0) {
                    float sd = abs(dot(u_slab.xyz, rro + tt * rd) - s_mid);
                    float f = 1.0 - u_fade * clamp(sd / s_half, 0.0, 1.0);
                    a *= f;
                    rgb *= f;
                }
%(emit_hit)s
            }
        }

        // composite
%(composite_hits)s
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
    if (u_flat_depth > 1.5) {
        vec4 hit = u_vis_to_fb * vec4(ro + t_hit * rd, 1.0);
        gl_FragDepth = 0.5 * (hit.z / hit.w + u_fb_anchor.z) + 0.5;
    } else {
        gl_FragDepth = 0.5 * u_flat_depth + 0.5;
    }
}
"""


_SORT_DECL = """\
    vec4 col[MAX_K + 1];
    float tk[MAX_K + 1];
    float sk[MAX_K + 1];"""

_EMIT_SORTED = """\
                if (ordered) {
                    acc.rgb += (1.0 - acc.a) * rgb;
                    acc.a += (1.0 - acc.a) * a;
                    t_hit = min(t_hit, tt);
                    opaque = acc.a > 0.998;
                    continue;
                }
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
                    col[MAX_K - 1] += (1.0 - col[MAX_K - 1].a) * col[MAX_K];
                    nk = MAX_K;
                }"""

_COMPOSITE_SORTED = """\
        for (int i = 0; i < MAX_K; i++) {
            if (i >= nk) break;
            acc.rgb += (1.0 - acc.a) * col[i].rgb;
            acc.a += (1.0 - acc.a) * col[i].a;
            t_hit = min(t_hit, tk[i]);
        }"""


def _frag_code():
    return _FRAG % {
        'max_k': _MAX_K,
        'row': _ROW,
        'sort_decl': _SORT_DECL,
        'emit_fast': _EMIT_SORTED,
        'emit_hit': _EMIT_SORTED,
        'composite_hits': _COMPOSITE_SORTED,
    }


# Unified fast quad path for parallel stacks (2D layers, 2D thin/thick
# slices, and non-edge-on 3D stacks). Each small shape gets a tight quad;
# its outline and stroke are evaluated in the fragment shader.
_QUAD_VERT = """
uniform mat4 u_mvp;
uniform vec3 u_ux;        // stack plane x axis (unit, visual coords)
uniform vec3 u_uy;        // stack plane y axis (unit, visual coords)
uniform vec3 u_uz;        // stack plane normal (unit, visual coords)
uniform float u_px;       // pixel size in data units (ortho / ref depth)
uniform float u_depth_mode; // 0 = world z, 1 = flat 2D depth
uniform float u_flat_depth;
uniform float u_rank_bias; // tiny depth bias per draw-rank for exact coplanar AA
uniform float u_min_cos;  // min |dot(rd, N)| for padding 3D tube strokes
uniform vec4 u_slab;      // (lo, hi, fade, enabled) along stack axis (from base)
uniform vec4 u_move;      // (dx, dy, dz, enabled)
uniform vec3 u_eye;       // camera eye (relative to anchor), perspective only
uniform float u_is_persp;
uniform float u_px_per_w; // pixel size per unit clip w (perspective)
attribute vec2 a_corner;  // (0,0), (1,0), (0,1), (1,1)
attribute vec4 a_box;     // (xmin, ymin, xmax, ymax) relative to shape/brick org
attribute vec4 a_org;     // (ox, oy, z_off, hw) relative to layer base
attribute vec4 a_seg;     // (seg_start, n_seg, closed, moving)
                          // closed: 0=open, 1=closed
attribute vec4 a_fill;    // rgba
attribute vec4 a_edge;    // rgba
attribute float a_rank;   // draw rank in back-to-front order (0..N-1)
varying vec2 v_p;
varying vec4 v_fill;
varying vec4 v_edge;
varying vec4 v_seg;       // (seg_start, n_seg, hw, closed)
varying float v_fade;
varying float v_px;
varying vec3 v_rdp;       // view ray direction in plane frame (3D mode)

void main() {
    float z = a_org.z;
    float fade = 1.0;
    if (u_slab.w > 0.5) {
        float s_mid = 0.5 * (u_slab.x + u_slab.y);
        float s_half = max(0.5 * (u_slab.y - u_slab.x), 1e-30);
        fade = 1.0 - u_slab.z * clamp(abs(z - s_mid) / s_half, 0.0, 1.0);
    }
    float hw = a_org.w;
    // Estimate pad from pixel size (tight for both ortho and perspective)
    vec3 center_rel = (a_org.x + 0.5 * (a_box.x + a_box.z)) * u_ux
        + (a_org.y + 0.5 * (a_box.y + a_box.w)) * u_uy + z * u_uz;
    float px_est = u_px;
    if (u_is_persp > 0.5) {
        float cw = (u_mvp * vec4(center_rel, 1.0)).w;
        px_est = max(u_px_per_w * abs(cw), 1e-30);
    }
    float pad = (a_seg.y > 0.5 && hw > 0.0 && a_edge.a > 0.0)
        ? (hw / u_min_cos + 1.5 * px_est)
        : (a_seg.y > 0.5 ? 1.5 * px_est : 0.0);
    vec2 p = mix(a_box.xy - pad, a_box.zw + pad, a_corner);
    vec3 pos = (a_org.x + p.x) * u_ux + (a_org.y + p.y) * u_uy
        + z * u_uz;
    if (u_move.w > 0.5 && a_seg.w > 0.5) pos += u_move.xyz;
    vec4 clip = u_mvp * vec4(pos, 1.0);
    if (u_depth_mode > 0.5) {
        clip.z = u_flat_depth * clip.w;
    } else if (u_rank_bias > 0.0) {
        clip.z -= a_rank * u_rank_bias * clip.w;
    }
    gl_Position = clip;
    v_p = p;
    v_fill = a_fill;
    v_edge = a_edge;
    v_seg = vec4(a_seg.x, a_seg.y, hw, a_seg.z);
    v_fade = fade;
    v_px = u_is_persp > 0.5 ? max(u_px_per_w * abs(clip.w), 1e-30) : u_px;
    if (u_is_persp > 0.5) {
        vec3 r = pos - u_eye;
        v_rdp = vec3(dot(r, u_ux), dot(r, u_uy), dot(r, u_uz));
    } else {
        v_rdp = u_eye;  // pre-projected ortho ray dir in plane frame
    }
}
"""

_QUAD_FRAG = (
    f'#define MAX_SEGMENTS {_DIRECT_MAX_SEG}\n'
    """
uniform sampler2D u_segs;
uniform vec2 u_tex_shape;
uniform vec2 u_tex_inv;
uniform float u_opacity;
uniform float u_depth_mode;
uniform float u_pass;  // 0=all(blend), 1=opaque(depth_write), 2=fringe/translucent(blend)
uniform vec4 u_clip;   // framebuffer clip rect (x0, y0, x1, y1)
varying vec2 v_p;
varying vec4 v_fill;
varying vec4 v_edge;
varying vec4 v_seg;    // (seg_start, n_seg, hw, closed)
varying float v_fade;
varying float v_px;
varying vec3 v_rdp;

void main() {
    if (any(lessThan(gl_FragCoord.xy, u_clip.xy))
        || any(greaterThan(gl_FragCoord.xy, u_clip.zw))) discard;
    float s0 = v_seg.x;
    float n = v_seg.y;
    float hw = v_seg.z;
    bool do_fill = v_seg.w > 0.5 && v_fill.a > 0.0;
    float px_s = v_px;
    float inv_px = 1.0 / px_s;
    float fade = v_fade;
    bool do_stroke = hw > 0.0 && v_edge.a > 0.0;
    if (n < 0.5 || (!do_fill && !do_stroke)) discard;
    float row = floor(s0 * u_tex_inv.x);
    float col = s0 - row * u_tex_shape.x;
    float ux = (col + 0.5) * u_tex_inv.x;
    float uy = (row + 0.5) * u_tex_inv.y;
    float px = v_p.x;
    float py = v_p.y;
    bool inside = false;
    float d2 = 1e30;
    // Orthogonal 2D rays use the distance already computed for fill coverage.
    bool flat_view = u_depth_mode > 0.5;
    vec3 rdp = flat_view ? vec3(0.0, 0.0, 1.0) : normalize(v_rdp);
    float d2r = 1e30;
    for (int k = 0; k < MAX_SEGMENTS; k++) {
        if (float(k) >= n) break;
        vec4 ae = texture2D(u_segs, vec2(ux, uy));
        ux += u_tex_inv.x;
        float dx = px - ae.x;
        float dy = py - ae.y;
        float ex = ae.z;
        float ey = ae.w;
        if (do_fill) {
            if (((ae.y > py) != (ae.y + ey > py))
                && ((ey > 0.0) ? (dx * ey < dy * ex) : (dx * ey > dy * ex))) {
                inside = !inside;
            }
        }
        float ee = max(ex * ex + ey * ey, 1e-30);
        if (do_fill || (flat_view && do_stroke)) {
            float t = clamp((dx * ex + dy * ey) / ee, 0.0, 1.0);
            float vx = dx - t * ex;
            float vy = dy - t * ey;
            d2 = min(d2, vx * vx + vy * vy);
        }
        if (do_stroke && !flat_view) {
            float re = rdp.x * ex + rdp.y * ey;
            float den = ee - re * re;
            float s = den > 1e-9 * ee
                ? clamp((ex * dx + ey * dy - re * (rdp.x * dx + rdp.y * dy)) / den, 0.0, 1.0)
                : 0.0;
            float rx = dx - s * ex;
            float ry = dy - s * ey;
            float tr = -(rx * rdp.x + ry * rdp.y);
            vec3 rv = vec3(rx + tr * rdp.x, ry + tr * rdp.y, tr * rdp.z);
            d2r = min(d2r, dot(rv, rv));
        }
    }
    float dd = sqrt(d2);
    float fill_a = do_fill
        ? v_fill.a * u_opacity * clamp(0.5 - (inside ? -dd : dd) * inv_px, 0.0, 1.0)
        : 0.0;
    float hwe = max(hw, 0.5 * px_s);
    float edge_a = 0.0;
    if (do_stroke) {
        float ds = flat_view ? dd : sqrt(d2r);
        edge_a = v_edge.a * u_opacity * min(hw / hwe, 1.0)
            * clamp(0.5 - (ds - hwe) * inv_px, 0.0, 1.0);
    }
    float a = (edge_a + (1.0 - edge_a) * fill_a) * fade;
    if (a <= 0.0) discard;
    if (u_pass > 0.5 && u_pass < 1.5 && a < 1.0) discard;
    if (u_pass > 1.5 && a >= 1.0) discard;
    vec3 rgb = edge_a * v_edge.rgb + (1.0 - edge_a) * fill_a * v_fill.rgb;
    float a_raw = edge_a + (1.0 - edge_a) * fill_a;
    gl_FragColor = vec4(rgb / a_raw, a);
}
"""
)


def _rows(a):
    """(n, 4) texels -> rows of at most _TEX_WIDTH (zero padded)."""
    w = min(len(a), _TEX_WIDTH) or 1
    h = -(-len(a) // w) or 1
    out = np.zeros((h * w, 4), np.float32)
    out[: len(a)] = a
    return out.reshape(h, w, 4)


def _expand3(lo, hi):
    """All the integer points of the boxes lo..hi (inclusive): (item, ijk)."""
    dims = np.maximum(hi - lo + 1, 0)
    cnt = dims.prod(1)
    item = np.repeat(np.arange(len(lo)), cnt)
    local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    dx, dy = dims[item, 0], dims[item, 1]
    ijk = np.column_stack([local % dx, (local // dx) % dy, local // (dx * dy)])
    return item, lo[item] + ijk


def _edge_bricks(a, b, grow, g0, size, lo, hi, s):
    """The bricks (within lo..hi) whose box, grown by grow (per segment and
    axis), meets segment a -> b: (segment, ijk).

    For each row of bricks along axis s (each brick across it, of the
    segment's bounding box), the run of bricks along s that the part of the
    segment in the (grown) row spans."""
    p, q = [i for i in range(3) if i != s]
    blo = np.floor((np.minimum(a, b) - grow - g0) / size).astype(np.int64)
    bhi = np.floor((np.maximum(a, b) + grow - g0) / size).astype(np.int64)
    blo, bhi = np.maximum(blo, lo), np.minimum(bhi, hi)
    dims = np.maximum(bhi - blo + 1, 0)
    cnt = dims[:, p] * dims[:, q]
    item = np.repeat(np.arange(len(a)), cnt)
    local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    row = {p: blo[item, p] + local % dims[item, p]}
    row[q] = blo[item, q] + local // dims[item, p]
    # (the part of the segment in the row: t0..t1)
    t0 = np.zeros(len(item))
    t1 = np.ones(len(item))
    for ax in (p, q):
        g = grow[item, ax]
        w0 = g0[ax] + row[ax] * size[ax] - g
        w1 = w0 + size[ax] + 2 * g
        av = a[item, ax]
        dv = b[item, ax] - av
        flat = dv == 0
        with np.errstate(divide='ignore', invalid='ignore'):
            ta, tb = (w0 - av) / dv, (w1 - av) / dv
        off = flat & ((av < w0) | (av > w1))
        t0 = np.maximum(t0, np.where(flat, -np.inf, np.minimum(ta, tb)))
        t1 = np.minimum(t1, np.where(flat, np.inf, np.maximum(ta, tb)))
        t1[off] = -np.inf
    keep = t0 <= t1
    item, t0, t1 = item[keep], t0[keep], t1[keep]
    row = {ax: v[keep] for ax, v in row.items()}
    xa = a[item, s] + t0 * (b[item, s] - a[item, s])
    xb = a[item, s] + t1 * (b[item, s] - a[item, s])
    g = grow[item, s]
    i0 = np.floor((np.minimum(xa, xb) - g - g0[s]) / size[s]).astype(np.int64)
    i1 = np.floor((np.maximum(xa, xb) + g - g0[s]) / size[s]).astype(np.int64)
    i0 = np.maximum(i0, blo[item, s])
    i1 = np.minimum(i1, bhi[item, s])
    run = np.maximum(i1 - i0 + 1, 0)
    r = np.repeat(np.arange(len(item)), run)
    ijk = np.empty((len(r), 3), np.int64)
    ijk[:, s] = (
        i0[r] + np.arange(len(r)) - np.repeat(np.cumsum(run) - run, run)
    )
    ijk[:, p] = row[p][r]
    ijk[:, q] = row[q][r]
    return item[r], ijk


def _seg_dist3(c, a, b):
    e = b - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(((c - a) * e).sum(1) / ee, 0, 1)
    return np.linalg.norm(c - a - t[:, None] * e, axis=1)


def _seg_dist0(segs):
    """Distance from the origin to each segment (ax, ay, bx, by)."""
    a = segs[:, :2].astype(np.float64)
    e = segs[:, 2:] - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(-(a * e).sum(1) / ee, 0, 1)
    return np.linalg.norm(a + t[:, None] * e, axis=1)


def make_grid(
    v3,
    hw,
    margin_frac=0.125,
    n_long=_BRICKS,
    stack=None,
    n_edges=0,
    coarsen=1.0,
):
    """Bricks (size b (x, y, z), from g0, n along x, y, z) around points v3,
    with room for edits (_PAD).

    stack: (axis, offsets) of shapes in planes normal to an axis: bricks one
    plane spacing thick along it (at most as thick as wide), the planes in
    their middle (a 2D view along the axis then meets one plane per brick),
    and across it, narrower bricks for more edges per plane (about _EDGES
    per brick). coarsen: wider bricks (across a stack, else all).
    """
    lo3, hi3 = v3.min(0), v3.max(0)
    size = float((hi3 - lo3).max()) or 1.0
    pad = _PAD * size
    b0 = size / n_long
    b = np.full(3, b0 * (1.0 if stack is not None else coarsen))
    # (at least the widest stroke: see the ownership of strokes in _FRAG)
    margin = max(margin_frac * b0, 2.0 * float(np.max(hw, initial=0.0)))
    rmax = float(np.max(hw, initial=0.0)) + margin
    g0 = lo3 - pad - rmax - 1e-6 * size
    flat = None
    planes = None  # (the offsets of the planes of a stack, sorted)
    if stack is not None:
        k, offsets = stack
        u = np.unique(np.round(np.asarray(offsets, np.float64), 9))
        planes = u
        if len(u) > 1:
            s = float(np.clip(np.diff(u).min(), b0 / 8, b0))
            # (_STACK_PLANES planes per brick, the boundaries between them)
            b[k] = max(min(_STACK_PLANES * s, b0), s)
            m = np.ceil((u[0] - 0.5 * s - g0[k]) / b[k])
            g0[k] = u[0] - 0.5 * s - m * b[k]
        o2 = [i for i in range(3) if i != k]
        area = float(np.prod(np.maximum(hi3[o2] - lo3[o2], 1e-3 * size)))
        per_plane = max(n_edges / len(u), 1.0)
        b[o2] = coarsen * float(
            np.clip(np.sqrt(area * _EDGES / per_plane), b0 / 16, b0)
        )
        if len(u) == 1:
            # one plane (e.g. a 2D layer): one brick deep, the plane in its
            # middle, thick enough for the strokes of incremental edits (see
            # _try_incremental: half widths up to half the margin)
            flat = k
            b[k] = max(float(b[o2].min()), 3.0 * margin * (1 + 1e-6))
            g0[k] = u[0] - 0.5 * b[k]

    def count(b):
        n = np.maximum(
            np.ceil((hi3 + pad + rmax + 1e-6 * size - g0) / b), 1
        ).astype(np.int64)
        if flat is not None:
            n[flat] = 1
        return n

    n = count(b)
    while np.prod(n) > _MAX_BRICKS:
        b = b * 1.25
        if flat is not None:
            g0[flat] = u[0] - 0.5 * b[flat]
        n = count(b)
    return {
        'g0': g0,
        'b': b,
        'n': n,
        'margin': margin,
        'kmargin': _STACK_MARGIN * margin,
        'stack': None if stack is None else stack[0],
        'planes': planes,
    }


def _stack(sh):
    """(axis, plane offsets) if all the shapes are in planes normal to one
    axis, else None."""
    nrm = np.cross(sh['ux'], sh['uy'])
    k = int(np.argmax(np.abs(nrm[0])))
    if not np.allclose(np.abs(nrm[:, k]), 1.0, atol=1e-9):
        return None
    return k, sh['o'][:, k]


def _inside(p, ps, a, b, es, closed):
    """Whether each point p (in the plane of shape ps) is inside its shape
    (even-odd: edges a -> b of shape es, sorted by shape; only closed shapes).

    A horizontal ray from a point to +x crosses an edge only if the point
    is level with it: each edge is tested against those points only (the
    points sorted by shape, then y). The test itself is exact (the same as
    in _FRAG)."""
    inside = np.zeros(len(p), bool)
    sel = np.flatnonzero(closed[ps])
    if not len(sel) or not len(a):
        return inside
    # (sort keys: shape + y scaled to [0, 1), widened for rounding; the
    # candidates are then tested exactly)
    y0 = min(p[sel, 1].min(), a[:, 1].min(), b[:, 1].min())
    span = max(p[sel, 1].max(), a[:, 1].max(), b[:, 1].max()) - y0 or 1.0
    scale = 0.5 / span
    pkey = 2.0 * ps[sel] + (p[sel, 1] - y0) * scale
    order = np.argsort(pkey, kind='stable')
    pkey, sel = pkey[order], sel[order]
    ylo = np.minimum(a[:, 1], b[:, 1])
    yhi = np.maximum(a[:, 1], b[:, 1])
    eps = 1e-9
    i0 = np.searchsorted(pkey, 2.0 * es + (ylo - y0) * scale - eps)
    i1 = np.searchsorted(pkey, 2.0 * es + (yhi - y0) * scale + eps, 'right')
    cnt = np.maximum(i1 - i0, 0)
    if not cnt.sum():
        return inside
    edge = np.repeat(np.arange(len(a)), cnt)
    pt = sel[
        i0[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ]
    ay, by_ = a[edge, 1], b[edge, 1]
    px, py = p[pt, 0], p[pt, 1]
    cross = (ay > py) != (by_ > py)
    with np.errstate(divide='ignore', invalid='ignore'):
        x = a[edge, 0] + (py - ay) * (b[edge, 0] - a[edge, 0]) / (by_ - ay)
    hit = cross & (x > px) & (ps[pt] == es[edge])
    inside[:] = np.bincount(pt[hit], minlength=len(p)) & 1
    return inside


def build_bricks(shapes, grid, rect=None):
    """The lists of the bricks of rect.

    shapes: dict of per-shape arrays (draw order, bottom first): o, ux, uy
    (n, 3): origin and axes of the plane; paths (list of (m, 2), in the
    plane); closed, hw; ids: the index of each (increasing; default:
    0..n-1). grid: see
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
    empty = {
        'segs': np.zeros((0, 4), np.float32),
        'ent': tuple(np.zeros(0, t) for t in (int, int, bool, int, int))
        + (np.zeros((0, 3)),),
    }
    if not len(verts):
        return empty
    kind = edge_kinds(verts, lengths, closed)
    sid = np.repeat(np.arange(n_s), lengths)
    first = np.cumsum(lengths) - lengths
    nxt = np.arange(1, len(verts) + 1)
    nxt[first + lengths - 1] = first
    v3 = o[sid] + verts[:, :1] * ux[sid] + verts[:, 1:] * uy[sid]

    # --- edges (stroked; fill-only bridge pairs cancel) -> bricks nearby:
    # within reach of the brick, exactly along its thinnest axis, and
    # across it, from its center less half its diagonal there
    e = np.flatnonzero(kind > 1.5)
    a3, b3 = v3[e], v3[nxt[e]]
    k = int(np.argmin(b))
    o2 = [i for i in range(3) if i != k]
    # (candidates: the bricks whose box, grown by that, meets the edge)
    grow = np.repeat(reach[sid[e]][:, None], 3, axis=1)
    grow[:, o2] += 0.5 * float(np.linalg.norm(b[o2]))
    # (a stack: along it, less far)
    ks = grid.get('stack')
    if ks is not None:
        reach_s = (hw + grid['kmargin'])[sid[e]]
        grow[:, ks] = np.minimum(grow[:, ks], reach_s)
    grow += 1e-7 * float(np.max(n * b))
    item, ijk = _edge_bricks(a3, b3, grow, g0, b, rlo, rhi, o2[0])
    cen = g0 + (ijk + 0.5) * b
    ai, bi = a3[item], b3[item]
    dk = np.maximum(
        np.maximum(
            np.minimum(ai[:, k], bi[:, k]) - (cen[:, k] + 0.5 * b[k]),
            (cen[:, k] - 0.5 * b[k]) - np.maximum(ai[:, k], bi[:, k]),
        ),
        0.0,
    )
    dx = np.maximum(
        _seg_dist3(cen[:, o2], ai[:, o2], bi[:, o2])
        - 0.5 * float(np.linalg.norm(b[o2])),
        0.0,
    )
    ok = dk**2 + dx**2 <= reach[sid[e]][item] ** 2
    if ks is not None:
        # (the planes of a stack are along its axis: the edge's, exactly)
        cen_s = cen[:, ks]
        ok &= np.abs(ai[:, ks] - cen_s) <= 0.5 * b[ks] + reach_s[item]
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
    ok = dpl <= 0.5 * (np.abs(nrm[k2]) * b).sum(1)
    k2, ijk2 = k2[ok], ijk2[ok]
    brick_s = (ijk2[:, 2] * n[1] + ijk2[:, 1]) * n[0] + ijk2[:, 0]

    # --- entries: (brick, shape), by brick, then by shape (the ids are
    # increasing: the same order), segments sorted with them
    key_e = brick_e * n_s + sid[pe]
    by_key = _radix_argsort(key_e, int(n.prod() * n_s).bit_length())
    pe, key_e = pe[by_key], key_e[by_key]
    run = np.flatnonzero(np.diff(key_e, prepend=-1) != 0)
    # (and the closed shapes' bricks without edges: merged in, the two
    # runs of sorted keys, then the duplicates dropped)
    key_s = brick_s * n_s + k2
    keys = np.concatenate([key_e[run], np.sort(key_s)])
    pos = np.concatenate([run, np.zeros(len(key_s), np.int64)])
    cnt = np.concatenate(
        [np.diff(np.append(run, len(key_e))), np.zeros(len(key_s), np.int64)]
    )
    order = np.argsort(keys, kind='stable')
    keys, pos, cnt = keys[order], pos[order], cnt[order]
    first_of_key = np.diff(keys, prepend=-1) != 0
    keys, pos, cnt = keys[first_of_key], pos[first_of_key], cnt[first_of_key]
    ent_brick, ent_local = keys // n_s, keys % n_s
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
    fe = np.flatnonzero(kind > 0)
    inside = _inside(
        ref, ent_local, verts[fe], verts[nxt[fe]], sid[fe], closed
    )
    keep = inside | (cnt > 0)
    ent_brick, ent_local = ent_brick[keep], ent_local[keep]
    pos, cnt, ref, inside = pos[keep], cnt[keep], ref[keep], inside[keep]
    # (from the brick center: the reference point; from it: the segments,
    # so that all stays small, for precision)
    rel = rel[keep]
    nk = nrm[ent_local]
    ref3 = -(rel * nk).sum(1)[:, None] * nk
    seg_ent = np.repeat(np.arange(len(cnt)), cnt)
    first_seg = np.cumsum(cnt) - cnt
    src = pe[pos[seg_ent] + np.arange(len(seg_ent)) - first_seg[seg_ent]]
    r2 = ref[seg_ent]
    segs = np.hstack([verts[src] - r2, verts[nxt[src]] - r2]).astype(
        np.float32
    )
    # (nearest to the reference point first: see the early exit in _FRAG;
    # one key, the entry + the distance scaled to [0, 1))
    dist = _seg_dist0(segs)
    key = seg_ent + dist / (1.0001 * dist.max(initial=0.0) + 1e-300)
    segs = segs[np.argsort(key, kind='stable')]
    return {
        'segs': segs,
        'ent': (ent_brick, ids[ent_local], inside, first_seg, cnt, ref3),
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


def _moved(old, new, closed, tol):
    """The points of old and new paths on the edges that differ (a run of
    points edited, inserted or deleted), or None (most of the path)."""
    n0, n1 = len(old), len(new)
    m = min(n0, n1)
    if m < 3:
        return None
    diff = np.any(np.abs(old[:m] - new[:m]) > tol, axis=1)
    pre = int(np.argmax(diff)) if diff.any() else m
    diff = np.any(np.abs(old[n0 - m :][::-1] - new[n1 - m :][::-1]) > tol, 1)
    suf = int(np.argmax(diff)) if diff.any() else m
    suf = min(suf, m - pre)
    if n0 == n1 and pre == m:
        return np.zeros((0, 2))
    # (the points from the one before the run to the one after it)
    out = []
    for q, nq in ((old, n0), (new, n1)):
        i = np.arange(pre - 1, nq - suf + 1)
        if 2 * len(i) > nq:
            return None
        i = i % nq if closed else i[(i >= 0) & (i < nq)]
        out.append(q[i])
    return np.vstack(out)


def _balls(sh, ks, g0):
    """A bounding ball around each of shapes ks (including stroke):
    (center - g0, radius)."""
    verts, lengths = flatten([sh['paths'][k] for k in ks])
    out = np.zeros((len(ks), 4))
    out[:, 3] = -1.0
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        mid = 0.5 * (
            np.minimum.reduceat(verts, first, axis=0)
            + np.maximum.reduceat(verts, first, axis=0)
        )
        d2 = ((verts - np.repeat(mid, lengths[ne], axis=0)) ** 2).sum(1)
        k = np.asarray(ks, np.int64)[ne]
        out[ne, :3] = (
            sh['o'][k]
            + mid[:, :1] * sh['ux'][k]
            + mid[:, 1:] * sh['uy'][k]
            - g0
        )
        out[ne, 3] = np.sqrt(np.maximum.reduceat(d2, first)) + sh['hw'][k]
    return out


def _outlines(sh):
    """Per shape: (vertex count, perimeter, in-plane width & height)."""
    verts, lengths = flatten(sh['paths'])
    per = np.zeros(len(lengths))
    wh = np.zeros((len(lengths), 2))
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        nxt = np.arange(1, len(verts) + 1)
        nxt[first + lengths[ne] - 1] = first
        diff = verts[nxt] - verts
        edge = np.sqrt((diff * diff).sum(1))
        per[ne] = np.add.reduceat(edge, first)
        wh[ne] = np.maximum.reduceat(verts, first) - np.minimum.reduceat(
            verts, first
        )
    return lengths, per, wh


def _estimate_texels(sh, outlines, grid):
    """Closed-form estimate of brick list texels for sizing the grid once."""
    lengths, per, wh = outlines
    b, hw = grid['b'], sh['hw']
    reach = hw + grid['margin']
    k = grid['stack']
    if k is None:
        k = int(np.argmin(b))
    o2 = [i for i in range(3) if i != k]
    rho = reach + 0.5 * float(np.linalg.norm(b[o2]))
    box = (wh[:, 0] + 2 * rho) * (wh[:, 1] + 2 * rho)
    if grid['stack'] is not None:
        deep = 1.0 + 2.0 * np.minimum(hw + grid['kmargin'], reach) / b[k]
        unit = float(np.prod(b[o2])) / deep
        around = 2 * rho * per
        end = np.pi * rho**2
        inner = wh.prod(1)
    else:
        unit = float(np.prod(b))
        around = np.pi * rho**2 * per
        end = 4 / 3 * np.pi * rho**3
        thick = (np.abs(np.cross(sh['ux'], sh['uy'])) * b).sum(1)
        inner = wh.prod(1) * thick
        box = box * np.maximum(2 * rho, thick)
    segs = around + lengths * end
    ents = np.minimum(around + end + np.where(sh['closed'], inner, 0.0), box)
    return float(((segs + 2 * ents) / unit).sum())


def _pack_rows_no_wrap(segs, starts, counts, width):
    """Pack each shape's contiguous segment run into one texture row."""
    ends = np.cumsum(counts)
    row_ends = []
    last = 0
    while last < len(ends):
        used = ends[last - 1] if last else 0
        last = int(np.searchsorted(ends, used + width, side='right'))
        row_ends.append(last)
    if len(row_ends) * width > _MAX_TEXELS:
        return None
    out = np.zeros((len(row_ends), width, 4), np.float32)
    new_starts = np.empty(len(counts), np.float32)
    i = 0
    for row, end in enumerate(row_ends):
        src = starts[i]
        data = segs[src : ends[end - 1]]
        out[row, : len(data)] = data
        new_starts[i:end] = starts[i:end] - src + row * width
        i = end
    return out, new_starts


def _direct_build(sh, stack_k, base_pt=None):
    """Build direct tight-AABB quad data for a parallel stack of small shapes.

    Returns dict or None if any shape exceeds _DIRECT_MAX_SEG or has duplicate
    bridge edges (holes) — those use the brick grid instead.
    """
    n_s = len(sh['paths'])
    if not n_s:
        return None
    if any(len(path) > _DIRECT_MAX_SEG for path in sh['paths']):
        return None
    verts, lengths = flatten(sh['paths'])
    if not len(verts):
        return None
    closed = sh['closed']
    kind = edge_kinds(verts, lengths, closed)
    if np.any(kind == 1.0):
        return None

    ux = sh['ux'][0]
    uy = sh['uy'][0]
    if not (np.all(sh['ux'] == ux) and np.all(sh['uy'] == uy)):
        return None
    nrm = np.cross(ux, uy)
    o_all = sh['o']
    center_layer = base_pt is None
    if center_layer:
        base_pt = (o_all.min(0) + o_all.max(0)) / 2
    rel_o = o_all - base_pt
    z_off = rel_o @ nrm
    ox_base = rel_o @ ux
    oy_base = rel_o @ uy

    first = np.cumsum(lengths) - lengths
    ne = np.flatnonzero(lengths > 0)
    lo2 = np.zeros((n_s, 2), np.float64)
    hi2 = np.zeros((n_s, 2), np.float64)
    if len(ne):
        lo2[ne] = np.minimum.reduceat(verts, first[ne], axis=0)
        hi2[ne] = np.maximum.reduceat(verts, first[ne], axis=0)
    mid2 = 0.5 * (lo2 + hi2)
    # Store shape segments relative to shape center mid2 (exact far from origin!)
    box = np.hstack([lo2 - mid2, hi2 - mid2]).astype(np.float32)

    # Check total in-plane span for float32 guard
    w_lo = np.column_stack([ox_base + lo2[:, 0], oy_base + lo2[:, 1]])
    w_hi = np.column_stack([ox_base + hi2[:, 0], oy_base + hi2[:, 1]])
    lo, hi = w_lo.min(0), w_hi.max(0)
    footprint = (w_hi - w_lo + 2 * sh['hw'][:, None]).prod(1)
    area = float(np.prod(hi - lo))
    center = (lo + hi) / 2 if center_layer else np.zeros(2)
    base_pt = base_pt + center[0] * ux + center[1] * uy
    span_xy = 2 * float(np.max(np.maximum(abs(lo - center), abs(hi - center))))
    ox = ox_base + mid2[:, 0] - center[0]
    oy = oy_base + mid2[:, 1] - center[1]
    # Build segments (ax, ay, ex, ey) relative to shape center
    sid = np.repeat(np.arange(n_s, dtype=np.int64), lengths)
    n_v = len(verts)
    nxt = np.arange(1, n_v + 1, dtype=np.int64)
    last = first + lengths - 1
    nz = lengths > 0
    nxt[last[nz]] = first[nz]
    e_idx = np.flatnonzero(kind > 1.5)
    s_sid = sid[e_idx]
    a_loc = verts[e_idx] - mid2[s_sid]
    b_loc = verts[nxt[e_idx]] - mid2[s_sid]
    segs = np.hstack([a_loc, b_loc - a_loc]).astype(np.float32)
    counts = np.bincount(s_sid, minlength=n_s).astype(np.int64)
    starts = np.cumsum(counts) - counts

    if len(segs) > _MAX_TEXELS - _TEX_WIDTH:
        return None
    width = min(_TEX_WIDTH, 1 << max(0, len(segs) - 1).bit_length())
    packed = _pack_rows_no_wrap(segs, starts, counts, width)
    if packed is None:
        return None
    tex_arr, tex_starts = packed
    # Direct quads determine fill parity by casting to infinity.
    org = np.column_stack(
        [ox, oy, z_off.astype(np.float32), sh['hw'].astype(np.float32)]
    ).astype(np.float32)
    seg_attr = np.column_stack(
        [
            tex_starts,
            counts.astype(np.float32),
            closed.astype(np.float32),
            np.zeros(n_s, np.float32),
        ]
    ).astype(np.float32)
    fill = np.asarray(sh['fill'], np.float32)
    edge = np.asarray(sh['edge'], np.float32)
    # Sort keys for both camera directions (+nrm / -nrm), keeping shape_id order
    # ascending within each plane.
    shape_id = np.arange(n_s, dtype=np.int64)
    order_pos = np.lexsort(
        (shape_id, z_off)
    )  # looking along -nrm: small z first
    order_neg = np.lexsort(
        (shape_id, -z_off)
    )  # looking along +nrm: large z first
    z_pos = z_off[order_pos]
    z_neg = -z_off[order_neg]
    rank = np.empty(n_s, np.float32)
    rank[order_pos] = np.arange(n_s, dtype=np.float32)
    # Check if any opaque shapes exist (for 2-pass early-Z)
    is_opaque = (closed & (fill[:, 3] >= 1.0)) | (
        (sh['hw'] > 0) & (edge[:, 3] >= 1.0)
    )
    has_opaque = bool(np.any(is_opaque))
    # Check if any two shapes share the same plane (need rank tie-break bias)
    has_coplanar = bool(len(z_off) > 1 and np.any(np.diff(z_pos) == 0))
    return {
        'n': n_s,
        'ux': ux.astype(np.float32),
        'uy': uy.astype(np.float32),
        'uz': nrm.astype(np.float32),
        'base_pt': base_pt,
        'stack_k': stack_k,
        'span_xy': span_xy,
        'overdraw': float(footprint.sum()) / area if area else 0.0,
        'box': box,
        'org': org,
        'seg': seg_attr,
        'fill': fill,
        'edge': edge,
        'rank': rank,
        'is_opaque': is_opaque,
        'has_opaque': has_opaque,
        'has_coplanar': has_coplanar,
        'order_pos': order_pos.astype(np.uint32),
        'order_neg': order_neg.astype(np.uint32),
        'z_pos': z_pos,
        'z_neg': z_neg,
        'tex_arr': tex_arr,
    }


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


def _near(sh, grid, lo, hi):
    """The shapes (by their aabb) within reach of the bricks lo..hi."""
    g0, b = grid['g0'], grid['b']
    wlo, whi = g0 + lo * b, g0 + (hi + 1) * b
    rs = (sh['hw'] + grid['margin'] + 0.5 * float(np.linalg.norm(b)))[:, None]
    return np.flatnonzero(
        np.all(sh['aabb'][:, :3] - rs <= whi, axis=1)
        & np.all(sh['aabb'][:, 3:] + rs >= wlo, axis=1)
    )


def _build_all(sh, grid, ks):
    """build_bricks of shapes ks in all the grid: [(lists, rect)], in slabs
    of the grid (along its longest axis) built in threads (numpy releases
    the GIL in most of the work), if there are many points."""
    n = grid['n']
    ax = int(np.argmax(n))
    n_v = sum(len(sh['paths'][k]) for k in ks)
    k = min(_THREADS, int(n[ax]), max(n_v // _PER_THREAD, 1))
    if k == 1:
        rect = (np.zeros(3, np.int64), n - 1)
        return [(build_bricks(_subset(sh, ks), grid), rect)]
    cuts = np.linspace(0, n[ax], k + 1).astype(np.int64)
    rects = []
    for i in range(k):
        lo, hi = np.zeros(3, np.int64), n - 1
        lo[ax], hi[ax] = cuts[i], cuts[i + 1] - 1
        rects.append((lo, hi))

    def build(rect):
        near = np.intersect1d(ks, _near(sh, grid, *rect))
        return build_bricks(_subset(sh, near), grid, rect), rect

    with ThreadPoolExecutor(k) as pool:
        return list(pool.map(build, rects))


class ShapesBricksVisual(Visual):
    """Shapes in any planes, ray-traced through 3D bricks (experimental).

    Small shapes in a parallel stack can draw directly through a quad shader.
    Large shapes, crossing planes and edge-on views use the brick grid.
    """

    def __init__(self) -> None:
        super().__init__(vcode=_VERT, fcode=_frag_code())
        self._corner_vbo = gloo.VertexBuffer(_box_template())
        self._draw_mode = 'triangles'
        p = self.shared_program
        p['a_corner'] = self._corner_vbo
        p['u_opacity'] = 1.0
        self.set_gl_state('translucent', depth_test=True)
        self._n = 0
        self._box = None
        self._sh = None
        self._grid = None
        self._bricks_dirty = False
        self.last_edit = (
            None  # (edit kind, number of shapes or bricks updated)
        )
        self._cap = 0
        self._top = 0
        self._d = np.zeros((0, 4), np.float32)
        self._bricks = np.zeros((0, 4), np.float32)
        self._tex = self._tex_bricks = self._tex_coarse = None
        self._slab = None
        self._flat_view = False
        p['u_slab'] = (0.0, 0.0, 1.0, 0.0)
        p['u_slab_range'] = (0.0, 0.0)
        p['u_fade'] = 0.0
        p['u_stack'] = (0.0, 0.0, 0.0, 0.0)
        p['u_hw_max'] = 0.0
        p['u_move'] = (0.0, 0.0, 0.0, 0.0)
        p['u_ordered'] = 0.0
        p['u_slab_stack'] = 0.0
        self._move = None  # (shapes dragged, the latest shapes)
        self._settle_timer = None
        # Direct draw path for parallel stacks
        self._direct = None
        self._direct_gpu = None
        self._quad_prog = None
        self.freeze()

    # --- data

    def set_slab(self, axis=None, lo=0.0, hi=0.0, fade=0.0, flat_view=False):
        """Only draw what is between lo and hi along axis (visual coordinates:
        a vector, or None: all), fading by fade from the middle to the ends.

        flat_view: a 2D view (looking along z): z is drawn with a depth of
        its own, so that the whole grid is in the depth range.
        """
        if axis is not None:
            axis = np.asarray(axis, np.float64)
            axis = axis / np.linalg.norm(axis)
            self._slab = (axis, float(lo), float(hi), float(fade))
        else:
            self._slab = None
        self._flat_view = bool(flat_view)
        self.update()

    def set_planes(self, planes):
        """Set the shapes of each stack of parallel planes.

        planes: (key, matrix, data) for each stack: matrix: 4x4 (orthonormal)
        planes (x, y, z = the offset of each shape) -> visual; data: dict of
        paths ((N, 2) in the planes), closed, fill_color, edge_color,
        edge_width, z (offset of each shape, or None) and sources (the
        arrays the paths come from). Edits of a few shapes (by their
        sources) rebuild only the bricks around them."""
        sh = _gather(planes)
        if self._try_move(sh):
            self.update()
            return
        self._set_shapes(sh)

    def _clear_bricks(self):
        self._box = self._grid = None
        self._d = self._bricks = np.empty((0, 4), np.float32)
        for tex in (self._tex, self._tex_bricks, self._tex_coarse):
            if tex is not None:
                tex.delete()
        self._tex = self._tex_bricks = self._tex_coarse = None

    def _clear_direct_gpu(self):
        if self._direct_gpu is not None:
            for obj in self._direct_gpu.values():
                if isinstance(
                    obj, (gloo.Texture2D, gloo.VertexBuffer, gloo.IndexBuffer)
                ):
                    obj.delete()
            self._direct_gpu = None

    def _set_shapes(self, sh):
        self._end_move()
        if sh is None:
            self._n = 0
            self._sh = None
            self._direct = None
            self._clear_direct_gpu()
            self._clear_bricks()
            self._bricks_dirty = False
            self.update()
            return
        # Small shapes in a parallel stack defer the brick grid until a
        # view needs it.
        stack = _stack(sh)
        if stack is not None:
            if self._try_direct_incremental(sh, stack):
                self.update()
                return
            direct = _direct_build(sh, stack[0])
            if direct is not None:
                self._sh = sh
                self._n = len(sh['paths'])
                self._direct = direct
                self._clear_direct_gpu()
                self._clear_bricks()
                self._bricks_dirty = True
                self.last_edit = ('direct', self._n)
                self.update()
                return
        # Otherwise (non-parallel/crossing, huge shapes, or hole bridges):
        # build or update the brick grid.
        if not self._try_incremental(sh):
            self._full(sh)
        self._bricks_dirty = False
        self._clear_direct_gpu()
        self._direct = None
        self.update()

    def _try_direct_incremental(self, sh, stack):
        """Update colors and single-shape edits that fit the existing buffers."""
        dr = self._direct
        old = self._sh
        if dr is None or old is None or stack[0] != dr['stack_k']:
            return False
        n = len(sh['paths'])
        if n != dr['n']:
            return False
        if not all(
            np.array_equal(sh[k], old[k])
            for k in ('closed', 'hw', 'o', 'ux', 'uy')
        ):
            return False
        changed = [
            i
            for i, (source, previous) in enumerate(
                zip(sh['sources'], old['sources'], strict=True)
            )
            if source is None or source is not previous
        ]
        if len(changed) > 1:
            return False
        recolor_fill = np.flatnonzero(
            np.any(sh['fill'] != old['fill'], axis=1)
        )
        recolor_edge = np.flatnonzero(
            np.any(sh['edge'] != old['edge'], axis=1)
        )
        recolored = np.union1d(recolor_fill, recolor_edge)
        if changed:
            k = changed[0]
            subset = _subset(sh, changed)
            subset['fill'] = sh['fill'][changed]
            subset['edge'] = sh['edge'][changed]
            replacement = _direct_build(subset, stack[0], dr['base_pt'])
            start, count = map(int, dr['seg'][k, :2])
            if replacement is None or replacement['seg'][0, 1] != count:
                return False
            dr['span_xy'] = max(dr['span_xy'], replacement['span_xy'])
            width = dr['tex_arr'].shape[1]
            row, col = divmod(start, width)
            data = replacement['tex_arr'].reshape(-1, 4)[:count]
            if count:
                dr['tex_arr'][row, col : col + count] = data
                if self._direct_gpu is not None:
                    self._direct_gpu['tex'].set_data(
                        data[None], offset=(row, col)
                    )
            for attr in ('box', 'org'):
                dr[attr][k] = replacement[attr][0]
                if self._direct_gpu is not None:
                    self._direct_gpu[f'a_{attr}'].set_subdata(
                        np.repeat(dr[attr][k : k + 1], 4, axis=0),
                        offset=4 * k,
                    )
            self._bricks_dirty = True
        elif 'aabb' in old:
            sh['aabb'] = old['aabb']
        if not len(recolored):
            self._sh = sh
            self.last_edit = ('direct', len(changed))
            return True
        fill = np.asarray(sh['fill'], np.float32)
        edge = np.asarray(sh['edge'], np.float32)
        dr['fill'] = fill
        dr['edge'] = edge
        is_opaque = (sh['closed'] & (fill[:, 3] >= 1.0)) | (
            (sh['hw'] > 0) & (edge[:, 3] >= 1.0)
        )
        dr['is_opaque'] = is_opaque
        dr['has_opaque'] = bool(np.any(is_opaque))
        if self._direct_gpu is not None:
            gpu = self._direct_gpu
            if len(recolor_fill):
                gpu['a_fill'].set_data(np.repeat(fill, 4, axis=0))
            if len(recolor_edge):
                gpu['a_edge'].set_data(np.repeat(edge, 4, axis=0))
            gpu['ibo_key'] = None
        self._sh = sh
        if self._grid is not None and not self._bricks_dirty:
            self._write_shapes(recolored)
        self.last_edit = ('direct', len(set(changed).union(recolored)))
        return True

    def _ensure_bricks(self):
        """Build the brick grid lazily if the current layer deferred it."""
        if self._bricks_dirty and self._sh is not None:
            last_edit = self.last_edit
            self._full(self._sh)
            self._bricks_dirty = False
            self.last_edit = last_edit
            if self._move is not None:
                self._flag(self._move['ids'], 1.0)

    # --- drags: shapes translated in their plane are drawn from their
    # existing quads/bricks offset by u_move until they stop moving

    def _try_move(self, sh):
        old = self._sh
        if sh is None or old is None or not self._flat_view:
            return False
        n = len(old['paths'])
        if len(sh['paths']) != n:
            return False
        if not all(
            np.array_equal(sh[k], old[k])
            for k in ('closed', 'hw', 'o', 'ux', 'uy', 'fill', 'edge')
        ):
            return False
        ids = [
            k for k in range(n) if sh['sources'][k] is not old['sources'][k]
        ]
        if not ids:
            return False
        dr = self._direct
        grid = self._grid
        if dr is not None and dr['stack_k'] == 2:
            tol = 1e-5 * max(dr['span_xy'], 1.0)
            d = None
            for k in ids:
                a, b = old['paths'][k], sh['paths'][k]
                if len(a) != len(b) or not len(a):
                    return False
                dk = b[0] - a[0]
                if d is None:
                    d = dk
                if np.abs(dk - d).max() > tol or np.abs(b - a - d).max() > tol:
                    return False
            d3 = d[0] * sh['ux'][ids[0]] + d[1] * sh['uy'][ids[0]]
            if self._move is not None and self._move['ids'] != ids:
                self._flag(self._move['ids'], 0.0)
            self._flag(ids, 1.0)
            self._move = {'ids': ids, 'latest': sh, 'd3': d3}
            if self._settle_timer is None:
                from vispy import app

                self._settle_timer = app.Timer(
                    interval=0.3, connect=self._settle, iterations=1
                )
            self._settle_timer.stop()
            self._settle_timer.start()
            self.last_edit = ('move', 0)
            return True
        if grid is None or grid['stack'] != 2 or grid['n'][2] != 1:
            return False
        # (float32 data: translations are exact to about 1e-7 of the
        # coordinates; the shapes are rebuilt exactly when they settle)
        tol = 1e-5 * float(np.max(grid['n'] * grid['b']))
        d = None
        for k in ids:
            a, b = old['paths'][k], sh['paths'][k]
            if len(a) != len(b) or not len(a):
                return False
            dk = b[0] - a[0]
            if d is None:
                d = dk
            if np.abs(dk - d).max() > tol or np.abs(b - a - d).max() > tol:
                return False
        d3 = d[0] * sh['ux'][ids[0]] + d[1] * sh['uy'][ids[0]]
        # (staying in the grid)
        box = old['aabb'][ids]
        r = (sh['hw'][ids] + grid['margin'])[:, None]
        g0 = grid['g0']
        g1 = g0 + grid['n'] * grid['b']
        if np.any(box[:, :3] + d3 - r < g0) or np.any(
            box[:, 3:] + d3 + r > g1
        ):
            return False
        if self._move is not None and self._move['ids'] != ids:
            self._flag(self._move['ids'], 0.0)
        self._flag(ids, 1.0)
        self.shared_program['u_move'] = (*d3, 1.0)
        self._move = {'ids': ids, 'latest': sh, 'd3': d3}
        if self._settle_timer is None:
            from vispy import app

            self._settle_timer = app.Timer(
                interval=0.3, connect=self._settle, iterations=1
            )
        self._settle_timer.stop()
        self._settle_timer.start()
        self.last_edit = ('move', 0)
        return True

    def _flag(self, ids, value):
        """Flag shapes ids as moving (1) or not (0)."""
        if self._grid is not None and not self._bricks_dirty and len(self._d):
            tab = self._d[: _ROW * self._cap].reshape(self._cap, _ROW, 4)
            tab[ids, 1, 0] = value
            self._upload(_ROW * min(ids), _ROW * max(ids) + _ROW)
        dr = self._direct
        if dr is None:
            return
        if not np.any(dr['seg'][ids, 3] != value):
            return
        dr['seg'][ids, 3] = value
        if self._direct_gpu is not None:
            lo, hi = min(ids), max(ids) + 1
            self._direct_gpu['a_seg'].set_subdata(
                np.repeat(dr['seg'][lo:hi], 4, axis=0), offset=4 * lo
            )

    def _end_move(self):
        if self._move is None:
            return
        if self._settle_timer is not None:
            self._settle_timer.stop()
        self._flag(self._move['ids'], 0.0)
        self.shared_program['u_move'] = (0.0, 0.0, 0.0, 0.0)
        self._move = None

    def _settle(self, event=None):
        """Build the bricks/quads of the shapes where they were dragged to."""
        if self._move is None:
            return
        self._set_shapes(self._move['latest'])

    def _full(self, sh):
        all_k = np.arange(len(sh['paths']))
        sh['aabb'], v3 = _aabb(sh, all_k)
        n_s = len(sh['paths'])
        stack = _stack(sh)
        cap = n_s + max(64, n_s // 4)

        def texels(outs):
            lists = sum(len(o['segs']) + 2 * len(o['ent'][0]) for o in outs)
            return _ROW * cap + lists

        # Closed-form texel estimate: size the grid once without sampling
        # trial builds; retry coarser only if the actual build exceeded budget.
        outlines = _outlines(sh)
        levels = 1.5 ** np.arange(12)
        for coarsen in levels:
            grid = make_grid(
                v3, sh['hw'], stack=stack, n_edges=len(v3), coarsen=coarsen
            )
            if coarsen < levels[-1]:
                lists = _estimate_texels(sh, outlines, grid)
                if (_ROW * cap + lists) * 1.5 > _MAX_TEXELS:
                    continue
            chunks = _build_all(sh, grid, all_k)
            need = texels([o for o, _ in chunks])
            if need * 1.5 <= _MAX_TEXELS:
                break
        n = grid['n']
        self._grid = grid
        self._sh = sh
        self._cap = cap
        self._top = _ROW * self._cap
        rows = -(-int(need * 1.5) // _TEX_WIDTH) + 1
        self._d = np.zeros((rows * _TEX_WIDTH, 4), np.float32)
        self._bricks = np.zeros((n[2] * n[1] * n[0], 4), np.float32)
        self._write_shapes(np.arange(n_s), upload=False)
        for out, rect in chunks:
            self._append(out, rect, upload=False)
        self._tex = gloo.Texture2D(
            self._d.reshape(rows, _TEX_WIDTH, 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        bricks = _rows(self._bricks)
        self._tex_bricks = gloo.Texture2D(
            bricks,
            internalformat='rgba32f',
            interpolation='nearest',
        )
        self._tex_coarse = None
        self._upload_coarse()
        self._sync_march_uniforms(
            self.shared_program, rows, bricks.shape[1::-1]
        )
        self._box = (grid['g0'], grid['g0'] + n * grid['b'])
        self._n = n_s
        self.last_edit = ('full', len(self._bricks))

    def _sync_march_uniforms(self, p, data_rows, bricks_shape):
        grid = self._grid
        n = grid['n']
        p['u_data'] = self._tex
        p['u_tex_shape'] = (_TEX_WIDTH, data_rows)
        p['u_tex_inv'] = (1.0 / _TEX_WIDTH, 1.0 / data_rows)
        p['u_bricks'] = self._tex_bricks
        p['u_bricks_shape'] = bricks_shape
        p['u_bricks_inv'] = (1.0 / bricks_shape[0], 1.0 / bricks_shape[1])
        p['u_coarse'] = self._tex_coarse
        cs = self._tex_coarse.shape[1::-1]
        p['u_coarse_shape'] = cs
        p['u_coarse_inv'] = (1.0 / cs[0], 1.0 / cs[1])
        p['u_nc'] = (-(-n // 4)).astype(np.float32)
        p['u_margin'] = float(grid['margin'])
        p['u_b'] = grid['b'].astype(np.float32)
        k = grid['stack']
        p['u_stack'] = (
            (0.0, 0.0, 0.0, 0.0) if k is None else (*np.eye(3)[k], 1.0)
        )
        p['u_hw_max'] = float(self._sh['hw'].max(initial=0.0))
        p['u_n'] = n.astype(np.float32)

    def _write_shapes(self, ks, upload=True):
        ks = np.asarray(ks, np.int64)
        if not len(ks):
            return
        sh = self._sh
        tab = self._d[: _ROW * self._cap].reshape(self._cap, _ROW, 4)
        tab[ks, 0] = _balls(sh, ks, self._grid['g0'])
        tab[ks, 1, :3] = 0
        tab[ks, 1, 3] = sh['hw'][ks]
        tab[ks, 2, :3] = sh['ux'][ks]
        tab[ks, 2, 3] = sh['closed'][ks]
        tab[ks, 3, :3] = sh['uy'][ks]
        tab[ks, 3, 3] = 0
        tab[ks, 4] = sh['fill'][ks]
        tab[ks, 5] = sh['edge'][ks]
        if upload:
            self._upload(_ROW * int(ks.min()), _ROW * int(ks.max()) + _ROW)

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
        n = self._grid['n']
        k = self._grid['stack']
        off = np.zeros(n_e)
        if k is not None and n_e:
            # a stack: the plane of each entry, from its brick's center along
            # the stack axis; in each brick, by plane, then by shape (a slab
            # along the stack: one run of them, found by a binary search)
            g0, b = self._grid['g0'], self._grid['b']
            cell = (
                ent_brick // (n[0] * n[1]),
                (ent_brick // n[0]) % n[1],
                ent_brick % n[0],
            )[::-1][k]
            off = self._sh['o'][ent_shape, k] - (g0[k] + (cell + 0.5) * b[k])
            order = np.lexsort((ent_shape, off, ent_brick))
            ent_brick, ent_shape, inside = (
                ent_brick[order],
                ent_shape[order],
                inside[order],
            )
            pos, cnt, ref, off = pos[order], cnt[order], ref[order], off[order]
        d = self._d
        d[o_seg:o_ent] = segs
        ent = d[o_ent:end].reshape(n_e, 2, 4)
        ent[:, 0, 0] = np.where(inside, -(ent_shape + 1), ent_shape + 1)
        ent[:, 0, 1] = pos + o_seg
        ent[:, 0, 2] = cnt
        ent[:, 0, 3] = off
        ent[:, 1, :3] = ref
        ent[:, 1, 3] = 0
        self._top = end
        # the bricks of rect: their new lists (or none)
        lo, hi = rect
        _, ijk = _expand3(lo[None], hi[None])
        bi = (ijk[:, 2] * n[1] + ijk[:, 1]) * n[0] + ijk[:, 0]
        self._bricks[bi] = (0, 0, -1e30, 1e30)
        if n_e:
            run = np.flatnonzero(np.diff(ent_brick, prepend=-1) != 0)
            counts = np.diff(np.append(run, n_e))
            self._bricks[ent_brick[run], 0] = o_ent + 2 * run
            self._bricks[ent_brick[run], 1] = counts
            if k is not None:
                self._bricks[ent_brick[run], 2] = np.minimum.reduceat(off, run)
                self._bricks[ent_brick[run], 3] = np.maximum.reduceat(off, run)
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
        coarse = np.zeros((int(np.prod(nc)), 4), np.float32)
        coarse[:, 0] = occ.reshape(-1)
        p = self.shared_program
        coarse = _rows(coarse)
        if self._tex_coarse is None:
            self._tex_coarse = gloo.Texture2D(
                coarse, internalformat='rgba32f', interpolation='nearest'
            )
            p['u_coarse'] = self._tex_coarse
        else:
            self._tex_coarse.set_data(coarse)
        cs = coarse.shape[1::-1]
        p['u_coarse_shape'] = cs
        p['u_coarse_inv'] = (1.0 / cs[0], 1.0 / cs[1])
        p['u_nc'] = nc.astype(np.float32)

    def _try_incremental(self, sh):
        old = self._sh
        if old is None or self._grid is None or self._bricks_dirty:
            return False
        n_old, n = len(old['paths']), len(sh['paths'])
        if n not in (n_old, n_old + 1) or n > self._cap:
            return False
        m = n_old
        grid = self._grid
        tol = 1e-9 * float(np.max(grid['n'] * grid['b']))
        # (moved to another plane, or a new width or closedness)
        moved = (
            (sh['closed'][:m] != old['closed'][:m])
            | (sh['hw'][:m] != old['hw'][:m])
            | np.any(np.abs(sh['o'][:m] - old['o'][:m]) > tol, axis=1)
            | np.any(np.abs(sh['ux'][:m] - old['ux'][:m]) > 1e-12, axis=1)
            | np.any(np.abs(sh['uy'][:m] - old['uy'][:m]) > 1e-12, axis=1)
        )
        edited = np.array(
            [
                sh['sources'][k] is None
                or sh['sources'][k] is not old['sources'][k]
                for k in range(m)
            ],
            bool,
        )
        changed = np.flatnonzero(edited | moved).tolist()
        if n > m:
            changed.append(m)
        if len(changed) > max(8, n // 64):
            return False
        aabb = np.vstack([old['aabb'][:m], np.full((n - m, 6), np.nan)])
        if changed:
            aabb[changed] = _aabb(sh, changed)[0]
        sh['aabb'] = aabb
        # (the grid stays: strokes within the margin, shapes in the grid,
        # a stack stays one)
        if float(sh['hw'].max(initial=0.0)) * 2.0 > grid['margin'] + 1e-12:
            return False
        k = grid['stack']
        if changed and k is not None:
            nrm = np.cross(sh['ux'][changed], sh['uy'][changed])
            if not np.allclose(np.abs(nrm[:, k]), 1.0, atol=1e-9):
                return False
        self.shared_program['u_hw_max'] = float(sh['hw'].max(initial=0.0))
        g0, b, nb = grid['g0'], grid['b'], grid['n']
        reach = sh['hw'] + grid['margin']
        half = 0.5 * float(np.linalg.norm(b))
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
        # the bricks around the old and new outlines (of a shape in the same
        # plane: only around its edges that moved, as which bricks are
        # inside it changes only between the old and new edges)
        boxes, rr, olds = [], [], []
        for k in changed:
            pts = None
            if k < m and not moved[k]:
                pts = _moved(
                    old['paths'][k], sh['paths'][k], sh['closed'][k], tol
                )
            if pts is None:
                boxes.append(sh['aabb'][k])
                rr.append(reach[k])
                if k < m:
                    olds.append(k)
            elif len(pts):
                p3 = (
                    sh['o'][k]
                    + pts[:, :1] * sh['ux'][k]
                    + pts[:, 1:] * sh['uy'][k]
                )
                boxes.append(np.r_[p3.min(0), p3.max(0)])
                rr.append(reach[k])
        if olds:
            boxes += list(old['aabb'][olds])
            rr += list(old['hw'][olds] + grid['margin'])
        if not boxes:
            self._write_shapes(sorted(set(changed) | set(recolor.tolist())))
            self.last_edit = ('incremental', 0)
            return True
        boxes = np.vstack(boxes)
        rr = np.asarray(rr, np.float64)[:, None] + half
        ok = np.all(np.isfinite(boxes), axis=1)
        boxes, rr = boxes[ok], rr[ok]
        lo = np.floor((boxes[:, :3] - rr - g0) / b).astype(np.int64).min(0)
        hi = np.floor((boxes[:, 3:] + rr - g0) / b).astype(np.int64).max(0)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, nb - 1)
        if np.prod(hi - lo + 1) > 0.5 * np.prod(nb):
            return False  # (most of the grid: as fast rebuilt, and compact)
        out = build_bricks(
            _subset(sh, _near(sh, grid, lo, hi)), grid, (lo, hi)
        )
        self._write_shapes(sorted(set(changed) | set(recolor.tolist())))
        if not self._append(out, (lo, hi)):
            return False  # (no room: rebuilt)
        n_b = int(np.prod(hi - lo + 1))
        # (the rows of the bricks of rect, in z, y, x order)
        nb = self._grid['n']
        first = int((lo[2] * nb[1] + lo[1]) * nb[0] + lo[0])
        last = int((hi[2] * nb[1] + hi[1]) * nb[0] + hi[0])
        w = min(len(self._bricks), _TEX_WIDTH)
        r0, r1 = first // w, last // w + 1
        rows = _rows(self._bricks[r0 * w : r1 * w])
        if rows.shape[1] < w:  # (one partial row)
            rows = np.pad(rows, ((0, 0), (0, w - rows.shape[1]), (0, 0)))
        self._tex_bricks.set_data(rows, offset=(r0, 0))
        self._upload_coarse()
        self.last_edit = ('incremental', n_b)
        return True

    # --- direct draw

    def _direct_fits(self, fb_to_vis, px, opacity):
        """Check whether the current view & gl state can use the fast quad
        path; returns clip rect (x0, y0, x1, y1) or None."""
        dr = self._direct
        if dr is None:
            return None
        if self._flat_view and dr['stack_k'] != 2:
            return None
        # Extreme zoom on a giant-span layer: use exact brick-anchor ray march
        if not np.isfinite(px) or px <= 0 or dr['span_xy'] * 1e-6 > px:
            return None
        slab = self._slab
        if slab is not None and abs(float(slab[0] @ dr['uz'])) < 0.9999:
            return None
        # In 3D, check viewing angle isn't nearly edge-on (exact 3D tubes)
        if not self._flat_view:
            if (
                dr['n'] >= 512
                and dr['overdraw'] > _DIRECT_MAX_OVERDRAW
                and (opacity < 1 or not dr['has_opaque'])
            ):
                return None
            # Differentiate the inverse projection at the layer origin to
            # get the ray through the stack, for either camera projection.
            d = fb_to_vis[:3, 2] - fb_to_vis[3, 2] * dr['base_pt']
            if abs(float(d @ dr['uz'])) < _DIRECT_MIN_COS * np.linalg.norm(d):
                return None
        clip = (-1e30, -1e30, 1e30, 1e30)
        for f in [*self._vshare.filters, *self._filters]:
            if isinstance(f, Alpha):
                continue
            if isinstance(f, PickingFilter) and not f.enabled:
                continue
            if isinstance(f, PlanesClipper) and not len(f.clipping_planes):
                continue
            if isinstance(f, Clipper):
                b = f.bounds
                c = f.transform.imap([[b.left, b.bottom], [b.right, b.top]])
                c = np.asarray(c, np.float64)[:, :2]
                if not np.all(np.isfinite(c)):
                    return None
                clip = (*c.min(0), *c.max(0))
                continue
            return None
        state = self._vshare.gl_state
        if not state.get('depth_test', True):
            return None
        func = state.get('blend_func')
        if func is None:
            blended = state.get('preset') == 'translucent'
        else:
            blended = (
                bool(state.get('blend'))
                and tuple(func[:2]) == ('src_alpha', 'one_minus_src_alpha')
                and state.get('blend_equation', 'func_add') == 'func_add'
            )
        return clip if blended else None

    def _ensure_direct_gpu(self):
        if self._direct_gpu is not None:
            return self._direct_gpu
        dr = self._direct
        n = dr['n']
        tex = gloo.Texture2D(
            dr['tex_arr'], internalformat='rgba32f', interpolation='nearest'
        )
        gpu = {
            'tex': tex,
            'tex_shape': dr['tex_arr'].shape[1::-1],
            'a_corner': gloo.VertexBuffer(np.tile(_QUAD_CORNERS, (n, 1))),
            'a_box': gloo.VertexBuffer(np.repeat(dr['box'], 4, axis=0)),
            'a_org': gloo.VertexBuffer(np.repeat(dr['org'], 4, axis=0)),
            'a_seg': gloo.VertexBuffer(np.repeat(dr['seg'], 4, axis=0)),
            'a_fill': gloo.VertexBuffer(np.repeat(dr['fill'], 4, axis=0)),
            'a_edge': gloo.VertexBuffer(np.repeat(dr['edge'], 4, axis=0)),
            'a_rank': gloo.VertexBuffer(np.repeat(dr['rank'], 4, axis=0)),
            'ibo_key': None,
        }
        self._direct_gpu = gpu
        return gpu

    def _draw_direct(
        self, vis_to_fb, fb_to_render, *, px, opacity, clip, flat_depth
    ):
        dr = self._direct
        gpu = self._ensure_direct_gpu()
        ux, uy, uz = (
            dr['ux'].astype(np.float64),
            dr['uy'].astype(np.float64),
            dr['uz'].astype(np.float64),
        )
        base_pt = dr['base_pt']
        # Use base_pt as the float64 anchor for zero precision loss
        to_base = np.eye(4)
        to_base[:3, 3] = base_pt
        vis_to_render = fb_to_render @ vis_to_fb
        mvp = (vis_to_render @ to_base).T.astype(np.float32)

        # Camera ray direction & perspective detection
        # Project clip-space center at z=-1 and z=+1 back to visual coords
        inv_mvp = np.linalg.inv(vis_to_render)
        c_near = inv_mvp @ np.array([0.0, 0.0, -1.0, 1.0])
        c_far = inv_mvp @ np.array([0.0, 0.0, 1.0, 1.0])
        is_persp = abs(float(inv_mvp[3, 2])) > 1e-12 and not self._flat_view
        if self._flat_view:
            view_dir = np.array([0.0, 0.0, 1.0])
            eye_rel = view_dir
            px_per_w = px
            min_cos = 1.0
        elif is_persp:
            # The eye is the common point of the clip-space rays.
            eye_h = inv_mvp[:, 2]
            eye = eye_h[:3] / eye_h[3]
            n0 = c_near[:3] / c_near[3]
            f0 = c_far[:3] / c_far[3]
            view_dir = f0 - n0
            view_dir /= np.linalg.norm(view_dir) or 1.0
            eye_rel = (eye - base_pt).astype(np.float32)
            # Pixel size per unit clip w
            cw0 = float((vis_to_render @ np.r_[base_pt, 1.0])[3])
            px_per_w = px / max(abs(cw0), 1e-30)
            min_cos = max(float(abs(view_dir @ uz)) * 0.5, _DIRECT_MIN_COS)
        else:
            n0 = c_near[:3] / c_near[3]
            f0 = c_far[:3] / c_far[3]
            view_dir = f0 - n0
            view_dir /= np.linalg.norm(view_dir) or 1.0
            eye_rel = np.array(
                [view_dir @ ux, view_dir @ uy, view_dir @ uz], np.float32
            )
            px_per_w = px
            min_cos = max(abs(float(view_dir @ uz)), _DIRECT_MIN_COS)

        # Slice range (along stack normal) for fast O(log N) slab culling
        slab = self._slab
        if slab is not None:
            s_axis, s_lo, s_hi, s_fade = slab
            s_sign = float(s_axis @ uz)
            z_base_s = float(base_pt @ uz)
            r0 = s_sign * s_lo - z_base_s
            r1 = s_sign * s_hi - z_base_s
            z_lo, z_hi = min(r0, r1), max(r0, r1)
            u_slab = (z_lo, z_hi, s_fade, float(s_fade > 0))
        else:
            z_lo, z_hi, s_fade = -1e30, 1e30, 0.0
            u_slab = (0.0, 0.0, 0.0, 0.0)

        use_pos = float(view_dir @ uz) < 0.0
        order = dr['order_pos' if use_pos else 'order_neg']
        if slab is None:
            i0, i1 = 0, len(order)
        else:
            zs = dr['z_pos' if use_pos else 'z_neg']
            lower, upper = (z_lo, z_hi) if use_pos else (-z_hi, -z_lo)
            i0 = int(np.searchsorted(zs, lower, 'left'))
            i1 = int(np.searchsorted(zs, upper, 'right'))
        if i0 >= i1:
            return

        # Build / cache index buffers for the active slice [i0:i1]
        use_2pass = (
            dr['has_opaque']
            and opacity == 1.0
            and (slab is None or s_fade <= 0.0)
            and not self._flat_view
            and (i1 - i0) >= 8
        )
        # Key includes whether slice changed
        key = (use_pos, i0, i1, use_2pass)
        if gpu['ibo_key'] != key:
            sub = order[i0:i1]
            gpu['ibo_btf'] = gloo.IndexBuffer(
                (sub[:, None] * 4 + _QUAD_TRIS).reshape(-1)
            )
            if use_2pass:
                ftb = sub[::-1]
                opq = ftb[dr['is_opaque'][ftb]]
                gpu['ibo_opq'] = (
                    gloo.IndexBuffer(
                        (opq[:, None] * 4 + _QUAD_TRIS).reshape(-1)
                    )
                    if len(opq)
                    else None
                )
            else:
                gpu['ibo_opq'] = None
            gpu['ibo_key'] = key

        if self._quad_prog is None:
            self._quad_prog = gloo.Program(_QUAD_VERT, _QUAD_FRAG)
        p = self._quad_prog
        tw, th = gpu['tex_shape']
        p['u_segs'] = gpu['tex']
        p['u_tex_shape'] = (tw, th)
        p['u_tex_inv'] = (1.0 / tw, 1.0 / th)
        p['a_corner'] = gpu['a_corner']
        p['a_box'] = gpu['a_box']
        p['a_org'] = gpu['a_org']
        p['a_seg'] = gpu['a_seg']
        p['a_fill'] = gpu['a_fill']
        p['a_edge'] = gpu['a_edge']
        p['a_rank'] = gpu['a_rank']
        p['u_mvp'] = mvp
        p['u_ux'] = dr['ux']
        p['u_uy'] = dr['uy']
        p['u_uz'] = dr['uz']
        p['u_px'] = px
        p['u_px_per_w'] = px_per_w
        p['u_is_persp'] = float(is_persp)
        p['u_eye'] = eye_rel
        p['u_min_cos'] = min_cos
        p['u_depth_mode'] = float(self._flat_view)
        p['u_flat_depth'] = flat_depth
        p['u_rank_bias'] = (
            1e-5 / max(dr['n'], 1)
            if (use_2pass and dr['has_coplanar'])
            else 0.0
        )
        p['u_slab'] = u_slab
        p['u_move'] = (
            (0.0, 0.0, 0.0, 0.0)
            if self._move is None
            else (*self._move['d3'], 1.0)
        )
        p['u_opacity'] = opacity
        p['u_clip'] = clip

        if use_2pass and gpu['ibo_opq'] is not None:
            p['u_pass'] = 1.0
            with self.update_gl_state(
                blend=False,
                depth_test=True,
                depth_mask=True,
                cull_face=False,
                depth_func='less',
            ):
                self._configure_gl_state()
                p.draw('triangles', gpu['ibo_opq'])
            p['u_pass'] = 2.0
        else:
            p['u_pass'] = 0.0
        with self.update_gl_state(
            blend=True,
            blend_func=(
                'src_alpha',
                'one_minus_src_alpha',
                'one',
                'one_minus_src_alpha',
            ),
            depth_mask=not use_2pass,
            cull_face=False,
            depth_func='less' if use_2pass else 'lequal',
        ):
            self._configure_gl_state()
            p.draw('triangles', gpu['ibo_btf'])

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
        flat_depth = (
            float(_project(vis_to_fb, [[0.0, 0.0, 0.0]])[0, 2])
            if self._flat_view
            else 2.0
        )

        filters = [
            f
            for f in [*self._vshare.filters, *self._filters]
            if isinstance(f, Alpha)
        ]
        alphas = [f.alpha for f in filters]
        opacity = float(np.prod(alphas))
        for f in filters:
            f.fshader['alpha'] = 1.0
        try:
            # Try the fast unified quad path first
            if self._direct is not None:
                inv_fb = np.linalg.inv(vis_to_fb)
                base_pt = self._direct['base_pt']
                fb_pt = _project(vis_to_fb, base_pt[None])[0]
                one_pixel = fb_pt + [1.0, 0.0, 0.0]
                data_pt = _project(inv_fb, one_pixel[None])[0]
                px = float(np.linalg.norm(data_pt - base_pt))
                clip = self._direct_fits(inv_fb, px, opacity)
                if clip is not None:
                    self._draw_direct(
                        vis_to_fb,
                        fb_to_render,
                        px=px,
                        opacity=opacity,
                        clip=clip,
                        flat_depth=flat_depth,
                    )
                    return
            # Fall back to the lean 3D ray-marcher (build bricks lazily if needed)
            self._ensure_bricks()
            if self._box is None or self._grid is None:
                return
            self._draw_march(vis_to_fb, fb_to_render, opacity, flat_depth)
        finally:
            for f, a in zip(filters, alphas, strict=True):
                f.fshader['alpha'] = float(a)

    def _draw_march(self, vis_to_fb, fb_to_render, opacity, flat_depth):
        lo, hi = self._box
        if self._flat_view:
            kz = 1.0 / max(hi[2] - lo[2], 1e-30)
            vis_to_fb = vis_to_fb.copy()
            vis_to_fb[:, 2] = 0
            vis_to_fb[2, :] = (0, 0, kz, -kz * (lo[2] + hi[2]) / 2)
        vis_to_render = fb_to_render @ vis_to_fb
        p = self.shared_program
        # the anchor: near the view (the center of the framebuffer, at the
        # depth of the grid), in the grid; as a brick and a fraction of it
        grid = self._grid
        fb_c = np.linalg.inv(fb_to_render) @ np.array([0.0, 0.0, 0.0, 1.0])
        z_c = _project(vis_to_fb, 0.5 * (lo + hi)[None])[0, 2]
        q = np.linalg.inv(vis_to_fb) @ np.array(
            [*(fb_c[:2] / fb_c[3]), z_c, 1]
        )
        anchor = np.clip(q[:3] / q[3], lo, hi)
        if not np.all(np.isfinite(anchor)):
            anchor = 0.5 * (lo + hi)
        f = (anchor - grid['g0']) / grid['b']
        ca = np.clip(np.floor(f), 0, grid['n'] - 1)
        p['u_ca'] = ca.astype(np.float32)
        p['u_fa'] = (f - ca).astype(np.float32)
        p['u_lo'] = (lo - anchor).astype(np.float32)
        p['u_hi'] = (hi - anchor).astype(np.float32)
        # relative to the anchor (in float64, then float32)
        to_anchor = np.eye(4)
        to_anchor[:3, 3] = anchor
        a_fb = _project(vis_to_fb, anchor[None])[0]
        from_fb_anchor = np.eye(4)
        from_fb_anchor[:3, 3] = -a_fb
        rel_to_fb = from_fb_anchor @ vis_to_fb @ to_anchor
        p['u_vis_to_render'] = (vis_to_render @ to_anchor).T.astype(np.float32)
        p['u_vis_to_fb'] = rel_to_fb.T.astype(np.float32)
        p['u_fb_to_vis'] = np.linalg.inv(rel_to_fb).T.astype(np.float32)
        p['u_fb_anchor'] = a_fb.astype(np.float32)
        p['u_flat_depth'] = flat_depth
        dz = 0.5 * (1.0 - a_fb[2]) if a_fb[2] < 0.5 else -0.5 * (1.0 + a_fb[2])
        p['u_dz'] = float(dz) or 0.5
        p['u_ordered'] = float(_ORDERED) * (1.0 + self._one_plane_in_slab())
        k = grid['stack']
        p['u_slab_stack'] = float(
            self._slab is not None
            and k is not None
            and bool(np.isclose(self._slab[0][k], 1.0))
        )
        if self._slab is None:
            p['u_slab'] = (0.0, 0.0, 1.0, 0.0)
        else:
            axis, s_lo, s_hi, fade = self._slab
            s_a = float(axis @ anchor)
            p['u_slab'] = (*axis.astype(np.float32), 1.0)
            p['u_slab_range'] = (s_lo - s_a, s_hi - s_a)
            p['u_fade'] = fade
        # back faces (one per pixel, the eye inside too)
        c = 0.5 * (lo + hi)
        eps = 1e-3 * float(np.max(hi - lo))
        pts = c + np.vstack([np.zeros(3), np.eye(3) * eps])
        mapped = _project(vis_to_render, pts)
        det = np.linalg.det(mapped[1:] - mapped[0])
        p['u_opacity'] = opacity
        with self.update_gl_state(
            cull_face=True,
            front_face='ccw' if det > 0 else 'cw',
            depth_func='lequal',
        ):
            super().draw()

    def _one_plane_in_slab(self):
        """Whether the slab meets at most one plane of the stack (normal to
        it): then the shapes it shows are all in one plane."""
        grid, slab = self._grid, self._slab
        if slab is None or grid['planes'] is None:
            return False
        axis, lo, hi, _ = slab
        if not np.isclose(abs(axis[grid['stack']]), 1.0):
            return False
        u = grid['planes']
        return (
            int(np.searchsorted(u, hi, 'right') - np.searchsorted(u, lo)) <= 1
        )

    def _compute_bounds(self, axis, view):
        return None
