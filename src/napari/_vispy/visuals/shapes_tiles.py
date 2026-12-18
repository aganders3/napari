"""Shapes filled, stroked and composited per pixel from a grid of cells.

No triangulation. The plane of the shapes (z = 0 of the visual) is cut into
square cells. Each cell lists, from the top shape down, the shapes that touch
it, and for each:

- whether a reference point of the cell is inside the shape (even-odd), and
- the edges of the shape within reach of the cell (its stroke radius plus a
  margin).

One box (the cell, extruded by the largest stroke radius along z) is drawn
per non-empty cell, all in one instanced draw call. Each fragment casts the
view ray through its pixel:

- "home" fragments (the ray hits the plane in this cell) walk the shapes of
  the cell front to back: fill (inside = the parity at the reference point,
  flipped by each edge crossing the segment from it to the hit point; anti-
  aliased by the distance to the outline), stroke over fill (distance from
  the ray to the edges: billboard-like edge-on), composited "under" what is
  above, with an early out when opaque. So overlaps blend exactly like a
  painter's order draw, in one pass, with no depth tricks.
- near edge-on, a stroke may be far (along the plane) from where the ray
  hits the plane. The closest point of the edge to the ray then belongs to
  another cell, whose box the ray also crosses: that cell draws it. Each
  stroke point is drawn by exactly one cell (by the home cell if it is within
  its reach, otherwise by the cell that contains it).

Everything about a cell only depends on the shapes near it, so editing a
shape rebuilds the cells around it (old and new outline), from the shapes
there, and appends their lists to the texture.

Outlines are simplified (within a fraction of a pixel) for the levels of
detail of zoomed out views, built when needed and cached.

Parallel planes (a stack: z = an offset of each shape) share the cells: a
cell lists the shapes of all the planes over it, by plane, and its box spans
their offsets. Each fragment intersects the ray with the plane of each shape
(once per plane), and walks the planes front to back: the list of the cell in
the order of increasing offsets, or a copy in the order of decreasing ones
(the shapes of a plane keep their order). So a stack of planes is one draw.
"""

from __future__ import annotations

import numpy as np
from vispy import gloo
from vispy.visuals import Visual
from vispy.visuals.filters import Alpha

_TEX_WIDTH = 4096
# Reference point of each cell (in cells, from its corner): irrational
# so that it is (almost) never exactly on an edge of axis-aligned shapes.
_REF = (0.381966011, 0.618033989)
# Cells: about this many edges each (on average), between these sizes in
# pixels (levels of detail), at least (few edges: cells inside a shape draw
# fast, see the fragment shader) and at most this many along x or y.
_EDGES_PER_CELL = 8
_CELL_PX = (4.0, 32.0)
_MIN_CELLS = 16
_MAX_CELLS = 1024
# Margin (in pixels) added to the reach of the edges, for antialiasing.
_MARGIN = 1.0
# Room around the shapes (fraction of their size) for edits, in the grid.
_PAD = 0.25
# Level of detail: outlines simplified within this many pixels (0: never),
# for powers of 2 of that size. Built when needed, this many cached.
_LOD_PX = 0.25
_MAX_LEVELS = 4
# Shapes simplified: vertices closer than this many eps on average.
_DENSE_EPS = 8.0
# Texture capacity (for edits), relative to the first build.
_SLACK = 1.5
_NO_LEVEL = object()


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


_VERT = """
uniform vec4 u_grid;  // x0, y0, cell size, half thickness of the boxes
uniform vec4 u_anchor;  // the anchor: cell (i, j) and fraction of it
uniform mat4 u_rel_to_render;  // plane - anchor -> render (clip)
uniform vec2 u_span;  // cells per box (1, 1; the whole grid: walk)

attribute vec2 a_corner;  // corner (0..3), top (1) or bottom (0)
attribute vec4 a_tile;  // i, j (cells), first entry, number of entries
// first entry from the top plane (z) down, lowest and highest plane, the
// shape that covers the cell (one plane, inside it, no edges; -1: none)
attribute vec4 a_cell;

varying vec4 v_tile;
varying vec3 v_cell;  // first entry from the top plane down, plane, shape

void main() {
    float k = a_corner.x;
    float u = (k < 0.5 || k > 2.5) ? 1.0 : 0.0;
    float v = k < 1.5 ? 1.0 : 0.0;
    // (relative to the anchor, see the fragment shader)
    vec2 xy = (a_tile.xy + vec2(u, v) * u_span - u_anchor.xy - u_anchor.zw)
        * u_grid.z;
    vec3 pos = vec3(xy, a_corner.y > 0.5 ? a_cell.z + u_grid.w
                                         : a_cell.y - u_grid.w);
    v_tile = a_tile;
    v_cell = a_cell.xyw;
    gl_Position = u_rel_to_render * vec4(pos, 1.0);
}
"""

_FRAG = """
uniform sampler2D u_data;
uniform vec2 u_tex_shape;
uniform vec4 u_grid;
uniform vec2 u_ref;
uniform float u_opacity;  // of each shape (the layer opacity)
// Relative to an anchor (a point of the plane near the view center, see
// ShapesTilesVisual.draw): the precision is that of the distances to the
// anchor, not of the coordinates (far from the origin, deep zoom).
uniform mat4 u_fb_to_rel;  // framebuffer - anchor -> plane - anchor
uniform mat4 u_rel_to_fb;  // its inverse
uniform vec3 u_fb_anchor;  // the anchor in the framebuffer
uniform vec4 u_anchor;  // the anchor: cell (i, j) and fraction of it
uniform float u_dz;  // (framebuffer) depth step along the view rays
uniform float u_tol;  // precision of the bounding boxes
// Walk: one box around the grid, each ray steps through the cells (front
// to back); the table of the cells, 2 texels per cell (i, j): first
// entry, entries, first entry by plane down, covering shape; planes
uniform float u_walk;
uniform vec2 u_zrange;  // lowest and highest plane
uniform sampler2D u_cells;
uniform vec2 u_cells_shape;

varying vec4 v_tile;
varying vec3 v_cell;

const int MAX_ENTRIES = 1000000;
const int MAX_SEGS = 1000000;

// One float texture holds, in order:
// - shapes, 4 texels each: (half width, reach, closed, z), bounding box
//   (x0, y0, x1, y1, from the grid origin), fill color, edge color
// - segments: the edges (ax, ay, bx, by) of the shapes in the cells, from
//   the corner of the cell
// - entries: shape + 1 (negative: the reference point is inside), first
//   segment, number of segments, plane (z) of the shape
vec4 fetch(float i) {
    float row = floor(i / u_tex_shape.x);
    float col = i - row * u_tex_shape.x;
    return texture2D(u_data, (vec2(col, row) + 0.5) / u_tex_shape);
}

vec3 from_fb(vec3 d) {
    vec4 q = u_fb_to_rel * vec4(d, 1.0);
    return q.xyz / q.w;
}

float orient(vec2 a, vec2 b, vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

float rect_dist(vec2 q, vec2 lo, vec2 hi) {
    return length(max(max(lo - q, q - hi), 0.0));
}

// the plane (z) of an entry
float entry_z(float i) {
    return fetch(i).w;
}

// The size of a pixel at the point t of the view ray: the distance to the
// next ray (of the next pixel) at the same depth, affine along the ray
// (rays from the eye, or parallel), from the vectors to it at t = 0 and at
// t = g_t_far.
vec3 g_d_near;
vec3 g_d_far;
float g_t_far;
float px_at(float t) {
    return length(g_d_near + (t / g_t_far) * (g_d_far - g_d_near));
}

// Where the ray hits plane z, from the cell (lo, hi), along the ray: -1
// before it, 1 after it (for all of its points, and too far from them for
// any stroke), 0 otherwise. Along the ray, -1 then 0 then 1: the planes of a
// cell, front to back, may be skipped (before) and the rest dropped (after).
float plane_side(float z, vec3 ro, vec3 rd, vec2 lo, vec2 hi) {
    if (abs(rd.z) <= 1e-6) return 0.0;
    float t = (z - ro.z) / rd.z;
    vec2 p = ro.xy + t * rd.xy;
    float along = dot(p - 0.5 * (lo + hi), rd.xy);
    if (abs(along) <= 0.5 * (hi.x - lo.x) * (abs(rd.x) + abs(rd.y))) {
        return 0.0;
    }
    float d = rect_dist(p, lo, hi) * abs(rd.z);
    if (d <= u_grid.w + px_at(t)) return 0.0;
    return sign(along);
}

// The shapes of a cell (tile: i, j, first entry, entries; cellv: first
// entry by plane down, lowest plane, covering shape), composited under
// acc (premultiplied, front to back). True: opaque.
vec3 g_ro;
vec3 g_rd;
bool do_cell(vec4 tile, vec3 cellv, inout vec4 acc, inout float t_hit) {
    vec3 ro = g_ro;
    vec3 rd = g_rd;
    float px_size0 = length(g_d_near);
    float s = u_grid.z;
    vec2 lo = (floor(tile.xy + 0.5) - u_anchor.xy - u_anchor.zw) * s;
    vec2 hi = lo + s;
    bool hits_plane = abs(rd.z) > 1e-6;
    // Seen from the top, only one box covers each pixel: some slack there
    // (p, from the inverse transform, may be just outside of the box that
    // covers the pixel).
    float slack = abs(rd.z) > 0.9999 ? 0.25 : 0.0;
    vec2 ref = lo + u_ref * s;

    // A cell covered by a shape (the top one, of the only plane, with no
    // edges within reach): its fill where the ray hits it, if opaque.
    if (cellv.z >= 0.0 && hits_plane) {
        float t = (cellv.y - ro.z) / rd.z;
        vec2 q = ro.xy + t * rd.xy;
        float eps = slack * px_at(t);
        if (all(greaterThanEqual(q, lo - eps)) && all(lessThan(q, hi + eps))) {
            vec4 fill = fetch(4.0 * cellv.z + 2.0);
            fill.a *= u_opacity;
            if (fill.a > 0.998) {
                acc.rgb += (1.0 - acc.a) * fill.rgb;
                acc.a = 1.0;
                t_hit = min(t_hit, t);
                return true;
            }
        }
    }

    // The ray at the plane of the shape (set for each plane, z):
    float z = 1e30;
    float t_plane = 0.0;
    vec2 p = vec2(0.0);  // the hit point
    float px_size = px_size0;  // the size of a pixel there
    bool home = false;  // the hit point is in this cell (half-open)
    bool flat = false;  // seen from the top (2D): strokes in the plane
    vec2 home_lo = lo;  // the home cell (of the hit point)
    vec2 home_hi = hi;
    float d_cell = 0.0;

    // (front to back: the planes from the nearest)
    float first = floor((rd.z >= 0.0 ? tile.z : cellv.x) + 0.5);
    float count = floor(tile.w + 0.5);
    if (count > 8.0 && plane_side(entry_z(first), ro, rd, lo, hi) < 0.0) {
        // (skip the planes before the cell: binary search)
        float a = 0.0;  // before
        float b = count;  // not before (or the end)
        for (int it = 0; it < 32; it++) {
            if (b - a <= 1.0) break;
            float m = floor(0.5 * (a + b));
            if (plane_side(entry_z(first + m), ro, rd, lo, hi) < 0.0) {
                a = m;
            } else {
                b = m;
            }
        }
        first += b;
        count -= b;
    }
    for (int ke = 0; ke < MAX_ENTRIES; ke++) {
        if (float(ke) >= count) break;
        vec4 ent = fetch(first + float(ke));
        float sh = 4.0 * (floor(abs(ent.x) + 0.5) - 1.0);
        // (the 4 texels of the shape, at once: same row)
        float sh_row = floor(sh / u_tex_shape.x);
        vec2 sh_uv = (vec2(sh - sh_row * u_tex_shape.x, sh_row) + 0.5)
            / u_tex_shape;
        float du = 1.0 / u_tex_shape.x;
        vec4 info = texture2D(u_data, sh_uv);
        vec4 bbox = texture2D(u_data, sh_uv + vec2(du, 0.0));
        vec4 fill = texture2D(u_data, sh_uv + vec2(2.0 * du, 0.0));
        vec4 edge = texture2D(u_data, sh_uv + vec2(3.0 * du, 0.0));
        if (ent.w != z) {
            z = ent.w;
            t_plane = hits_plane ? (z - ro.z) / rd.z : 0.0;
            p = ro.xy + t_plane * rd.xy;
            px_size = px_at(t_plane);
            // (the planes after the cell: dropped)
            if (plane_side(z, ro, rd, lo, hi) > 0.0) break;
            float eps = slack * px_size;
            home = hits_plane && all(greaterThanEqual(p, lo - eps))
                && all(lessThan(p, hi + eps));
            flat = home && eps > 0.0;
            home_lo = home ? lo
                : (floor(p / s + u_anchor.zw) - u_anchor.zw) * s;
            home_hi = home_lo + s;
            // (from the hit point, the ray is at least this far from the
            // points of the plane in this cell)
            d_cell = rect_dist(p, lo, hi) * abs(rd.z);
        }
        float hw0 = info.x;
        float reach_cell = info.y;
        bool closed = info.z > 0.5;
        float hw = max(hw0, 0.5 * px_size);
        // not home: only strokes of this cell close to the ray (edge-on)
        if (!home && d_cell > hw + px_size) continue;
        // edges farther than this from p can't be within reach of the ray
        float reach = home ? (hw + px_size) / max(abs(rd.z), 1e-3) : 1e30;
        if (home) {
            // nothing of this shape at this pixel
            vec2 p_grid = p + (u_anchor.xy + u_anchor.zw) * s;
            if (rect_dist(p_grid, bbox.xy, bbox.zw) > reach + u_tol) continue;
        }
        fill.a *= u_opacity;
        edge.a *= u_opacity;
        bool do_fill = home && closed && fill.a > 0.0;
        bool do_stroke = hw0 > 0.0 && edge.a > 0.0;
        if (!do_fill && !do_stroke) continue;
        float reach2 = reach * reach;

        bool inside = ent.x < 0.0;
        float d2_plane = 1e30;
        float d_ray = 1e30;
        float t_ray = 0.0;
        float seg0 = floor(ent.y + 0.5);
        float n_seg = floor(ent.z + 0.5);
        for (int k = 0; k < MAX_SEGS; k++) {
            if (float(k) >= n_seg) break;
            vec4 ab = fetch(seg0 + float(k));
            vec2 a = ab.xy + lo;
            vec2 b = ab.zw + lo;
            if (do_fill && ((orient(a, b, ref) > 0.0)
                            != (orient(a, b, p) > 0.0))
                && ((orient(ref, p, a) > 0.0) != (orient(ref, p, b) > 0.0))) {
                inside = !inside;
            }
            float d2_plane_k = 0.0;
            vec2 e = b - a;
            float ee = max(dot(e, e), 1e-30);
            if (home) {
                vec2 pa = p - a;
                vec2 dv = pa - clamp(dot(pa, e) / ee, 0.0, 1.0) * e;
                float d2 = dot(dv, dv);
                d2_plane = min(d2_plane, d2);
                if (d2 >= reach2) continue;
                d2_plane_k = d2;
            }
            if (!do_stroke) continue;
            if (flat) {
                // seen from the top: the distance in the plane
                float dist = sqrt(d2_plane_k);
                if (dist < d_ray) {
                    d_ray = dist;
                    t_ray = t_plane;
                }
                continue;
            }
            // closest points of the ray and the segment
            vec3 A = vec3(a, z);
            vec3 E = vec3(e, 0.0);
            vec3 w0 = ro - A;
            float re = dot(rd, E);
            float den = ee - re * re;
            float sq = den > 1e-9 * ee
                ? clamp((dot(E, w0) - re * dot(rd, w0)) / den, 0.0, 1.0) : 0.0;
            vec3 q = A + sq * E;
            float t = dot(q - ro, rd);
            float dist = length(ro + t * rd - q);
            // which cell draws this point of the stroke
            float dh = hits_plane ? rect_dist(q.xy, home_lo, home_hi) : 1e30;
            bool mine = home ? dh <= reach_cell
                : (dh > reach_cell && all(greaterThanEqual(q.xy, lo))
                   && all(lessThan(q.xy, hi)));
            if (mine && dist < d_ray) {
                d_ray = dist;
                t_ray = t;
            }
        }
        float fill_a = 0.0;
        if (do_fill) {
            float d = sqrt(d2_plane);
            fill_a = fill.a * clamp(0.5 - (inside ? -d : d) / px_size, 0.0, 1.0);
        }
        float edge_a = 0.0;
        if (do_stroke) {
            edge_a = edge.a * min(hw0 / hw, 1.0)
                * clamp(0.5 - (d_ray - hw) / px_size, 0.0, 1.0);
        }
        float a = edge_a + (1.0 - edge_a) * fill_a;
        if (a <= 0.0) continue;
        vec3 rgb = edge_a * edge.rgb + (1.0 - edge_a) * fill_a * fill.rgb;
        acc.rgb += (1.0 - acc.a) * rgb;
        acc.a += (1.0 - acc.a) * a;
        // At the plane, except strokes away from it (near edge-on views).
        bool at_plane = home && (fill_a > 0.0
            || abs(t_plane - t_ray) <= u_grid.w + px_size);
        t_hit = min(t_hit, at_plane ? t_plane : t_ray);
        if (acc.a > 0.998) break;
    }
    return acc.a > 0.998;
}

void main() {
    // The view ray through the center of this pixel (from the pixel alone:
    // the same in all the boxes that cover it), from the depth of the
    // anchor, relative to it.
    vec2 px = floor(gl_FragCoord.xy) + 0.5 - u_fb_anchor.xy;
    vec3 ro = from_fb(vec3(px, 0.0));
    vec3 far = from_fb(vec3(px, u_dz));
    vec3 rd = (far - ro) * sign(u_dz);
    g_t_far = length(rd) * sign(u_dz);
    rd /= abs(g_t_far);
    g_d_near = from_fb(vec3(px + vec2(1.0, 0.0), 0.0)) - ro;
    g_d_far = from_fb(vec3(px + vec2(1.0, 0.0), u_dz)) - far;
    g_ro = ro;
    g_rd = rd;

    vec4 acc = vec4(0.0);  // premultiplied, front to back
    float t_hit = 1e30;
    if (u_walk < 0.5) {
        do_cell(v_tile, v_cell, acc, t_hit);
    } else {
        // the ray in cells (from the grid origin), and its part in the box
        float s = u_grid.z;
        vec2 a0 = u_anchor.xy + u_anchor.zw;
        vec2 n = u_cells_shape * vec2(0.5, 1.0);
        vec2 o = ro.xy / s + a0;
        vec2 d = rd.xy / s;
        float t0 = -1e30;
        float t1 = 1e30;
        // (not behind the near plane: the eye, in perspective)
        vec3 near = from_fb(vec3(px, -1.0 - u_fb_anchor.z));
        t0 = dot(near - ro, rd);
        for (int ax = 0; ax < 2; ax++) {
            float oa = ax == 0 ? o.x : o.y;
            float da = ax == 0 ? d.x : d.y;
            float na = ax == 0 ? n.x : n.y;
            if (abs(da) < 1e-12) {
                if (oa < 0.0 || oa > na) discard;
            } else {
                float ta = (0.0 - oa) / da;
                float tb = (na - oa) / da;
                t0 = max(t0, min(ta, tb));
                t1 = min(t1, max(ta, tb));
            }
        }
        float w = u_grid.w;
        if (abs(rd.z) > 1e-12) {
            float ta = (u_zrange.x - w - ro.z) / rd.z;
            float tb = (u_zrange.y + w - ro.z) / rd.z;
            t0 = max(t0, min(ta, tb));
            t1 = min(t1, max(ta, tb));
        }
        if (t0 > t1) discard;
        vec2 c = clamp(floor(o + t0 * d), vec2(0.0), n - 1.0);
        vec2 st = vec2(d.x >= 0.0 ? 1.0 : -1.0, d.y >= 0.0 ? 1.0 : -1.0);
        vec2 inv = 1.0 / max(abs(d), vec2(1e-20));
        // t of the next boundary of each axis
        vec2 tm = ((c + max(st, 0.0)) - o) * st * inv;
        float t_in = t0;
        for (int it = 0; it < 4096; it++) {
            float t_out = min(min(tm.x, tm.y), t1);
            vec4 a = texture2D(u_cells,
                (vec2(2.0 * c.x, c.y) + 0.5) / u_cells_shape);
            if (a.y > 0.5) {
                vec4 b = texture2D(u_cells,
                    (vec2(2.0 * c.x + 1.0, c.y) + 0.5) / u_cells_shape);
                // (the ray in this column: within the planes?)
                float za = ro.z + t_in * rd.z;
                float zb = ro.z + t_out * rd.z;
                if (max(za, zb) >= b.x - w && min(za, zb) <= b.y + w) {
                    if (do_cell(vec4(c, a.xy), vec3(a.z, b.x, a.w), acc, t_hit))
                        break;
                }
            }
            if (t_out >= t1) break;
            if (tm.x < tm.y) {
                c.x += st.x;
                tm.x += inv.x;
            } else {
                c.y += st.y;
                tm.y += inv.y;
            }
            if (c.x < 0.0 || c.y < 0.0 || c.x >= n.x || c.y >= n.y) break;
            t_in = t_out;
        }
    }
    if (acc.a <= 1.0 / 512.0) discard;
    gl_FragColor = vec4(acc.rgb / acc.a, acc.a);
    vec4 hit = u_rel_to_fb * vec4(ro + t_hit * rd, 1.0);
    gl_FragDepth = 0.5 * (hit.z / hit.w + u_fb_anchor.z) + 0.5;
}
"""


def _expand(lo_i, hi_i, lo_j, hi_j):
    """For each item, all the (i, j) in its ranges: (item index, i, j)."""
    ni = np.maximum(hi_i - lo_i + 1, 0)
    nj = np.maximum(hi_j - lo_j + 1, 0)
    cnt = ni * nj
    item = np.repeat(np.arange(len(cnt)), cnt)
    local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nii = ni[item]
    return item, lo_i[item] + local % nii, lo_j[item] + local // nii


def _ranges(starts, lengths):
    """Concatenated aranges of the given starts and lengths."""
    lengths = np.asarray(lengths, np.int64)
    off = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum())) + np.repeat(
        np.asarray(starts, np.int64) - off, lengths
    )


def _bboxes(verts, starts, lengths):
    """(x0, y0, x1, y1) of each shape (inf, inf, -inf, -inf if empty)."""
    lengths = np.asarray(lengths, np.int64)
    out = np.empty((len(lengths), 4))
    out[:, :2], out[:, 2:] = np.inf, -np.inf
    nz = np.flatnonzero(lengths > 0)
    if len(nz):
        v = verts[_ranges(np.asarray(starts)[nz], lengths[nz])]
        f = np.cumsum(lengths[nz]) - lengths[nz]
        out[nz, :2] = np.minimum.reduceat(v, f)
        out[nz, 2:] = np.maximum.reduceat(v, f)
    return out


def _seg_dist(c, a, b):
    e = b - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(((c - a) * e).sum(1) / ee, 0, 1)
    return np.hypot(*(c - a - t[:, None] * e).T)


def _seg_rect_dist(a, b, lo, hi):
    """Distance between segments a-b and axis-aligned rectangles lo-hi."""

    def rect_dist(q):
        return np.hypot(*np.maximum(np.maximum(lo - q, q - hi), 0).T)

    corners = [
        lo,
        hi,
        np.column_stack([lo[:, 0], hi[:, 1]]),
        np.column_stack([hi[:, 0], lo[:, 1]]),
    ]
    d = np.minimum(rect_dist(a), rect_dist(b))
    side = []
    for c in corners:
        d = np.minimum(d, _seg_dist(c, a, b))
        e = b - a
        side.append(
            np.sign(
                e[:, 0] * (c[:, 1] - a[:, 1]) - e[:, 1] * (c[:, 0] - a[:, 0])
            )
        )
    side = np.stack(side)
    # the line of the segment separates the corners, and their bounding
    # boxes overlap: they intersect
    crosses = (side.min(0) <= 0) & (side.max(0) >= 0)
    overlap = np.all(
        (np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo), axis=1
    )
    return np.where(crosses & overlap, 0.0, d)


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
    return np.concatenate(paths).astype(np.float64), lengths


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


def simplify(verts, lengths, closed, kind, eps):
    """Simplify the outlines, within eps of the original ones.

    Removes every other vertex (in parallel, alternating) if the merged edge
    stays within eps of all the original vertices it replaces: each kept
    vertex tracks a bound of the distance of the original vertices of its
    edge to it. Keeps the ends of open paths, the ends of fill-only edges
    (bridges to holes), and at least 6 vertices per shape.

    Returns the kept vertices (indices) and their new lengths and kinds.
    """
    n_s = len(lengths)
    closed = np.asarray(closed, bool)
    sid_all = np.repeat(np.arange(n_s), lengths)
    first = np.cumsum(lengths) - lengths
    nz = lengths > 0
    nxt_all = np.arange(1, len(verts) + 1)
    nxt_all[(first + lengths - 1)[nz]] = first[nz]
    # only shapes with vertices closer than a few eps (on average)
    seg_len = np.hypot(*(verts[nxt_all] - verts).T) if len(verts) else verts
    perimeter = np.bincount(sid_all, seg_len, minlength=n_s)
    dense = perimeter < lengths * _DENSE_EPS * eps
    protect = kind < 1.5
    protect[nxt_all[kind == 1]] = True  # (both ends of the bridges)
    idx = np.arange(len(verts))
    err = np.zeros(len(verts))  # bound for the edge from each kept vertex
    for _ in range(64):
        removed = 0
        for parity in (0, 1):
            sid = sid_all[idx]
            n = np.bincount(sid, minlength=n_s)
            start = np.cumsum(n) - n
            pos = np.arange(len(idx))
            local = pos - start[sid]
            ni = n[sid]
            prev = np.where(local == 0, pos + ni - 1, pos - 1)
            nxt = np.where(local == ni - 1, pos - ni + 1, pos + 1)
            cand = (local % 2 == parity) & (ni > 6) & ~protect[idx]
            cand &= dense[sid]
            # (in odd rings, the last vertex is next to the first one)
            cand &= ~((ni % 2 == 1) & (local == ni - 1) & closed[sid])
            cand &= closed[sid] | ((local > 0) & (local < ni - 1))
            c = np.flatnonzero(cand)
            if not len(c):
                continue
            pa, pv, pb = verts[idx[prev[c]]], verts[idx[c]], verts[idx[nxt[c]]]
            bound = np.maximum(err[prev[c]], err[c]) + _seg_dist(pv, pa, pb)
            ok = bound < eps
            rm = c[ok]
            err[prev[rm]] = bound[ok]
            keep = np.ones(len(idx), bool)
            keep[rm] = False
            idx, err = idx[keep], err[keep]
            removed += len(rm)
        if not removed:
            break
    new_lengths = np.bincount(sid_all[idx], minlength=n_s)
    # an edge is unchanged where the next kept vertex is the next one
    nk = np.roll(idx, -1)
    nk_first = np.cumsum(new_lengths) - new_lengths
    nnz = new_lengths > 0
    nk[(nk_first + new_lengths - 1)[nnz]] = idx[nk_first[nnz]]
    same = nxt_all[idx] == nk
    new_kind = np.where(same, kind[idx], 2.0)
    # (the last vertices of the open paths are kept: no edge from them)
    new_kind[kind[idx] == 0] = 0.0
    return idx, new_lengths, new_kind


class _Geom:
    """Outlines, append-only: shape k is verts[start[k]:][:length[k]]."""

    def __init__(self, verts, kind, lengths):
        self.verts = np.asarray(verts, np.float64)
        self.kind = np.asarray(kind, np.float64)
        self.length = np.array(lengths, np.int64)
        self.start = np.cumsum(self.length) - self.length
        self.used = len(self.verts)
        self.bbox = _bboxes(self.verts, self.start, self.length)

    def shape(self, k):
        s = self.start[k]
        return self.verts[s : s + self.length[k]], self.kind[
            s : s + self.length[k]
        ]

    def compact(self):
        idx = _ranges(self.start, self.length)
        return self.verts[idx], self.kind[idx], self.length.copy()

    def set_shape(self, k, verts, kind):
        n = len(verts)
        if k == len(self.length):
            self.length = np.append(self.length, 0)
            self.start = np.append(self.start, self.used)
            self.bbox = np.vstack(
                [self.bbox, [np.inf, np.inf, -np.inf, -np.inf]]
            )
        if n > self.length[k]:
            if self.used + n > len(self.verts):
                cap = max(2 * len(self.verts), self.used + n)
                for name in ('verts', 'kind'):
                    old = getattr(self, name)
                    new = np.zeros((cap, *old.shape[1:]))
                    new[: self.used] = old[: self.used]
                    setattr(self, name, new)
            self.start[k] = self.used
            self.used += n
        s = self.start[k]
        self.verts[s : s + n] = verts
        self.kind[s : s + n] = kind
        self.length[k] = n
        self.bbox[k] = _bboxes(np.asarray(verts, np.float64), [0], [n])[0]


def build_cells(geom, closed, reach, grid, shapes, rect, z=None):
    """Cells of rect, their entries and segments.

    geom: _Geom; closed, reach: of each shape; grid: dict (g0, s: cell size,
    n: cells along x, y); shapes: the shapes (ascending, not empty) that may
    touch rect; rect: (i0, j0, i1, j1) cells (inclusive); z: the plane
    (offset) of each shape (None: all 0).

    Returns a dict:
    - cells: i, j, first entry and number of entries (by plane, from the
      lowest, each from the top shape down), first entry of the same entries
      by plane from the highest (the same if one plane), lowest and highest
      plane, the shape that covers the cell (one plane, inside its top shape,
      with no edges: -1 otherwise) (non-empty cells)
    - ent: shape, inside flag, first segment, segments, plane (z)

    The fill-only edges (pairs of bridges to holes) are left out.
    - segs: (ax, ay, bx, by) float32
    """
    g0, s = grid['g0'], grid['s']
    rect = np.asarray(rect, np.int64)
    clo, chi = rect[:2], rect[2:]
    w = int(chi[0] - clo[0] + 1)
    n_cells = w * int(chi[1] - clo[1] + 1)
    shapes = np.asarray(shapes, np.int64)
    n_l = len(shapes)
    lengths = geom.length[shapes]
    idx = _ranges(geom.start[shapes], lengths)
    v, kd = geom.verts[idx], geom.kind[idx]
    first = np.cumsum(lengths) - lengths
    lsid = np.repeat(np.arange(n_l), lengths)
    nxt = np.arange(1, len(v) + 1)
    nxt[first + lengths - 1] = first
    e_all = np.flatnonzero(kd > 0)
    # rank of each shape in the cells (by plane, then from the top down)
    zl = np.zeros(n_l) if z is None else np.asarray(z, np.float64)[shapes]
    by_rank = np.lexsort((-np.arange(n_l), zl))
    rank = np.empty(n_l, np.int64)
    rank[by_rank] = np.arange(n_l)

    # --- edges -> the cells within their reach
    e_cell = e_all[kd[e_all] > 1.5]
    a, b = v[e_cell], v[nxt[e_cell]]
    r = reach[shapes][lsid[e_cell]]
    lo = np.floor((np.minimum(a, b) - r[:, None] - g0) / s).astype(np.int64)
    hi = np.floor((np.maximum(a, b) + r[:, None] - g0) / s).astype(np.int64)
    # exactly within reach, only for long diagonal edges (for the others,
    # the cells of the bounding box are (almost) the same; before clipping
    # to rect: the same cells as the whole grid)
    long = np.all(hi - lo > 1, axis=1)
    lo, hi = np.maximum(lo, clo), np.minimum(hi, chi)
    ok = np.all(lo <= hi, axis=1)
    pe = e_cell
    if not ok.all():
        pe, a, b, r, lo, hi = e_cell[ok], a[ok], b[ok], r[ok], lo[ok], hi[ok]
        long = long[ok]
    item, ci, cj = _expand(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1])
    chk = np.flatnonzero(long[item])
    if len(chk):
        it = item[chk]
        c0 = g0 + np.column_stack([ci[chk], cj[chk]]) * s
        far = _seg_rect_dist(a[it], b[it], c0, c0 + s) > r[it]
        keep = np.ones(len(item), bool)
        keep[chk[far]] = False
        item, ci, cj = item[keep], ci[keep], cj[keep]
    pair_cell = (cj - clo[1]) * w + (ci - clo[0])
    pair_edge = pe[item]

    # --- inside at the reference point of the cells under each closed
    # shape. Each crossing of an edge with the scanline through the reference
    # points of a row of cells toggles the cells to its right: the parity of
    # a cell is the running count of the toggles of its row (of the shape).
    in_cell = in_shape = np.zeros(0, np.int64)
    cl = np.flatnonzero(closed[shapes])
    if len(cl):
        bb = geom.bbox[shapes[cl]]
        qlo = np.maximum(np.floor((bb[:, :2] - g0) / s).astype(np.int64), clo)
        qhi = np.minimum(np.floor((bb[:, 2:] - g0) / s).astype(np.int64), chi)
        okq = np.all(qlo <= qhi, axis=1)
        cl, qlo, qhi = cl[okq], qlo[okq], qhi[okq]
    if len(cl):
        # rows of the bounding boxes, each qw cells wide, from roff
        qw = qhi[:, 0] - qlo[:, 0] + 1
        nr = qhi[:, 1] - qlo[:, 1] + 1
        row0 = np.cumsum(nr) - nr  # first row of each shape
        rw = np.repeat(qw, nr)
        roff = np.cumsum(rw) - rw  # first cell of each row
        slot = np.full(n_l, -1)
        slot[cl] = np.arange(len(cl))
        fe = e_all[slot[lsid[e_all]] >= 0]
        fa, fb = v[fe], v[nxt[fe]]
        fk = slot[lsid[fe]]
        ylo = np.minimum(fa[:, 1], fb[:, 1])
        yhi = np.maximum(fa[:, 1], fb[:, 1])
        j0 = np.ceil((ylo - g0[1]) / s - _REF[1]).astype(np.int64)
        j1 = np.floor((yhi - g0[1]) / s - _REF[1]).astype(np.int64)
        j0, j1 = np.maximum(j0, qlo[fk, 1]), np.minimum(j1, qhi[fk, 1])
        item, _, rj = _expand(np.zeros_like(j0), np.zeros_like(j0), j0, j1)
        y = g0[1] + (rj + _REF[1]) * s
        ay, by = fa[item, 1], fb[item, 1]
        cross = (ay > y) != (by > y)
        item, rj, y = item[cross], rj[cross], y[cross]
        ax, bx = fa[item, 0], fb[item, 0]
        x = ax + (y - ay[cross]) * (bx - ax) / (by[cross] - ay[cross])
        k = fk[item]
        # first cell whose reference point is right of the crossing
        c = np.floor((x - g0[0]) / s - _REF[0]).astype(np.int64) + 1
        c = np.maximum(c, qlo[k, 0])
        ok = c <= qhi[k, 0]
        k, c, rj = k[ok], c[ok], rj[ok]
        row = row0[k] + rj - qlo[k, 1]
        total = int(roff[-1] + rw[-1])
        tog = np.bincount(roff[row] + c - qlo[k, 0], minlength=total)
        run = np.cumsum(tog)
        par = (run - np.repeat(run[roff] - tog[roff], rw)) & 1
        hit = np.flatnonzero(par)
        # back to (shape, cell)
        rid = np.searchsorted(roff, hit, side='right') - 1
        kk = np.searchsorted(row0, rid, side='right') - 1
        cx = qlo[kk, 0] + hit - roff[rid]
        cy = qlo[kk, 1] + rid - row0[kk]
        in_cell = (cy - clo[1]) * w + (cx - clo[0])
        in_shape = cl[kk]

    # --- entries: (cell, shape) runs of the pairs and inside flags, sorted
    # by cell, then by rank (radix sort: stable, linear)
    item_cell = np.concatenate([pair_cell, in_cell])
    item_shape = np.concatenate([lsid[pair_edge], in_shape])
    item_edge = np.concatenate([pair_edge, np.full(len(in_cell), -1)])
    key = item_cell * n_l + rank[item_shape]
    order = _radix_argsort(key, int(n_l * max(n_cells, 1)).bit_length())
    key, item_edge = key[order], item_edge[order]
    is_seg = item_edge >= 0
    run = np.flatnonzero(np.diff(key, prepend=-1) != 0)
    run_end = np.append(run[1:], len(key))
    ent_key = key[run]
    ent_cell = ent_key // max(n_l, 1)
    ent_rank = ent_key % max(n_l, 1)
    ent_shape = shapes[by_rank[ent_rank]] if n_l else ent_key
    n_seg_before = np.concatenate([[0], np.cumsum(is_seg)])
    ent_seg_first = n_seg_before[run]
    ent_seg_count = n_seg_before[run_end] - ent_seg_first
    ent_in = (run_end - run) > ent_seg_count  # an inside flag in the run
    cell_first = np.flatnonzero(np.diff(ent_cell, prepend=-1) != 0)
    cid = ent_cell[cell_first]
    seg_e = item_edge[is_seg]
    seg_cell = key[is_seg] // max(n_l, 1)
    corner = (
        g0
        + np.column_stack([clo[0] + seg_cell % w, clo[1] + seg_cell // w]) * s
    )
    segs = _local_segments(
        v[seg_e], v[nxt[seg_e]], corner, s, 2 * reach[shapes][lsid[seg_e]]
    )
    cell_count = np.diff(cell_first, append=len(ent_cell))
    # planes of the cells; the entries of the cells of several planes again,
    # by plane from the highest
    ez = zl[by_rank[ent_rank]] if n_l else np.zeros(0)
    ent = [ent_shape, ent_in, ent_seg_first, ent_seg_count, ez]
    zlo = ez[cell_first] if len(ez) else np.zeros(0)
    zhi = ez[cell_first + cell_count - 1] if len(ez) else np.zeros(0)
    solid = np.where(
        (zlo == zhi) & ent_in[cell_first] & (ent_seg_count[cell_first] == 0),
        ent_shape[cell_first],
        -1,
    )
    cell_rev = cell_first.copy()
    multi = np.flatnonzero(zlo != zhi)
    if len(multi):
        sel = _ranges(cell_first[multi], cell_count[multi])
        rev = sel[np.lexsort((ent_rank[sel], -ez[sel], ent_cell[sel]))]
        ent = [np.concatenate([e, e[rev]]) for e in ent]
        cell_rev[multi] = (
            len(ent_cell) + np.cumsum(cell_count[multi]) - cell_count[multi]
        )
    return {
        'cells': (
            clo[0] + cid % w,
            clo[1] + cid // w,
            cell_first,
            cell_count,
            cell_rev,
            zlo,
            zhi,
            solid,
        ),
        'ent': tuple(ent),
        'segs': segs,
    }


def _local_segments(a, b, corner, s, pad):
    """Segments relative to the corner of their cell (float32), clipped to
    the cell grown by pad.

    The shader works relative to the view (see ShapesTilesVisual.draw), so
    the precision of the segments only depends on the size of the cells, not
    on how far they are from the origin. Clipping (pad: twice the reach)
    keeps every point within reach of the cell, so the fill parity and the
    strokes do not change, and keeps long edges short.
    """
    a, b = a - corner, b - corner
    d = b - a
    lo, hi = -pad[:, None], s + pad[:, None]
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    with np.errstate(divide='ignore', invalid='ignore'):
        for ax in (0, 1):
            ta = (lo[:, 0] - a[:, ax]) / d[:, ax]
            tb = (hi[:, 0] - a[:, ax]) / d[:, ax]
            moving = d[:, ax] != 0
            t0 = np.where(moving, np.maximum(t0, np.minimum(ta, tb)), t0)
            t1 = np.where(moving, np.minimum(t1, np.maximum(ta, tb)), t1)
    t1 = np.maximum(t1, t0)
    return np.hstack([a + t0[:, None] * d, a + t1[:, None] * d]).astype(
        np.float32
    )


def make_grid(bbox, n_edges, hw, px=None, few_cells=True):
    """Cells (size s, from g0, n along x, y), with room around the shapes
    (_PAD) for edits.

    About _EDGES_PER_CELL edges per cell (on average), within _CELL_PX
    pixels of size px (if given), and _MIN_CELLS (if few_cells: one plane)
    to _MAX_CELLS cells along x or y (the size of the shapes).
    """
    vmin, vmax = bbox[:2], bbox[2:]
    size = np.maximum(vmax - vmin, 1e-9)
    pad = _PAD * float(size.max())
    s = float(np.sqrt(size[0] * size[1] * _EDGES_PER_CELL / max(n_edges, 1)))
    if px is not None:
        s = float(np.clip(s, _CELL_PX[0] * px, _CELL_PX[1] * px))
    # (the margin of the cells of that size, smaller or not)
    margin = _MARGIN * (px if px is not None else s / 16)
    if few_cells:
        s = min(s, float(size.max()) / _MIN_CELLS)
    s = max(s, (float(size.max()) + 2 * pad) / (_MAX_CELLS - 4))
    rmax = float(np.max(hw, initial=0.0)) + margin
    g0 = vmin - pad - rmax - 1e-6 * s
    n = np.ceil((vmax + pad + rmax - g0) / s).astype(int).tolist()
    return {'g0': g0, 's': s, 'n': n, 'margin': margin}


def build_tiles(paths, closed, hw, px=None):
    """All the cells (for tests): see build_cells."""
    verts, lengths = flatten(paths)
    kind = edge_kinds(verts, lengths, closed)
    geom = _Geom(verts, kind, lengths)
    hw = np.asarray(hw, np.float64)
    ne = np.flatnonzero(geom.length > 0)
    bbox = np.r_[geom.bbox[ne, :2].min(0), geom.bbox[ne, 2:].max(0)]
    grid = make_grid(bbox, int((kind > 0).sum()), hw, px)
    n = grid['n']
    out = build_cells(
        geom,
        np.asarray(closed, bool),
        hw + grid['margin'],
        grid,
        ne,
        (0, 0, n[0] - 1, n[1] - 1),
    )
    out['grid'] = grid
    return out


class _TileSet:
    """The shapes of one plane: outlines, levels of detail and their cells.

    update: called when the cells to draw change.
    """

    def __init__(self, update) -> None:
        self.update = update
        self._n = 0
        self._center = np.zeros(3)
        self._scale = 1.0
        self._tile_vbo = gloo.VertexBuffer(divisor=1)
        self._cell_vbo = gloo.VertexBuffer(divisor=1)
        self.uniforms = {}
        self._tile_data = np.zeros((0, 8), np.float32)
        self._tile_order = None
        self._view = ('dir', 1, 1)
        self._box_tile = self._box_cell = None
        self._span = (1.0, 1.0)
        self._walk = False
        self._geom = _Geom(np.zeros((0, 2)), np.zeros(0), np.zeros(0, int))
        self._closed = np.zeros(0, bool)
        self._hw = np.zeros(0)
        self._z = np.zeros(0)
        self._fill = np.zeros((0, 4), np.float32)
        self._edge = np.zeros((0, 4), np.float32)
        self._sources = None
        self._eps_min = 0.0
        self._levels = {}
        self._level = _NO_LEVEL
        self.stats = {}

    # --- data

    def set_data(
        self,
        paths,
        closed,
        fill_color,
        edge_color,
        edge_width,
        sources=None,
        z=None,
    ):
        """Set the shapes, in drawing order (bottom first).

        z: the plane (offset along z) of each shape (None: all 0).

        The cells are built when drawn, for the level of detail of the view
        (outlines simplified within _LOD_PX pixels), and cached.

        sources: an object per shape (e.g. its data array): if given, and the
        same objects as the last time but for a few (or one more), only those
        shapes are updated (see update_shapes).
        """
        closed = np.asarray(closed, bool)
        fill_color = np.asarray(fill_color, np.float32).reshape(-1, 4)
        edge_color = np.asarray(edge_color, np.float32).reshape(-1, 4)
        edge_width = np.asarray(edge_width, np.float64)
        z = np.zeros(len(paths)) if z is None else np.asarray(z, np.float64)
        if sources is not None and self._try_incremental(
            paths, closed, fill_color, edge_color, edge_width, sources, z
        ):
            return
        self._sources = None if sources is None else list(sources)
        self._levels = {}
        self._level = _NO_LEVEL
        verts, lengths = flatten(paths)
        self._closed = closed
        self._geom = _Geom(verts, edge_kinds(verts, lengths, closed), lengths)
        self._hw = edge_width / 2
        self._z = z
        self._fill = fill_color
        self._edge = edge_color
        if len(paths) == 0 or not len(verts):
            self._n = 0
            self.update()
            return
        self._center = np.append(verts.mean(axis=0), 0.5 * (z.min() + z.max()))
        self._scale = float(np.ptp(verts, axis=0).max()) or 1.0
        d = np.diff(verts, axis=0)
        self._eps_min = (
            1e-3 * float(np.median(np.hypot(*d.T))) if len(d) else 0
        )
        self._n = -1  # (not built yet)
        self.update()

    def _try_incremental(self, paths, closed, fill, edge, width, sources, z):
        old = self._sources
        n_old, n = len(self._closed), len(paths)
        if old is None or n_old == 0 or n not in (n_old, n_old + 1):
            return False
        changed = [k for k in range(n_old) if sources[k] is not old[k]]
        if n > n_old:
            changed.append(n_old)
        if len(changed) > max(8, n // 64):
            return False
        m = min(n, n_old)
        changed = set(changed)
        changed.update(
            np.flatnonzero(
                (closed[:m] != self._closed[:m])
                | (width[:m] / 2 != self._hw[:m])
                | (z[:m] != self._z[:m])
            ).tolist()
        )
        recolor = np.flatnonzero(
            np.any(fill[:m] != self._fill[:m], axis=1)
            | np.any(edge[:m] != self._edge[:m], axis=1)
        )
        ks = sorted(changed)
        self._sources = list(sources)
        if len(recolor):
            self.update_shapes(
                recolor, fill_color=fill[recolor], edge_color=edge[recolor]
            )
        if ks:
            self.update_shapes(
                ks,
                paths=[paths[k] for k in ks],
                closed=closed[ks],
                fill_color=fill[ks],
                edge_color=edge[ks],
                edge_width=width[ks],
                z=z[ks],
            )
        return True

    def update_shapes(
        self,
        indices,
        paths=None,
        closed=None,
        fill_color=None,
        edge_color=None,
        edge_width=None,
        z=None,
    ):
        """Edit some shapes in place (index == number of shapes: a new one,
        on top; an empty path: no shape).

        Colors only rewrite the shapes table. Outlines (and widths) rebuild
        the cells around the old and new outlines, in the level of detail
        shown (the other levels are dropped).
        """
        indices = np.atleast_1d(np.asarray(indices, np.int64))
        n_old = len(self._closed)
        n_new = max(n_old, int(indices.max()) + 1) if len(indices) else n_old
        if n_new > n_old:
            grow = n_new - n_old
            self._closed = np.append(self._closed, np.ones(grow, bool))
            self._hw = np.append(self._hw, np.zeros(grow))
            self._z = np.append(self._z, np.zeros(grow))
            self._fill = np.vstack(
                [self._fill, np.zeros((grow, 4), np.float32)]
            )
            self._edge = np.vstack(
                [self._edge, np.zeros((grow, 4), np.float32)]
            )
        if fill_color is not None:
            self._fill[indices] = fill_color
        if edge_color is not None:
            self._edge[indices] = edge_color
        if closed is not None:
            self._closed[indices] = closed
        if edge_width is not None:
            self._hw[indices] = np.asarray(edge_width, np.float64) / 2
        if z is not None:
            self._z[indices] = z
        geometry = (
            paths is not None
            or closed is not None
            or edge_width is not None
            or z is not None
        )
        if not geometry:
            for rec in self._levels.values():
                self._write_shapes(rec, indices)
            self.update()
            return
        if paths is not None:
            for k, path in zip(indices.tolist(), paths, strict=True):
                v = np.asarray(path, np.float64).reshape(-1, 2)
                kind = edge_kinds(v, [len(v)], self._closed[k : k + 1])
                self._geom.set_shape(k, v, kind)
        if self._n == 0 and len(self._closed):
            self._n = -1
        if self._level is _NO_LEVEL:
            self._levels = {}
            self.update()
            return
        rec = self._levels[self._level]
        self._levels = {self._level: rec}
        ok = True
        for k in indices.tolist():
            ok = ok and self._edit_level(rec, k)
        if not ok:
            self._levels = {}
            self._level = _NO_LEVEL
        else:
            self._show(rec)
        self.update()

    # --- levels of detail

    def _level_geom(self, level, verts, kind, lengths, closed):
        if level is None:
            return verts, kind, lengths
        idx, lengths, kind = simplify(
            verts, lengths, closed, kind, self._unit * 2.0**level
        )
        return verts[idx], kind, lengths

    def _build_level(self, level):
        """Geometry, grid, texture and cells of a level of detail (None: not
        simplified)."""
        verts, kind, lengths = self._level_geom(
            level, *self._geom.compact(), self._closed
        )
        geom = _Geom(verts, kind, lengths)
        n_s = len(lengths)
        ne = np.flatnonzero(geom.length > 0)
        bbox = np.array([0.0, 0.0, 1.0, 1.0])
        if len(ne):
            bbox = np.r_[geom.bbox[ne, :2].min(0), geom.bbox[ne, 2:].max(0)]
        px = None
        if level is not None:
            px = self._unit * 2.0**level / _LOD_PX
        # (stacks: more cells, more entries for the shapes of all planes)
        z = self._z[ne]
        one_plane = not len(z) or z.min() == z.max()
        grid = make_grid(bbox, int((kind > 0).sum()), self._hw, px, one_plane)
        n = grid['n']
        reach = self._hw + grid['margin']
        out = build_cells(
            geom,
            self._closed,
            reach,
            grid,
            ne,
            (0, 0, n[0] - 1, n[1] - 1),
            self._z,
        )
        shape_cap = n_s + max(64, n_s // 4)
        top = 4 * shape_cap
        need = top + len(out['segs']) + len(out['ent'][0])
        rows = -(-int(need * _SLACK) // _TEX_WIDTH) + 1
        rec = {
            'level': level,
            'geom': geom,
            'grid': grid,
            'reach': reach,
            'data': np.zeros((rows * _TEX_WIDTH, 4), np.float32),
            'rows': rows,
            'top': top,
            'shape_cap': shape_cap,
            'cells': np.zeros((0, 8)),
            'segs': 0,
            'texture': None,
        }
        self._write_shapes(rec, np.arange(n_s))
        self._append(rec, out)
        # (the room for edits is not uploaded)
        rec['texture'] = gloo.Texture2D(
            shape=(rows, _TEX_WIDTH, 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        self._upload(rec, 0, rec['top'])
        return rec

    def _write_shapes(self, rec, ks):
        """Shapes table rows (and their upload, if the texture exists)."""
        ks = np.asarray(ks, np.int64)
        if not len(ks):
            return
        tab = rec['data'][: 4 * rec['shape_cap']].reshape(-1, 4, 4)
        geom = rec['geom']
        tab[ks, 0, 0] = self._hw[ks]
        tab[ks, 0, 1] = rec['reach'][ks]
        tab[ks, 0, 2] = self._closed[ks]
        tab[ks, 0, 3] = self._z[ks]
        # (empty shapes: an empty box, never drawn)
        bbox = np.where(np.isfinite(geom.bbox[ks]), geom.bbox[ks], 0.0)
        bbox[geom.length[ks] == 0] = (1, 1, 0, 0)
        # (relative to the grid origin, see draw)
        tab[ks, 1] = bbox - np.tile(rec['grid']['g0'], 2)
        tab[ks, 2] = self._fill[ks]
        tab[ks, 3] = self._edge[ks]
        if rec['texture'] is not None:
            self._upload(rec, 4 * int(ks.min()), 4 * int(ks.max()) + 4)

    def _upload(self, rec, lo, hi):
        r0, r1 = lo // _TEX_WIDTH, (hi - 1) // _TEX_WIDTH + 1
        rec['texture'].set_data(
            rec['data'][r0 * _TEX_WIDTH : r1 * _TEX_WIDTH].reshape(
                r1 - r0, _TEX_WIDTH, 4
            ),
            offset=(r0, 0),
        )

    def _append(self, rec, out):
        """Write the segments and entries of new cells; add the cells."""
        segs = out['segs']
        shape, inside, seg_first, seg_count, ez = out['ent']
        if rec['top'] + len(segs) + len(shape) > len(rec['data']):
            self._compact(rec, len(segs) + len(shape))
        o_seg = rec['top']
        o_ent = o_seg + len(segs)
        end = o_ent + len(shape)
        d = rec['data']
        d[o_seg:o_ent] = segs
        ent = d[o_ent:end]
        ent[:, 0] = np.where(inside, -(shape + 1), shape + 1)
        ent[:, 1] = seg_first + o_seg
        ent[:, 2] = seg_count
        ent[:, 3] = ez
        rec['top'] = end
        rec['segs'] += len(segs)
        ci, cj, cf, cc, cr, zlo, zhi, solid = out['cells']
        rec['cells'] = np.vstack(
            [
                rec['cells'],
                np.column_stack(
                    [ci, cj, cf + o_ent, cc, cr + o_ent, zlo, zhi, solid]
                ),
            ]
        )
        if rec['texture'] is not None and end > o_seg:
            self._upload(rec, o_seg, end)
        return True

    def _compact(self, rec, extra):
        """Drop the lists of the replaced cells (and grow if needed)."""
        d, lv = rec['data'], rec['cells']
        top = 4 * rec['shape_cap']
        n_lv = len(lv)
        count = lv[:, 3].astype(np.int64)
        multi = lv[:, 4] != lv[:, 2]  # (and their entries by plane down)
        first = np.r_[lv[:, 2], lv[multi, 4]].astype(np.int64)
        count = np.r_[count, count[multi]]
        ent = d[_ranges(first, count)]
        # (the segments of the entries by plane down: those of the same
        # entries of the cell, from the lowest plane)
        n_p = int(count[:n_lv].sum())
        s_first = ent[:, 1].astype(np.int64)
        s_count = ent[:, 2].astype(np.int64)
        s_count[n_p:] = 0
        segs = d[_ranges(s_first, s_count)]
        need = top + len(segs) + len(ent) + extra
        if need * 1.25 > len(d):
            rows = -(-int(need * _SLACK) // _TEX_WIDTH) + 1
            new = np.zeros((rows * _TEX_WIDTH, 4), np.float32)
            new[:top] = d[:top]
            rec['data'], rec['rows'], d = new, rows, new
            rec['texture'] = gloo.Texture2D(
                shape=(rows, _TEX_WIDTH, 4),
                internalformat='rgba32f',
                interpolation='nearest',
            )
            self.uniforms['u_data'] = rec['texture']
            self.uniforms['u_tex_shape'] = (_TEX_WIDTH, rows)
        o_ent = top + len(segs)
        d[top:o_ent] = segs
        moved = top + np.cumsum(s_count) - s_count
        if len(ent) > n_p:
            src = np.where(s_count[:n_p] > 0, s_first[:n_p], -1)
            by_src = np.argsort(src, kind='stable')
            k = np.searchsorted(src[by_src], s_first[n_p:])
            moved[n_p:] = moved[by_src[np.minimum(k, n_p - 1)]]
        ent[:, 1] = moved
        d[o_ent : o_ent + len(ent)] = ent
        new_first = o_ent + np.cumsum(count) - count
        lv[:, 2] = lv[:, 4] = new_first[:n_lv]
        lv[multi, 4] = new_first[n_lv:]
        rec['top'] = o_ent + len(ent)
        rec['segs'] = len(segs)
        self._upload(rec, 0, rec['top'])

    def _edit_level(self, rec, k):
        """Rebuild the cells around shape k (old and
        new outline), from the shapes there. False: rebuild the level."""
        geom, grid = rec['geom'], rec['grid']
        if k >= rec['shape_cap']:
            return False
        old_bbox = geom.bbox[k].copy() if k < len(geom.length) else None
        old_reach = rec['reach'][k] if k < len(rec['reach']) else 0.0
        v, kind = self._geom.shape(k)
        if len(v):
            v, kind, _ = self._level_geom(
                rec['level'],
                v,
                kind,
                np.array([len(v)]),
                self._closed[k : k + 1],
            )
        geom.set_shape(k, v, kind)
        rec['reach'] = self._hw + grid['margin']
        r = max(old_reach, rec['reach'][k])
        boxes = np.array(
            [b for b in (old_bbox, geom.bbox[k]) if b is not None]
        )
        boxes = boxes[np.all(np.isfinite(boxes), axis=1)]
        self._write_shapes(rec, [k])
        if not len(boxes):
            return True
        g0, s = grid['g0'], grid['s']
        nc = np.array(grid['n'])
        lo = np.floor((boxes[:, :2].min(0) - r - g0) / s).astype(np.int64)
        hi = np.floor((boxes[:, 2:].max(0) + r - g0) / s).astype(np.int64)
        if np.any(lo < 0) or np.any(hi >= nc):
            return False  # (out of the grid)
        rect = (*lo.tolist(), *hi.tolist())
        wlo, whi = g0 + lo * s, g0 + (hi + 1) * s
        rr = rec['reach'][:, None]
        near = np.flatnonzero(
            (geom.length > 0)
            & np.all(geom.bbox[:, :2] - rr <= whi, axis=1)
            & np.all(geom.bbox[:, 2:] + rr >= wlo, axis=1)
        )
        out = build_cells(
            geom, self._closed, rec['reach'], grid, near, rect, self._z
        )
        cells = rec['cells']
        ci = cells[:, :2].astype(np.int64)
        inside = np.all((ci >= lo) & (ci <= hi), axis=1)
        rec['cells'] = cells[~inside]
        self._append(rec, out)
        return True

    def _show(self, rec):
        self._tile_data = rec['cells']
        self._tile_order = None
        self._set_order(self._view)
        self._n = len(rec['cells'])
        p = self.uniforms
        p['u_data'] = rec['texture']
        p['u_tex_shape'] = (_TEX_WIDTH, rec['rows'])
        g = rec['grid']
        p['u_grid'] = (
            g['g0'][0],
            g['g0'][1],
            g['s'],
            float(rec['reach'].max(initial=0.0)) + 1e-6 * g['s'],
        )
        lv = rec['cells']
        n_i, n_j = g['n']
        table = np.zeros((n_j, n_i, 2, 4), np.float32)
        ij = lv[:, :2].astype(np.int64)
        table[ij[:, 1], ij[:, 0], 0] = lv[:, [2, 3, 4, 7]]
        table[ij[:, 1], ij[:, 0], 1, :2] = lv[:, 5:7]
        rec['table'] = gloo.Texture2D(
            table.reshape(n_j, 2 * n_i, 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        p['u_cells'] = rec['table']
        p['u_cells_shape'] = (2 * n_i, n_j)
        zlo = float(lv[:, 5].min(initial=0.0))
        zhi = float(lv[:, 6].max(initial=0.0))
        self._box_tile = gloo.VertexBuffer(
            np.zeros((1, 4), np.float32), divisor=1
        )
        self._box_cell = gloo.VertexBuffer(
            np.array([[0, zlo, zhi, -1]], np.float32), divisor=1
        )
        self._span = (float(n_i), float(n_j))
        # several planes: one box, the rays walk the cells (one fragment per
        # pixel; boxes per cell overlap along the rays in 3D)
        self._walk = zlo != zhi
        p['u_zrange'] = (zlo, zhi)
        self.stats = {
            'level': rec['level'],
            'verts': int(rec['geom'].length.sum()),
            'grid': tuple(g['n']),
            'tiles': len(lv),
            'entries': int(lv[:, 3].sum()),
            'segs': rec['segs'],
            'max_entries': int(lv[:, 3].max(initial=0)),
            'texels': int(rec['top']),
        }

    def _use_level(self, level):
        if level == self._level:
            return
        rec = self._levels.pop(level, None) or self._build_level(level)
        self._levels[level] = rec  # (most recently used last)
        while len(self._levels) > _MAX_LEVELS:
            self._levels.pop(next(iter(self._levels)))
        self._level = level
        self._show(rec)

    @property
    def _unit(self):
        return self._scale * 2.0**-24

    def _set_order(self, view):
        """Draw the cells back to front (see _cell_order)."""
        if view == self._tile_order:
            return
        self._tile_order = view
        d = np.asarray(self._tile_data[_cell_order(self._tile_data, view)])
        d = d.astype(np.float32)
        self._tile_vbo.set_data(np.ascontiguousarray(d[:, :4]))
        self._cell_vbo.set_data(np.ascontiguousarray(d[:, 4:8]))

    def prepare_view(self, plane_to_fb, eye=None):
        """Level of detail and order of the cells, for the view.

        plane_to_fb: 4x4 (homogeneous) plane -> framebuffer; eye: the eye in
        the plane (None: parallel rays).
        Returns the depth (in the framebuffer) of the center of the shapes.
        """
        # view direction and size of a pixel (at the center of the shapes)
        fb = _project(plane_to_fb, self._center[None])[0]
        near, far, side, center = _project(
            np.linalg.inv(plane_to_fb),
            np.array(
                [
                    [fb[0], fb[1], -0.5],
                    [fb[0], fb[1], 0.5],
                    [fb[0] + 1, fb[1], fb[2]],
                    fb,
                ]
            ),
        )
        px = np.linalg.norm(side - center)
        eps = _LOD_PX * px
        level = None
        if _LOD_PX > 0 and eps > self._eps_min:
            level = int(np.floor(np.log2(eps / self._unit)))
        self._use_level(level)
        if eye is None:
            d = far - near
            self._view = (
                'dir',
                1 if d[0] >= 0 else -1,
                1 if d[1] >= 0 else -1,
            )
        else:
            g = self._levels[self._level]['grid']
            e = np.floor((eye[:2] - g['g0']) / g['s'])
            self._view = (
                'eye',
                *np.clip(e, -1, _MAX_CELLS).astype(int).tolist(),
            )
        self._set_order(self._view)
        return fb[2]

    def view_uniforms(self, plane_to_fb, fb_to_render, center_fb):
        """Uniforms relative to an anchor: the point of the plane under the
        center of the view (in the grid), computed in float64.

        plane_to_fb, fb_to_render: 4x4 (homogeneous) plane -> framebuffer
        -> render; center_fb: the center of the view in the framebuffer.
        """
        g = self._levels[self._level]['grid']
        g0, s, n = g['g0'], g['s'], np.asarray(g['n'])
        fb_to_plane = np.linalg.inv(plane_to_fb)

        def unproject(fb):
            q = fb_to_plane @ np.append(fb, 1.0)
            return q[:3] / q[3]

        near = unproject(np.r_[center_fb[:2], -0.5])
        far = unproject(np.r_[center_fb[:2], 0.5])
        anchor = self._center[:2]
        d = far - near
        if abs(d[2]) > 1e-6 * np.linalg.norm(d):
            anchor = near[:2] - near[2] / d[2] * d[:2]
        cell = np.clip((anchor - g0) / s, 0, n)
        cell_i = np.floor(cell)
        anchor = g0 + cell * s
        to_anchor = np.eye(4)
        to_anchor[:2, 3] = anchor
        a_fb = plane_to_fb @ np.r_[anchor, 0.0, 1.0]
        a_fb = a_fb[:3] / a_fb[3]
        from_fb_anchor = np.eye(4)
        from_fb_anchor[:3, 3] = -a_fb
        rel_to_fb = from_fb_anchor @ plane_to_fb @ to_anchor
        # (a depth step that stays between the near and far planes)
        dz = 0.5 * (1.0 - a_fb[2]) if a_fb[2] < 0.5 else -0.5 * (1.0 + a_fb[2])
        return {
            'u_fb_to_rel': np.linalg.inv(rel_to_fb).T.astype(np.float32),
            'u_rel_to_fb': rel_to_fb.T.astype(np.float32),
            'u_rel_to_render': (
                fb_to_render @ plane_to_fb @ to_anchor
            ).T.astype(np.float32),
            'u_fb_anchor': a_fb.astype(np.float32),
            'u_anchor': (*cell_i, *(cell - cell_i)),
            'u_dz': float(dz) or 0.5,
            'u_tol': 1e-6 * float(n.max()) * s,
        }


def _cell_order(cells, view):
    """The order to draw cells (i, j first) back to front: view: ('dir',
    sign x, sign y) for parallel rays (towards +x/-x, +y/-y), or ('eye', i,
    j), the cell of the eye, for rays from a point (perspective).

    Along any ray, i and j are monotonic, away from the eye: the cells in
    rows and columns, each axis from far to near, composite the cells that a
    ray crosses in order (the planes of a stack, and strokes behind a
    translucent fill, near edge-on, show through).
    """
    n = _MAX_CELLS
    if view[0] == 'dir':
        i = cells[:, 0] if view[1] < 0 else n - 1 - cells[:, 0]
        j = cells[:, 1] if view[2] < 0 else n - 1 - cells[:, 1]
    else:
        # (beyond the grid: clipped, the same order)
        ei, ej = np.clip(view[1:], -1, n)
        i = n - 1 - np.minimum(np.abs(cells[:, 0] - ei), n - 1)
        j = n - 1 - np.minimum(np.abs(cells[:, 1] - ej), n - 1)
    return _radix_argsort((j * n + i).astype(np.int64), 20)


def _eye(plane_to_fb):
    """The eye (the center of projection) in the plane, or None (parallel
    rays): the point that maps to infinity along the depth."""
    e = np.linalg.inv(plane_to_fb) @ np.array([0.0, 0.0, 1.0, 0.0])
    if abs(e[3]) <= 1e-12 * np.linalg.norm(e[:3]):
        return None
    return e[:3] / e[3]


def _matrix(transform):
    """4x4 (column vectors) of a linear (projective) vispy transform."""
    return np.asarray(transform.map(np.eye(4)), np.float64).T


def _project(matrix, pts):
    """(N, 3) points through a 4x4 (homogeneous) matrix."""
    q = np.asarray(pts, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    w = np.asarray(pts, np.float64) @ matrix[3, :3] + matrix[3, 3]
    return q / w[:, None]


class ShapesTilesVisual(Visual):
    """Shapes composited per pixel (see the module docstring).

    The shapes are in one or more planes: z = 0 of the visual (set_data), or
    planes of the visual (set_planes): stacks of parallel planes, each with
    its own cells and one draw, drawn back to front.
    """

    def __init__(self) -> None:
        super().__init__(vcode=_VERT, fcode=_FRAG)
        self._corner_vbo = gloo.VertexBuffer(_box_template())
        self._sets = {}  # key -> (plane matrix (4x4), _TileSet)
        self._draw_mode = 'triangles'
        p = self.shared_program
        p['u_opacity'] = 1.0
        p['u_ref'] = _REF
        p['a_corner'] = self._corner_vbo
        self.set_gl_state('translucent', depth_test=True)
        self._set_values = {}  # (the uniforms and buffers set last)
        self.freeze()

    # --- data

    def set_data(
        self, paths, closed, fill_color, edge_color, edge_width, sources=None
    ):
        """Set the shapes (in z = 0 of the visual), in drawing order (bottom
        first). Same as one plane of set_planes."""
        self.set_planes(
            [
                (
                    None,
                    np.eye(4),
                    {
                        'paths': paths,
                        'closed': closed,
                        'fill_color': fill_color,
                        'edge_color': edge_color,
                        'edge_width': edge_width,
                        'sources': sources,
                    },
                )
            ]
        )

    def set_planes(self, planes):
        """Set the shapes of each plane.

        planes: (key, matrix, data) for each stack of parallel planes: key:
        hashable (the same key as last time: only the changed shapes of the
        stack are updated, if sources are given), matrix: 4x4 (orthonormal)
        planes (x, y, z = the offset of each shape, see _TileSet.set_data)
        -> visual, data: the arguments of _TileSet.set_data.
        """
        old = self._sets
        self._sets = {}
        for key, matrix, data in planes:
            tiles = old[key][1] if key in old else _TileSet(self.update)
            tiles.set_data(**data)
            self._sets[key] = (np.asarray(matrix, np.float64), tiles)
        self.update()

    def update_shapes(self, indices, **kwargs):
        """Edit some shapes of the (single) plane: see _TileSet."""
        for _, tiles in self._sets.values():
            tiles.update_shapes(indices, **kwargs)

    @property
    def n_shapes(self) -> int:
        """Number of shapes (in all the planes)."""
        return sum(len(t._closed) for _, t in self._sets.values())

    @property
    def stats(self):
        return {str(k): t.stats for k, (_, t) in self._sets.items() if t.stats}

    # --- drawing

    def _prepare_transforms(self, view) -> None:
        """The transforms are uniforms, relative to the view: see draw."""

    def _front_face(self, tiles, plane_to_render, flip=False):
        """Front face of the boxes (the plane and the transforms may flip
        them)."""
        eps = 1e-3 * tiles._scale
        pts = tiles._center + np.vstack([np.zeros(3), np.eye(3) * eps])
        mapped = _project(plane_to_render, pts)
        det = np.linalg.det(mapped[1:] - mapped[0])
        return 'cw' if (det > 0) != flip else 'ccw'

    def _set(self, name, value):
        """Set a uniform or buffer of the program, if changed (the same
        object as last time: unchanged)."""
        if self._set_values.get(name) is not value:
            self._set_values[name] = value
            self.shared_program[name] = value

    def _prepare_draw(self, view):
        return True

    def draw(self):
        if not self.visible:
            return
        # (every frame: the camera changes the transforms, not the system;
        # the shader maps the pixels back to the plane, relative to a point
        # near the view center: one float64 matrix of the whole transform)
        to_fb_matrix = _matrix(
            self.transforms.get_transform('visual', 'framebuffer')
        )
        fb_to_render = _matrix(self.transforms.framebuffer_transform)
        center_fb = _project(np.linalg.inv(fb_to_render), np.zeros((1, 3)))[0]
        todo = []
        for matrix, tiles in self._sets.values():
            if tiles._n == 0:
                continue
            plane_to_fb = to_fb_matrix @ matrix
            depth = tiles.prepare_view(plane_to_fb, _eye(plane_to_fb))
            if tiles._n:
                todo.append((-depth, plane_to_fb, tiles))
        if not todo:
            return
        # Opacity filters (the layer opacity) apply to each shape, like the
        # mesh, which draws them one by one: in the compositing, not after.
        filters = [
            f
            for f in [*self._vshare.filters, *self._filters]
            if isinstance(f, Alpha)
        ]
        alphas = [f.alpha for f in filters]
        p = self.shared_program
        p['u_opacity'] = float(np.prod(alphas))
        for f in filters:
            f.fshader['alpha'] = 1.0
        try:
            # back to front (larger framebuffer z is farther)
            for _, plane_to_fb, tiles in sorted(todo, key=lambda t: t[0]):
                for name, value in tiles.uniforms.items():
                    self._set(name, value)
                if tiles._walk:
                    self._set('a_tile', tiles._box_tile)
                    self._set('a_cell', tiles._box_cell)
                    p['u_span'] = tiles._span
                    p['u_walk'] = 1.0
                else:
                    self._set('a_tile', tiles._tile_vbo)
                    self._set('a_cell', tiles._cell_vbo)
                    p['u_span'] = (1.0, 1.0)
                    p['u_walk'] = 0.0
                rel = tiles.view_uniforms(plane_to_fb, fb_to_render, center_fb)
                for name, value in rel.items():
                    p[name] = value
                # (every draw: napari sets the whole state, for the blending)
                self.update_gl_state(
                    cull_face=True,
                    # (walk: the back faces, one per pixel, eye inside too)
                    front_face=self._front_face(
                        tiles, fb_to_render @ plane_to_fb, flip=tiles._walk
                    ),
                    depth_func='lequal',
                )
                super().draw()
        finally:
            for f, a in zip(filters, alphas, strict=True):
                f.fshader['alpha'] = float(a)

    def _compute_bounds(self, axis, view):
        return None
