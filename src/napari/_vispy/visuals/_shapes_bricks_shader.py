"""GLSL for the brick grid proxy box and its per-fragment ray marcher."""

from napari._vispy.visuals._shapes_bricks_lod import LOD_FACTOR

SHAPE_TEXELS = 6  # bounding ball, stroke metadata, plane axes, colors
# Lists of bricks: at pairs of texels, counted from this one (as float32)
MID_PAIR = 1 << 24

VERTEX_SHADER = """
uniform vec3 u_lo;
uniform vec3 u_hi;
uniform mat4 u_vis_to_render;
attribute vec3 a_corner;
void main() {
    vec3 pos = mix(u_lo, u_hi, a_corner);
    gl_Position = u_vis_to_render * vec4(pos, 1.0);
}
"""

FRAGMENT_SHADER = (
    f'#define SHAPE_TEXELS {float(SHAPE_TEXELS)}\n'
    f'#define MID_PAIR {float(MID_PAIR)}\n'
    f'#define LOD_FACTOR {float(LOD_FACTOR)}\n'
    f'#define LOD_STEP {float(LOD_FACTOR) ** 0.5}\n'
    r"""
uniform sampler2D u_data;
uniform float u_tex_width;
uniform vec2 u_tex_inv;
uniform sampler2D u_bricks;
uniform float u_bricks_width;
uniform vec2 u_bricks_inv;
// Integer brick and fractional position of the visual-space ray anchor.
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
uniform float u_affine_px; // constant pixel size for affine views
uniform float u_margin;  // of the lists, beyond the half widths
// coarse level: entries in each block of 4x4x4 bricks (empty: skipped)
uniform sampler2D u_coarse;
uniform float u_coarse_width;
uniform vec2 u_coarse_inv;
uniform vec3 u_nc;
// the tree of averages (see _shapes_bricks_lod.py): all its levels, 2 texels
// per node; they fade in where a pixel is about a brick wide, and are drawn in
// bricks with more than LOD_CROWD shapes
uniform sampler2D u_lod;
uniform float u_lod_width;
uniform vec2 u_lod_inv;
uniform bool u_use_lod;
// Whether only a slab (along z) is drawn, and its anchor-relative limits.
uniform bool u_slab;
uniform vec2 u_slab_range;
uniform float u_fade;
// a stack of planes normal to an axis (if u_stack.w > 0.5): each brick has
// the range of its planes along it; stack.w = 2.0 for exact axis alignment
uniform vec4 u_stack;
uniform float u_hw_max;
// the depth of all the fragments (framebuffer z; > 1.5: of their hits)
uniform float u_flat_depth;
// Offset and enabled flag for a drag in a one-brick-deep grid.
uniform vec4 u_move;
// A slab meeting at most one plane can composite in list order.
uniform bool u_one_plane;
// anchor-relative visual -> the coordinates of the clipping planes
uniform mat4 u_vis_to_clip;

const int MAX_K = 16;
// A ray stops here: the shapes behind change a color by at most 3%.
const float OPAQUE = 0.97;
const float LOD_CROWD = 1024.0;
// The bricks per pixel where the averages start to show, and where only they do.
const float LOD_FROM = 0.35;
const float LOD_FULL = 0.7;
// Shapes thinner than a pixel are drawn wider than they are, so the averages
// cover more than the areas too (1.0: just the areas).
const float LOD_BOOST = 1.5;

// u_data: shapes (6 texels: bounding ball (center from grid origin, radius);
// moving, fill alpha, edge alpha, half width; x axis, closed; y axis, -; fill; edge),
// segments (ax, ay, bx, by, in the shape's plane, from the entry's reference
// point), entries (2 texels: +-(shape + 1) (negative: the reference point is
// inside), texels back to its first segment, segments, plane offset; the reference point (the
// brick center projected onto the plane), from the brick center;
// relative index of the entry mirrored within its coplanar group)
vec2 texel_uv(float i, float width, vec2 inv_size) {
    float row = floor(i * inv_size.x);
    // (floor: else compilers may add the 0.5 to i, which rounds it from 2**23)
    float col = floor(i - row * width);
    return (vec2(col, row) + 0.5) * inv_size;
}

vec4 fetch(float i) {
    return texture2D(u_data, texel_uv(i, u_tex_width, u_tex_inv));
}

// A texel of u_data as (column, row), and the one i after it: exact for up to
// 2**24 texels between them, wherever they are.
vec4 fetch_from(vec2 at, float i) {
    float col = at.x + i;
    float row = floor(col * u_tex_inv.x);
    return texture2D(u_data,
                     (vec2(col - row * u_tex_width, at.y + row) + 0.5) * u_tex_inv);
}

// The first entry of a brick: from its pair of texels (from the middle one).
vec2 list_start(float pair) {
    float half_width = 0.5 * u_tex_width;
    float row = floor(pair / half_width);
    return vec2(2.0 * (pair - row * half_width), row + MID_PAIR / half_width);
}

// Each brick and coarse block occupies one texel.
vec4 fetch_brick(float i) {
    return texture2D(u_bricks, texel_uv(i, u_bricks_width, u_bricks_inv));
}

float fetch_block(float i) {
    return texture2D(u_coarse, texel_uv(i, u_coarse_width, u_coarse_inv)).x;
}

// The average of node c (of the level with nodes w bricks wide), and how much
// of the light through all of it along each axis gets past.
void fetch_node(vec3 c, float w, out vec3 color, out vec3 clear) {
    float first = 0.0;
    for (float v = 1.0; v < w; v *= LOD_FACTOR) {
        vec3 m = ceil(u_n / v);
        first += m.x * m.y * m.z;
    }
    vec3 m = ceil(u_n / w);
    float i = 2.0 * (first + (c.z * m.y + c.y) * m.x + c.x);
    color = texture2D(u_lod, texel_uv(i, u_lod_width, u_lod_inv)).rgb;
    clear = 1.0 - texture2D(u_lod, texel_uv(i + 1.0, u_lod_width, u_lod_inv)).rgb;
}

// Composite node c behind acc; crossed: the bricks the ray crosses in it, along
// each axis. Returns its opacity.
float add_node(vec3 c, float w, vec3 crossed, inout vec4 acc) {
    vec3 rgb;
    vec3 clear;
    fetch_node(c, w, rgb, clear);
    clear = pow(max(clear, vec3(1e-6)), vec3(LOD_BOOST));
    // (as a part of the node that is in the grid)
    vec3 part = crossed / (min((c + 1.0) * w, u_n) - c * w);
    vec3 past = pow(max(1.0 - u_opacity * (1.0 - clear), vec3(1e-6)), part);
    float a = 1.0 - past.x * past.y * past.z;
    acc += (1.0 - acc.a) * a * vec4(rgb, 1.0);
    return a;
}

// A unit vector from its octahedral coordinates (see _octahedral).
vec3 decode_normal(vec2 q) {
    vec3 n = vec3(q, 1.0 - abs(q.x) - abs(q.y));
    float t = max(-n.z, 0.0);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return normalize(n);
}

vec3 from_fb(vec3 d) {
    vec4 q = u_fb_to_vis * vec4(d, 1.0);
    return q.xyz / q.w;
}

float orient(vec2 a, vec2 b, vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// One edge (a, b) of a shape, for a ray that hits the plane at p: toggles
// inside if it separates p from the origin; dist2: the least distance to the
// ray, squared. warp: the direction of the ray in the plane, and how much to
// shrink the plane along it to see it across the ray (1 / (1 + cosine)).
void test_edge(vec4 ab, vec2 p, vec3 warp, inout bool inside, inout float dist2) {
    vec2 a = ab.xy;
    vec2 ev = ab.zw - a;
    vec2 pa = p - a;
    if (((orient(a, ab.zw, vec2(0.0)) > 0.0) != (orient(a, ab.zw, p) > 0.0))
        && ((orient(vec2(0.0), p, a) > 0.0)
            != (orient(vec2(0.0), p, ab.zw) > 0.0))) {
        inside = !inside;
    }
    ev -= warp.z * dot(warp.xy, ev) * warp.xy;
    pa -= warp.z * dot(warp.xy, pa) * warp.xy;
    vec2 dv = pa - clamp(dot(pa, ev) / max(dot(ev, ev), 1e-30), 0.0, 1.0) * ev;
    dist2 = min(dist2, dot(dv, dv));
}

// Whether a point is on the hidden side of a clipping plane.
bool clipped(vec3 point) {
    return $clip_with_planes((u_vis_to_clip * vec4(point, 1.0)).xyz) < 0.0;
}

vec3 g_dn;
vec3 g_df;
float g_tf;
float px_at(float t) {
    if (u_affine_px > 0.0) return u_affine_px;
    return length(g_dn + (t / g_tf) * (g_df - g_dn));
}

// Off-plane fill coverage in screen pixels, including edge-on slab cuts.
float slab_coverage(vec3 ray_point, vec3 plane_point, vec3 normal,
                    float ray_normal, float pixel_size) {
    float distance = abs(dot(normal, ray_point - plane_point));
    float projected_normal = sqrt(max(1.0 - ray_normal * ray_normal, 1e-12));
    return clamp(1.5 - distance / (projected_normal * pixel_size), 0.0, 1.0);
}

float slab_fade(vec3 ray_point, float slab_mid, float slab_half) {
    float distance = abs(ray_point.z - slab_mid);
    return 1.0 - u_fade * clamp(distance / slab_half, 0.0, 1.0);
}

void main() {
    // Form the view ray in anchor-relative visual coordinates.
    vec2 px = gl_FragCoord.xy - u_fb_anchor.xy;
    vec3 ro = from_fb(vec3(px, 0.0));
    vec3 fa = from_fb(vec3(px, u_dz));
    vec3 rd = (fa - ro) * sign(u_dz);
    float tf = length(rd);
    rd /= tf;
    g_tf = tf * sign(u_dz);
    if (u_affine_px <= 0.0) {
        g_dn = from_fb(vec3(px + vec2(1.0, 0.0), 0.0)) - ro;
        g_df = from_fb(vec3(px + vec2(1.0, 0.0), u_dz)) - fa;
    }
    // between the near and far planes
    float t_near = dot(from_fb(vec3(px, -1.0 - u_fb_anchor.z)) - ro, rd);
    float t_far = dot(from_fb(vec3(px, 1.0 - u_fb_anchor.z)) - ro, rd);

    // Clip the ray to the grid in brick coordinates.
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
    // Clip to the displayed slab in visual coordinates.
    float ts0 = -1e30;
    float ts1 = 1e30;
    float s_mid = 0.5 * (u_slab_range.x + u_slab_range.y);
    float s_half = max(0.5 * (u_slab_range.y - u_slab_range.x), 1e-30);
    if (u_slab) {
        float sa = rd.z;
        float s0 = ro.z;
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
    // Sorted hits in this brick, plus a temporary slot for overflow.
    vec4 col[MAX_K + 1];
    float tk[MAX_K + 1];
    float sk[MAX_K + 1];
    // If all strokes hit within the ray's margin of their planes, the
    // plane lists already give the compositing order. Strokes thinner than a
    // pixel are drawn on their planes too, unless those are nearly edge-on.
    float ray_normal = dot(rd, u_stack.xyz);
    bool perpendicular = abs(ray_normal) == 1.0 && rd.xy == vec2(0.0);
    float px_max = max(px_at(t0), px_at(t1));
    float stroke_reach = max(u_hw_max, 0.5 * px_max) + 0.5 * px_max;
    bool sorted_by_plane = u_stack.w > 1.5 && u_move.w < 0.5 &&
        ((perpendicular && (!u_slab || u_stack.z == 1.0))
            || (!u_slab
                && (abs(ray_normal) * u_margin > stroke_reach + slack
                    || (u_hw_max < 0.5 * px_max && abs(ray_normal) > 0.125))));
    vec3 cblk = vec3(-1.0);
    float coarse_n = 0.0;
    // Walk occupied bricks front to back.
    for (int it = 0; it < 2048; it++) {
        // the block of 4x4x4 bricks: empty, jump past it
        vec3 blk = floor(c * 0.25);
        if (blk != cblk) {
            cblk = blk;
            coarse_n = fetch_block((blk.z * u_nc.y + blk.y) * u_nc.x + blk.x);
        }
        // the level to draw: nodes (w bricks wide) about as wide as a pixel
        // (0: the shapes; fade: how much of the average of the brick to mix in)
        float w = 0.0;
        float fade = 0.0;
        vec4 bk = vec4(0.0);
        if (u_use_lod) {
            float ratio = px_at(t_in) / max(u_b.x, max(u_b.y, u_b.z));
            fade = smoothstep(LOD_FROM, LOD_FULL, ratio);
            if (ratio >= LOD_FULL) {
                w = 1.0;
                float most = max(u_n.x, max(u_n.y, u_n.z));
                for (int l = 0; l < 24; l++) {
                    if (w * LOD_STEP > ratio || w >= most) break;
                    w *= LOD_FACTOR;
                }
            }
        }
        bool skip = coarse_n < 0.5 && u_move.w < 0.5 && w <= 4.0;
        if (!skip && w == 0.0) {
            bk = fetch_brick((c.z * u_n.y + c.y) * u_n.x + c.x);
            if (u_use_lod && bk.y > LOD_CROWD) w = 1.0;
        }
        if (skip || w > 0.0) {
            if (skip) w = 4.0;
            blk = floor(c / w);
            vec3 b_lo = blk * w;
            vec3 b_hi = b_lo + w;
            vec3 face = mix(b_lo, b_hi, max(st, 0.0));
            vec3 te = (face - o) * st * inv;
            float t_exit = min(min(te.x, te.y), te.z);
            if (!skip) {
                float t_end = min(t_exit, t1);
                float t_mid = 0.5 * (t_in + t_end);
                if (t_end > t_in && !clipped(ro + t_mid * rd)) {
                    float a = add_node(blk, w, abs(d) * (t_end - t_in), acc);
                    if (a > 1e-4) t_hit = min(t_hit, t_mid);
                    if (acc.a > OPAQUE) break;
                }
            }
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
        // the brick center, from the anchor
        vec3 bc = (c + 0.5 - u_ca - u_fa) * u_b;
        float px_out = px_at(t_out);
        int nk = 0;
        vec4 before = acc;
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
            && (sorted_by_plane || u_one_plane || bk.z == bk.w);
        bool opaque = false;
        for (int pass = u_move.w > 0.5 ? 0 : 1; pass < 2; pass++) {
            vec4 pass_brick = bk;
            vec3 pass_center = bc;
            vec3 pass_origin = ro;
            float entry_count = cnt;
            if (pass == 0) {
                if (u_move.w < 0.5 || it > 0) continue;
                vec3 c2 = floor(o + 0.5 * (t_in + t_out) * d - u_move.xyz / u_b);
                if (any(lessThan(c2, vec3(0.0))) || any(greaterThanEqual(c2, u_n))) continue;
                pass_brick = fetch_brick((c2.z * u_n.y + c2.y) * u_n.x + c2.x);
                pass_center = (c2 + 0.5 - u_ca - u_fa) * u_b;
                pass_origin = ro - u_move.xyz;
                entry_count = floor(pass_brick.y + 0.5);
            }
            vec2 list = list_start(pass_brick.x);
            // (a slab along the stack: only the run of entries of its
            // planes, sorted by plane, found by binary searches)
            float e0 = 0.0;
            if (u_slab && u_stack.z > 0.5 && pass == 1 && entry_count > 0.0) {
                float zc = pass_center.z;
                float eps = 1e-5 * u_b.z;
                vec2 zr = u_slab_range - zc + vec2(-eps, eps);
                float l0 = 0.0, h0 = entry_count, l1 = 0.0, h1 = entry_count;
                for (int i = 0; i < 24; i++) {
                    if (l0 >= h0 && l1 >= h1) break;
                    if (l0 < h0) {
                        float m = floor(0.5 * (l0 + h0));
                        if (fetch_from(list, 2.0 * m).w < zr.x) l0 = m + 1.0; else h0 = m;
                    }
                    if (l1 < h1) {
                        float m = floor(0.5 * (l1 + h1));
                        if (fetch_from(list, 2.0 * m).w <= zr.y) l1 = m + 1.0; else h1 = m;
                    }
                }
                e0 = l0;
                entry_count = max(l1 - l0, 0.0);
            }
            bool reverse_planes = sorted_by_plane && ray_normal < 0.0
                && !u_one_plane && bk.z != bk.w;
            for (int e = 0; e < 65536; e++) {
                if (float(e) >= entry_count || opaque) break;
                float slot = reverse_planes ? entry_count - 1.0 - float(e) : float(e);
                float ei = 2.0 * (e0 + slot);
                if (reverse_planes) ei += 2.0 * fetch_from(list, ei + 1.0).w;
                vec4 ent = fetch_from(list, ei);
                vec3 R;
                vec3 N = u_stack.xyz;
                if (u_stack.w > 0.5) {
                    R = pass_center + ent.w * N;
                } else {
                    vec4 ref_texel = fetch_from(list, ei + 1.0);
                    R = pass_center + ref_texel.xyz;
                    N = decode_normal(vec2(ent.w, ref_texel.w));
                }
                // The ray stays on one side of the plane in this brick, beyond
                // any stroke: skip the shape before reading more about it.
                if (!u_slab) {
                    float s_in = dot(N, pass_origin + t_in * rd - R);
                    float s_out = dot(N, pass_origin + t_out * rd - R);
                    if (s_in * s_out > 0.0
                        && min(abs(s_in), abs(s_out)) > u_hw_max + px_out + slack) continue;
                }
                float shape = floor(abs(ent.x) + 0.5) - 1.0;
                float sh = SHAPE_TEXELS * shape;
                // (the ray past the bounding ball of the shape: skip it)
                vec4 ball = fetch(sh);
                vec3 wc = ball.xyz - ag - pass_origin;
                float tc = dot(wc, rd);
                vec3 pc = wc - tc * rd;
                float rb = ball.w + 2.0 * px_at(clamp(tc + ball.w, t0, t1)) + slack;
                if (dot(pc, pc) > rb * rb) continue;
                vec4 s0 = fetch(sh + 1.0);
                if ((pass == 0) != (s0.x > 0.5)) continue;
                vec4 s1 = fetch(sh + 2.0);
                vec3 UY = fetch(sh + 3.0).xyz;
                R = pass_center + fetch_from(list, ei + 1.0).xyz;
                vec3 UX = s1.xyz;
                if (u_stack.w < 0.5) N = cross(UX, UY);
                float hw0 = s0.w;
                float dn = dot(N, rd);
                float plane_t = abs(dn) > 1e-9 ? dot(N, R - pass_origin) / dn : 1e30;
                // Fill at the plane hit or its nearest point in the slab.
                float fill_t = plane_t;
                if (u_slab) {
                    fill_t = abs(dn) > 1e-6 ? clamp(plane_t, ts0, ts1) : 0.5 * (ts0 + ts1);
                }
                bool owns_fill = fill_t >= t_in && fill_t < t_out;
                if (sorted_by_plane
                    && (!owns_fill || clipped(ro + fill_t * rd))) continue;
                if (!owns_fill) {
                    // Reject a brick whose ray interval stays beyond the stroke.
                    float s_in = dot(N, pass_origin + t_in * rd - R);
                    float s_out = dot(N, pass_origin + t_out * rd - R);
                    float px_far = px_at(t_out);
                    if (s_in * s_out > 0.0
                        && min(abs(s_in), abs(s_out)) > hw0 + px_far) continue;
                }
                float fa = s0.y * u_opacity;
                float ea = s0.z * u_opacity;
                bool do_fill = owns_fill && s1.w > 0.5 && fa > 0.0
                    && !clipped(ro + fill_t * rd);
                bool do_stroke = hw0 > 0.0 && ea > 0.0;
                if (!do_fill && !do_stroke) continue;
                float n_seg = floor(ent.z + 0.5);
                bool inside = ent.x < 0.0;
                // (no segments nearby: only the inside of a fill shows)
                if (n_seg < 0.5 && !(do_fill && inside)) continue;
                float pxs = px_at(owns_fill ? fill_t : 0.5 * (t_in + t_out));
                // Antialias the slab cut in screen space.
                float cover = 1.0;
                if (do_fill && fill_t != plane_t) {
                    cover = slab_coverage(pass_origin + fill_t * rd, R, N, dn, pxs);
                    do_fill = cover > 0.0;
                    if (!do_fill && !do_stroke) continue;
                }
                vec3 rel = pass_origin - R;
                vec3 local_origin = vec3(dot(rel, UX), dot(rel, UY), dot(rel, N));
                vec3 local_direction = vec3(dot(rd, UX), dot(rd, UY), dn);
                vec2 p = local_origin.xy + fill_t * local_direction.xy;
                // (the reference point is the origin of the segments)
                vec2 ref = vec2(0.0);
                // the plane along the slab axis (strokes are cut to the slab)
                float sR = R.z;
                float aux = UX.z;
                float auy = UY.z;
                float d2p = 1e30;
                float dray2 = 1e30;
                float stroke_t = 0.0;
                bool stroke_at_plane = false;
                float seg0 = ei - ent.y;
                // Segments beyond rq can neither cross the fill query nor
                // meet the stroke radius along the ray interval.
                float rq = do_fill ? length(p) + 0.5 * pxs : 0.0;
                if (do_stroke && fill_t == plane_t && abs(dn) > 1e-6) {
                    // On the shape plane, the ray's stroke cylinder cuts an
                    // ellipse with major radius equal to radius / |dot(N, rd)|.
                    float reach = max(hw0, 0.5 * px_max) + 0.5 * px_max;
                    rq = max(rq, length(p) + reach / abs(dn));
                } else if (do_stroke) {
                    float ta = owns_fill ? min(t_in, fill_t - u_margin) : t_in;
                    float tb = owns_fill ? max(t_out, fill_t + u_margin) : t_out;
                    float pe = max(px_at(max(ta, t0)), px_at(min(tb, t1)));
                    float rs = max(length(local_origin.xy + ta * local_direction.xy),
                                   length(local_origin.xy + tb * local_direction.xy));
                    if (t_in <= t0 || t_out >= t1) {
                        float g = length(u_n * u_b) + length(local_origin);
                        rs = max(rs, length(local_origin.xy) + g * length(local_direction.xy));
                    }
                    rq = max(rq, rs + max(hw0, 0.5 * pe) + pe);
                }
                // (float32 rounding of the order)
                rq += 1e-5 * length(u_b);
                float rq2 = rq * rq;
                vec3 warp = vec3(local_direction.xy, 1.0 / (1.0 + abs(dn)));
                // The edges are read four at a time: a pixel with thousands
                // of them, waiting for each, holds up the whole frame.
                for (int k = 0; k < 1048576; k += 4) {
                    if (float(k) >= n_seg) break;
                    vec4 edges[4];
                    float i0 = seg0 + float(k);
                    edges[0] = fetch_from(list, i0);
                    edges[1] = fetch_from(list, i0 + 1.0);
                    edges[2] = fetch_from(list, i0 + 2.0);
                    edges[3] = fetch_from(list, i0 + 3.0);
                    vec2 e0 = edges[0].zw - edges[0].xy;
                    vec2 cn = edges[0].xy + clamp(-dot(edges[0].xy, e0)
                        / max(dot(e0, e0), 1e-30), 0.0, 1.0) * e0;
                    if (dot(cn, cn) > rq2) break;
                    for (int j = 0; j < 4; j++) {
                        if (float(k + j) >= n_seg) break;
                        vec4 ab = edges[j];
                        if (sorted_by_plane) {
                            // (fill and stroke, both where the ray hits the plane)
                            test_edge(ab, p, warp, inside, d2p);
                            continue;
                        }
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
                            float q_lo = 0.0;
                            float q_hi = 1.0;
                            if (u_slab) {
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
                            vec3 w0 = local_origin - A;
                            float re = dot(local_direction, E);
                            float den = ee - re * re;
                            float sq = den > 1e-9 * ee
                                ? clamp((dot(E, w0) - re * dot(local_direction, w0)) / den, q_lo, q_hi)
                                : q_lo;
                            vec3 q = A + sq * E;
                            float t = dot(q - local_origin, local_direction);
                            vec3 delta = local_origin + t * local_direction - q;
                            float dist2 = dot(delta, delta);
                            // The plane's brick owns nearby stroke hits. Otherwise
                            // the brick containing the stroke hit owns it.
                            bool at_plane = abs(t - fill_t) <= u_margin;
                            t = clamp(t, t0, t1);
                            bool mine = at_plane ? owns_fill : (t >= t_in && t < t_out);
                            if (mine && dist2 < dray2 && !clipped(ro + t * rd)) {
                                dray2 = dist2;
                                stroke_t = t;
                                stroke_at_plane = at_plane;
                            }
                        }
                    }
                }
                if (sorted_by_plane) {
                    dray2 = d2p;
                    stroke_t = fill_t;
                    stroke_at_plane = true;
                }
                float fill_a = 0.0;
                if (do_fill) {
                    float dd = sqrt(d2p);
                    fill_a = fa * cover
                        * clamp(0.5 - (inside ? -dd : dd) / pxs, 0.0, 1.0);
                }
                float edge_a = 0.0;
                if (do_stroke) {
                    float pe = px_at(stroke_t);
                    float hwe = max(hw0, 0.5 * pe);
                    edge_a = ea * min(hw0 / hwe, 1.0)
                        * clamp(0.5 - (sqrt(dray2) - hwe) / pe, 0.0, 1.0);
                }
                float a = edge_a + (1.0 - edge_a) * fill_a;
                if (a <= 0.0) continue;
                vec3 rgb = vec3(0.0);
                if (edge_a > 0.0) rgb += edge_a * fetch(sh + 5.0).rgb;
                if (fill_a > 0.0) rgb += (1.0 - edge_a) * fill_a * fetch(sh + 4.0).rgb;
                // Strokes near their plane share its depth, so that shapes in
                // one plane are composited in their order.
                float hit_t = fill_a > 0.0 || stroke_at_plane ? fill_t : stroke_t;
                if (u_slab && u_fade > 0.0) {
                    float f = slab_fade(pass_origin + hit_t * rd, s_mid, s_half);
                    a *= f;
                    rgb *= f;
                }
                // Ordered hits blend immediately. Otherwise insert the hit into
                // the brick's depth-sorted list. The final slot absorbs overflow.
                if (ordered) {
                    acc.rgb += (1.0 - acc.a) * rgb;
                    acc.a += (1.0 - acc.a) * a;
                    t_hit = min(t_hit, hit_t);
                    opaque = acc.a > OPAQUE;
                    continue;
                }
                int j = nk;
                for (int jj = 0; jj < MAX_K; jj++) {
                    if (j <= 0) break;
                    if (!(tk[j - 1] > hit_t || (tk[j - 1] == hit_t && sk[j - 1] < shape)))
                        break;
                    col[j] = col[j - 1];
                    tk[j] = tk[j - 1];
                    sk[j] = sk[j - 1];
                    j--;
                }
                col[j] = vec4(rgb, a);
                tk[j] = hit_t;
                sk[j] = shape;
                nk++;
                if (nk > MAX_K) {
                    col[MAX_K - 1] += (1.0 - col[MAX_K - 1].a) * col[MAX_K];
                    nk = MAX_K;
                }
            }
        }

        // composite
        for (int i = 0; i < MAX_K; i++) {
            if (i >= nk) break;
            acc.rgb += (1.0 - acc.a) * col[i].rgb;
            acc.a += (1.0 - acc.a) * col[i].a;
            t_hit = min(t_hit, tk[i]);
        }
        if (fade > 0.0) {
            float t_mid = 0.5 * (t_in + t_out);
            if (!clipped(ro + t_mid * rd)) {
                float a = add_node(c, 1.0, abs(d) * (t_out - t_in), before);
                if (a > 1e-4) t_hit = min(t_hit, t_mid);
            }
            acc = mix(acc, before, fade);
        }
        if (acc.a > OPAQUE || t_out >= t1) break;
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
    // Convert premultiplied RGB for the visual and write its nearest depth.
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
)
