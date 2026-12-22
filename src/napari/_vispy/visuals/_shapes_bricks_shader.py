"""GLSL for the brick grid proxy box and its per-fragment ray marcher."""

SHAPE_TEXELS = 6  # bounding ball, stroke metadata, plane axes, colors

VERTEX_SHADER = """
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

FRAGMENT_SHADER = (
    f'#define SHAPE_TEXELS {float(SHAPE_TEXELS)}\n'
    r"""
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
uniform float u_affine_px; // constant pixel size for affine views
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
// the range of its planes along it; stack.w = 2.0 for exact axis alignment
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

const int MAX_K = 16;

// u_data: shapes (6 texels: bounding ball (center from grid origin, radius);
// moving, fill alpha, edge alpha, half width; x axis, closed; y axis, -; fill; edge),
// segments (ax, ay, bx, by, in the shape's plane, from the entry's reference
// point), entries (2 texels: +-(shape + 1) (negative: the reference point is
// inside), first segment, segments, plane offset; the reference point (the
// brick center projected onto the plane), from the brick center;
// relative index of the entry mirrored within its coplanar group)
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
    if (u_affine_px > 0.0) return u_affine_px;
    return length(g_dn + (t / g_tf) * (g_df - g_dn));
}

// Ordered hits blend immediately. Otherwise insert the hit into the brick's
// depth-sorted list. The final slot absorbs overflow.
#define EMIT_HIT() \
    if (ordered) { \
        acc.rgb += (1.0 - acc.a) * rgb; \
        acc.a += (1.0 - acc.a) * a; \
        t_hit = min(t_hit, tt); \
        opaque = acc.a > 0.998; \
        continue; \
    } \
    int j = nk; \
    for (int jj = 0; jj < MAX_K; jj++) { \
        if (j <= 0) break; \
        if (!(tk[j - 1] > tt || (tk[j - 1] == tt && sk[j - 1] < shape))) \
            break; \
        col[j] = col[j - 1]; \
        tk[j] = tk[j - 1]; \
        sk[j] = sk[j - 1]; \
        j--; \
    } \
    col[j] = vec4(rgb, a); \
    tk[j] = tt; \
    sk[j] = shape; \
    nk++; \
    if (nk > MAX_K) { \
        col[MAX_K - 1] += (1.0 - col[MAX_K - 1].a) * col[MAX_K]; \
        nk = MAX_K; \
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
    if (u_affine_px <= 0.0) {
        g_dn = from_fb(vec3(px + vec2(1.0, 0.0), 0.0)) - ro;
        g_df = from_fb(vec3(px + vec2(1.0, 0.0), u_dz)) - fa;
    }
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
    vec4 col[MAX_K + 1];
    float tk[MAX_K + 1];
    float sk[MAX_K + 1];
    // A contributing stroke point is no farther from the shape plane than
    // the stroke radius plus antialiasing. If that bound lies within
    // u_margin along the ray, the hit is assigned to the plane's brick and
    // its compositing depth is the plane depth. Then the list is already
    // in depth order (reversing plane order when seen from the other side).
    float ray_normal = dot(rd, u_stack.xyz);
    bool perpendicular = abs(ray_normal) == 1.0 && rd.xy == vec2(0.0);
    float px_max = max(px_at(t0), px_at(t1));
    float stroke_reach = max(u_hw_max, 0.5 * px_max) + 0.5 * px_max;
    bool sorted_by_plane = u_stack.w > 1.5 && u_move.w < 0.5 &&
        ((perpendicular && (!slab || u_slab.xyz == u_stack.xyz))
            || (!slab && abs(ray_normal) * u_margin > stroke_reach + slack));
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
            && (sorted_by_plane || u_ordered > 1.5 || (u_ordered > 0.5 && bk.z == bk.w));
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
            bool reverse_planes = sorted_by_plane && ray_normal < 0.0
                && u_ordered < 1.5 && bk.z != bk.w;
            for (int e = 0; e < 65536; e++) {
                if (float(e) >= pcnt || opaque) break;
                float slot = reverse_planes ? pcnt - 1.0 - float(e) : float(e);
                float ei = pbk.x + 2.0 * (e0 + slot);
                if (reverse_planes) ei += 2.0 * fetch(ei + 1.0).w;
                vec4 ent = fetch(ei);
                float shape = floor(abs(ent.x) + 0.5) - 1.0;
                float sh = SHAPE_TEXELS * shape;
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
                if (sorted_by_plane && !home) continue;
                if (!home) {
                    // the ray in the brick, all on one side of the plane, too
                    // far for a stroke
                    float s_in = dot(N, rro + t_in * rd - R);
                    float s_out = dot(N, rro + t_out * rd - R);
                    float px_far = px_at(t_out);
                    if (s_in * s_out > 0.0
                        && min(abs(s_in), abs(s_out)) > hw0 + px_far) continue;
                }
                float fa = s0.y * u_opacity;
                float ea = s0.z * u_opacity;
                bool do_fill = home && s1.w > 0.5 && fa > 0.0;
                bool do_stroke = hw0 > 0.0 && ea > 0.0;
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
                    float a = fa * cover;
                    if (a <= 0.0) continue;
                    vec3 rgb = a * fetch(sh + 4.0).rgb;
                    float tt = tq;
                    if (slab && u_fade > 0.0) {
                        float sd = abs(dot(u_slab.xyz, rro + tt * rd) - s_mid);
                        float f = 1.0 - u_fade * clamp(sd / s_half, 0.0, 1.0);
                        a *= f;
                        rgb *= f;
                    }
                    EMIT_HIT();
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
                float dray2 = 1e30;
                float tray = 0.0;
                bool ray_at = false;
                float seg0 = floor(ent.y + 0.5);
                // the segments are sorted by distance from the reference
                // point: past rq, none can change the result. The fill: a
                // crossing of p -> ref, or within the antialiasing of p. The
                // stroke: within reach of the ray's points it may take, in
                // the plane (along [ta, tb]; at the ends of the ray, any)
                float rq = do_fill ? length(p) + 0.5 * pxs : 0.0;
                if (do_stroke && tq == tp && abs(dn) > 1e-6) {
                    // On the shape plane, the ray's stroke cylinder cuts an
                    // ellipse with major radius equal to radius / |dot(N, rd)|.
                    float reach = max(hw0, 0.5 * px_max) + 0.5 * px_max;
                    rq = max(rq, length(p) + reach / abs(dn));
                } else if (do_stroke) {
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
                        vec3 delta = rop + t * rdp - q;
                        float dist2 = dot(delta, delta);
                        // a point of the stroke at the plane: the brick of the
                        // plane hit (with the fill); else the brick of t
                        // (within the margin: that brick lists this edge)
                        bool at_plane = abs(t - tq) <= u_margin;
                        t = clamp(t, t0, t1);
                        bool mine = at_plane ? home : (t >= t_in && t < t_out);
                        if (mine && dist2 < dray2) {
                            dray2 = dist2;
                            tray = t;
                            ray_at = at_plane;
                        }
                    }
                }
                float fill_a = 0.0;
                if (do_fill) {
                    float dd = sqrt(d2p);
                    fill_a = fa * cover
                        * clamp(0.5 - (inside ? -dd : dd) / pxs, 0.0, 1.0);
                }
                float edge_a = 0.0;
                if (do_stroke) {
                    float pe = px_at(tray);
                    float hwe = max(hw0, 0.5 * pe);
                    edge_a = ea * min(hw0 / hwe, 1.0)
                        * clamp(0.5 - (sqrt(dray2) - hwe) / pe, 0.0, 1.0);
                }
                float a = edge_a + (1.0 - edge_a) * fill_a;
                if (a <= 0.0) continue;
                vec3 rgb = vec3(0.0);
                if (edge_a > 0.0) rgb += edge_a * fetch(sh + 5.0).rgb;
                if (fill_a > 0.0) rgb += (1.0 - edge_a) * fill_a * fetch(sh + 4.0).rgb;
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
                EMIT_HIT();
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
    if (u_flat_depth > 1.5) {
        vec4 hit = u_vis_to_fb * vec4(ro + t_hit * rd, 1.0);
        gl_FragDepth = 0.5 * (hit.z / hit.w + u_fb_anchor.z) + 0.5;
    } else {
        gl_FragDepth = 0.5 * u_flat_depth + 0.5;
    }
}
"""
)
