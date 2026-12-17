// Lookup table kernels mirroring spektrafilm.utils.fast_interp_lut.

static inline float mitchell_weight(float t) {
    const float B = 1.0f / 3.0f;
    const float C = 1.0f / 3.0f;
    float x = fabs(t);
    if (x < 1.0f) {
        return ((12.0f - 9.0f * B - 6.0f * C) * x * x * x
                + (-18.0f + 12.0f * B + 6.0f * C) * x * x
                + (6.0f - 2.0f * B)) / 6.0f;
    }
    if (x < 2.0f) {
        return ((-B - 6.0f * C) * x * x * x
                + (6.0f * B + 30.0f * C) * x * x
                + (-12.0f * B - 48.0f * C) * x
                + (8.0f * B + 24.0f * C)) / 6.0f;
    }
    return 0.0f;
}

// Whole-sample symmetric reflection used by the cubic LUT taps.
static inline int lut_safe_index(int index, int size) {
    if (index < 0) {
        return -index;
    }
    if (index >= size) {
        return 2 * (size - 1) - index;
    }
    return index;
}

// Clamp a coordinate to [0, size - 1] and split it into a cell index in
// [0, size - 2] and a fraction in [0, 1].
static inline void lut_cell(float coordinate, int size, thread int &base, thread float &fraction) {
    float upper = float(size - 1);
    if (!(coordinate > 0.0f)) {
        coordinate = 0.0f;
    }
    if (coordinate >= upper) {
        base = size - 2;
        fraction = 1.0f;
        return;
    }
    base = int(floor(coordinate));
    fraction = coordinate - float(base);
}

static inline float3 lut2d_cubic(const device float *lut, int size, float x, float y) {
    int x_base, y_base;
    float x_frac, y_frac;
    lut_cell(x, size, x_base, x_frac);
    lut_cell(y, size, y_base, y_frac);

    float wx[4];
    float wy[4];
    for (int i = 0; i < 4; ++i) {
        wx[i] = mitchell_weight(x_frac + 1.0f - float(i));
        wy[i] = mitchell_weight(y_frac + 1.0f - float(i));
    }

    float3 sum = float3(0.0f);
    float weight_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int xi = lut_safe_index(x_base - 1 + i, size);
        for (int j = 0; j < 4; ++j) {
            int yj = lut_safe_index(y_base - 1 + j, size);
            float weight = wx[i] * wy[j];
            weight_sum += weight;
            sum += weight * load3(lut, uint(xi * size + yj) * 3u);
        }
    }
    if (weight_sum != 0.0f) {
        sum /= weight_sum;
    }
    return sum;
}

struct UpsampleParams {
    uint width;
    uint height;
    float rgb_to_xyz[9];
    float scale;
    uint lut_size;
};

// RGB -> film raw exposure through the hanatos2025 chromaticity LUT, which
// already holds the spectra integrated against the film sensitivities.
kernel void rgb_to_raw_hanatos(constant UpsampleParams &p [[buffer(0)]],
                               const device float *rgb [[buffer(1)]],
                               const device float *lut [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 xyz = MAT3_MUL(p.rgb_to_xyz, load3(rgb, o));
    float brightness = (xyz.x + xyz.y) + xyz.z;
    float2 xy = clamp(xyz.xy / max(brightness, 1e-10f), float2(0.0f), float2(1.0f));

    // triangular chromaticity coordinates -> square LUT coordinates
    float qy = clamp(xy.y / max(1.0f - xy.x, 1e-10f), 0.0f, 1.0f);
    float qx = clamp((1.0f - xy.x) * (1.0f - xy.x), 0.0f, 1.0f);

    float lut_scale = float(p.lut_size - 1u);
    float3 raw = lut2d_cubic(lut, int(p.lut_size), qx * lut_scale, qy * lut_scale);
    store3(out, o, raw * brightness * p.scale);
}

static inline float hermite_value(float y0, float y1, float m0, float m1, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    float h10 = t3 - 2.0f * t2 + t;
    float h01 = -2.0f * t3 + 3.0f * t2;
    float h11 = t3 - t2;
    return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;
}

static inline float linear_mix(float v0, float v1, float t) {
    return v0 + t * (v1 - v0);
}

static inline float bilinear_mix(float v00, float v10, float v01, float v11, float tx, float ty) {
    return linear_mix(linear_mix(v00, v10, tx), linear_mix(v01, v11, tx), ty);
}

struct Lut3DParams {
    uint width;
    uint height;
    uint size;
    float data_min[3];
    float data_scale[3];
};

// Monotone (PCHIP style) interpolation of a 3D LUT with precomputed slopes.
kernel void lut3d_pchip(constant Lut3DParams &p [[buffer(0)]],
                        const device float *image [[buffer(1)]],
                        const device float *lut [[buffer(2)]],
                        const device float *slope_x [[buffer(3)]],
                        const device float *slope_y [[buffer(4)]],
                        const device float *slope_z [[buffer(5)]],
                        const device float *cell_min [[buffer(6)]],
                        const device float *cell_max [[buffer(7)]],
                        device float *out [[buffer(8)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    int size = int(p.size);
    if (size < 2) {
        store3(out, o, load3(lut, 0u));
        return;
    }
    float3 coordinate = (load3(image, o) - VEC3(p.data_min)) * VEC3(p.data_scale) * float(size - 1);

    int i, j, k;
    float tr, tg, tb;
    lut_cell(coordinate.x, size, i, tr);
    lut_cell(coordinate.y, size, j, tg);
    lut_cell(coordinate.z, size, k, tb);

    uint n = p.size;
    uint i0 = uint(i) * n * n;
    uint i1 = uint(i + 1) * n * n;
    uint j0 = uint(j) * n;
    uint j1 = uint(j + 1) * n;
    uint k0 = uint(k);
    uint k1 = uint(k + 1);
    uint c000 = (i0 + j0 + k0) * 3u;
    uint c100 = (i1 + j0 + k0) * 3u;
    uint c010 = (i0 + j1 + k0) * 3u;
    uint c110 = (i1 + j1 + k0) * 3u;
    uint c001 = (i0 + j0 + k1) * 3u;
    uint c101 = (i1 + j0 + k1) * 3u;
    uint c011 = (i0 + j1 + k1) * 3u;
    uint c111 = (i1 + j1 + k1) * 3u;
    uint m = n - 1u;
    uint cell = ((uint(i) * m + uint(j)) * m + uint(k)) * 3u;

    float3 result;
    for (uint c = 0u; c < 3u; ++c) {
        float v000 = hermite_value(lut[c000 + c], lut[c100 + c], slope_x[c000 + c], slope_x[c100 + c], tr);
        float v010 = hermite_value(lut[c010 + c], lut[c110 + c], slope_x[c010 + c], slope_x[c110 + c], tr);
        float v001 = hermite_value(lut[c001 + c], lut[c101 + c], slope_x[c001 + c], slope_x[c101 + c], tr);
        float v011 = hermite_value(lut[c011 + c], lut[c111 + c], slope_x[c011 + c], slope_x[c111 + c], tr);

        float sy00 = linear_mix(slope_y[c000 + c], slope_y[c100 + c], tr);
        float sy10 = linear_mix(slope_y[c010 + c], slope_y[c110 + c], tr);
        float sy01 = linear_mix(slope_y[c001 + c], slope_y[c101 + c], tr);
        float sy11 = linear_mix(slope_y[c011 + c], slope_y[c111 + c], tr);

        float vz0 = hermite_value(v000, v010, sy00, sy10, tg);
        float vz1 = hermite_value(v001, v011, sy01, sy11, tg);

        float sz0 = bilinear_mix(slope_z[c000 + c], slope_z[c100 + c], slope_z[c010 + c], slope_z[c110 + c], tr, tg);
        float sz1 = bilinear_mix(slope_z[c001 + c], slope_z[c101 + c], slope_z[c011 + c], slope_z[c111 + c], tr, tg);

        float value = hermite_value(vz0, vz1, sz0, sz1, tb);
        result[c] = clamp(value, cell_min[cell + c], cell_max[cell + c]);
    }
    store3(out, o, result);
}
