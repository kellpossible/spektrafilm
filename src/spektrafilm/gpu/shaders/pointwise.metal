// Per-pixel colour and tone kernels.

struct AffineParams {
    uint width;
    uint height;
    float a[3];
    float b[3];
    float c[3];
    float d[3];
};

// out = (a * x + b * y) * c + d
kernel void affine_combine(constant AffineParams &p [[buffer(0)]],
                           const device float *x [[buffer(1)]],
                           const device float *y [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = (VEC3(p.a) * load3(x, o) + VEC3(p.b) * load3(y, o)) * VEC3(p.c) + VEC3(p.d);
    store3(out, o, value);
}

// out = x * y
kernel void multiply(constant AffineParams &p [[buffer(0)]],
                     const device float *x [[buffer(1)]],
                     const device float *y [[buffer(2)]],
                     device float *out [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    store3(out, o, load3(x, o) * load3(y, o));
}

struct ScaleParams {
    uint width;
    uint height;
    float scale[3];
    uint exp10_input;
};

// out = log10(max(v * scale, 0) + 1e-10) with v = 10**x when exp10_input is set
kernel void scaled_log10(constant ScaleParams &p [[buffer(0)]],
                         const device float *x [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = load3(x, o);
    if (p.exp10_input != 0u) {
        value = exp10(value);
    }
    store3(out, o, floored_log10(value * VEC3(p.scale)));
}

// out = 10**x * scale
kernel void scaled_exp10(constant ScaleParams &p [[buffer(0)]],
                         const device float *x [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    store3(out, o, exp10(load3(x, o)) * VEC3(p.scale));
}

struct MatrixParams {
    uint width;
    uint height;
    float first[9];
    float second[9];
    float scale[3];
    uint clip_between;
};

// out = second * f(first * x) * scale, with f = max(., 0) when clip_between is set
kernel void matrix_transform(constant MatrixParams &p [[buffer(0)]],
                             const device float *x [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = load3(x, o);
    float3 mid = MAT3_MUL(p.first, value);
    if (p.clip_between != 0u) {
        mid = max(mid, float3(0.0f));
    }
    store3(out, o, MAT3_MUL(p.second, mid) * VEC3(p.scale));
}

struct InterpParams {
    uint width;
    uint height;
    uint count;
    uint subtract;
};

// Per-channel density curve lookup: out_c = interp(x_c - sub_c, axis[:, c], values[:, c])
kernel void interp_curves(constant InterpParams &p [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          const device float *sub [[buffer(2)]],
                          const device float *axis [[buffer(3)]],
                          const device float *values [[buffer(4)]],
                          const device float *inv_dx [[buffer(5)]],
                          device float *out [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = load3(x, o);
    if (p.subtract != 0u) {
        value -= load3(sub, o);
    }
    float3 result;
    for (uint c = 0u; c < 3u; ++c) {
        result[c] = interp_table(value[c], axis, 3u, c, values, 3u, c, inv_dx, p.count);
    }
    store3(out, o, result);
}

struct CouplersParams {
    uint width;
    uint height;
    float matrix[9];
    float density_max[3];
    float high_exposure_shift;
    uint positive;
};

// Log exposure correction released by DIR couplers, before spatial diffusion.
kernel void couplers_correction(constant CouplersParams &p [[buffer(0)]],
                                const device float *density [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 silver = load3(density, o);
    if (p.positive != 0u) {
        silver = VEC3(p.density_max) - silver;
    }
    silver += p.high_exposure_shift * silver * silver;
    // correction_m = sum_k silver_k * matrix[k][m]
    float3 correction = float3(
        silver.x * p.matrix[0] + silver.y * p.matrix[3] + silver.z * p.matrix[6],
        silver.x * p.matrix[1] + silver.y * p.matrix[4] + silver.z * p.matrix[7],
        silver.x * p.matrix[2] + silver.y * p.matrix[5] + silver.z * p.matrix[8]);
    store3(out, o, correction);
}

struct SpectralParams {
    uint width;
    uint height;
    uint count;
    float scale[3];
    float offset[3];
};

// Light transmitted through a dye stack, integrated against three spectral
// weights: out = log10(max(sum_l 10**-(base_l + cmy . dye_l) * w_l * scale + offset, 0) + 1e-10)
kernel void spectral_transmission(constant SpectralParams &p [[buffer(0)]],
                                  const device float *cmy [[buffer(1)]],
                                  const device float *channel_density [[buffer(2)]],
                                  const device float *base_density [[buffer(3)]],
                                  const device float *weights [[buffer(4)]],
                                  device float *out [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 density = load3(cmy, o);
    float3 sum = float3(0.0f);
    for (uint l = 0u; l < p.count; ++l) {
        uint t = l * 3u;
        float spectral_density = base_density[l] + dot(density, load3(channel_density, t));
        sum += exp10(-spectral_density) * load3(weights, t);
    }
    store3(out, o, floored_log10(sum * VEC3(p.scale) + VEC3(p.offset)));
}

struct ScanParams {
    uint width;
    uint height;
    float xyz_to_rgb[9];
    float glare_xyz[3];
    float correction_slope;
    float correction_offset;
    uint correction_active;
    uint glare_active;
};

// log10 XYZ -> linear RGB with black/white point correction and viewing glare.
kernel void scan_xyz_to_rgb(constant ScanParams &p [[buffer(0)]],
                            const device float *log_xyz [[buffer(1)]],
                            const device float *glare [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 xyz = exp10(load3(log_xyz, o));
    if (p.correction_active != 0u) {
        float y = xyz.y;
        float corrected = clamp(p.correction_slope * y + p.correction_offset, 0.0f, 1.0f);
        xyz *= corrected / (y + 1e-10f);
    }
    if (p.glare_active != 0u) {
        xyz += glare[o] * VEC3(p.glare_xyz);
    }
    store3(out, o, MAT3_MUL(p.xyz_to_rgb, xyz));
}

struct EncodeParams {
    uint width;
    uint height;
    float matrix[9];
    uint transfer;  // 0 = linear, 1 = sRGB
    uint clip;
};

// Output encoding: matrix, colour component transfer function, clip to [0, 1].
kernel void encode_output(constant EncodeParams &p [[buffer(0)]],
                          const device float *rgb [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = MAT3_MUL(p.matrix, load3(rgb, o));
    if (p.transfer == 1u) {
        float3 low = value * 12.92f;
        float3 high = 1.055f * pow(max(value, float3(0.0031308f)), float3(1.0f / 2.4f)) - 0.055f;
        value = select(high, low, value <= float3(0.0031308f));
    }
    if (p.clip != 0u) {
        value = clamp(value, float3(0.0f), float3(1.0f));
    }
    store3(out, o, value);
}

struct SumParams {
    uint width;
    uint height;
    uint channel;
    float scale;
    float offset;
};

// dst[channel] = (src.x + src.y + src.z) * scale + offset, other channels untouched.
kernel void sum_into_channel(constant SumParams &p [[buffer(0)]],
                             const device float *src [[buffer(1)]],
                             device float *dst [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = load3(src, o);
    dst[o + p.channel] = ((value.x + value.y) + value.z) * p.scale + p.offset;
}
