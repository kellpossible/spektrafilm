// Cubic spline upscaling matching scipy.ndimage.zoom(order=3, mode='mirror',
// grid_mode=True), which is what skimage.transform.rescale(order=3) computes.
//
// A cubic spline that passes through the pixels is not a weighted sum of the
// pixels themselves but of spline coefficients, obtained from the pixels with
// a recursive filter along each axis (spline_prefilter_pass). The zoom then
// weighs the 4 x 4 coefficients around each output position (spline_zoom).

struct PrefilterParams {
    uint width;
    uint height;
    uint vertical;
};

// The pole of the cubic spline filter, sqrt(3) - 2, and its gain (1 - z)(1 - 1/z).
#define SPLINE_POLE (-0.2679491924311227f)
#define SPLINE_GAIN 6.0f
// SPLINE_POLE to this power is below single precision next to 1.
#define SPLINE_HORIZON 40

// Filter one line of `count` samples, `stride` floats apart, for the three channels.
// The line is extended by mirroring about its end samples (d c b | a b c d | c b a).
static inline void spline_filter_line(const device float *src, device float *dst,
                                      uint start, uint stride, int count) {
    const float z = SPLINE_POLE;
    for (uint channel = 0u; channel < 3u; ++channel) {
        uint first = start + channel;
        for (int i = 0; i < count; ++i) {
            uint o = first + uint(i) * stride;
            dst[o] = src[o] * SPLINE_GAIN;
        }
        uint last = first + uint(count - 1) * stride;

        // Start of the causal pass: the sum over the mirrored samples before the line.
        float sum = dst[first];
        if (count - 1 > SPLINE_HORIZON) {
            float z_i = z;
            for (int i = 1; i <= SPLINE_HORIZON; ++i) {
                sum += z_i * dst[first + uint(i) * stride];
                z_i *= z;
            }
        } else {
            // A short line is mirrored back and forth within the reach of the filter.
            float z_end = 1.0f;
            for (int i = 0; i < count - 1; ++i) {
                z_end *= z;
            }
            sum += z_end * dst[last];
            float z_i = z;
            for (int i = 1; i < count - 1; ++i) {
                sum += z_i * (dst[first + uint(i) * stride] + z_end * dst[first + uint(count - 1 - i) * stride]);
                z_i *= z;
            }
            sum /= 1.0f - z_end * z_end;
        }
        dst[first] = sum;
        for (int i = 1; i < count; ++i) {
            uint o = first + uint(i) * stride;
            dst[o] += z * dst[o - stride];
        }

        dst[last] = (z * dst[last - stride] + dst[last]) * z / (z * z - 1.0f);
        for (int i = count - 2; i >= 0; --i) {
            uint o = first + uint(i) * stride;
            dst[o] = z * (dst[o + stride] - dst[o]);
        }
    }
}

// One pass of the prefilter along a single axis. Each thread filters a whole
// line: run it over a 1 x height grid for the rows, or width x 1 for the columns.
// `src` and `dst` may be the same buffer.
kernel void spline_prefilter_pass(constant PrefilterParams &p [[buffer(0)]],
                                  const device float *src [[buffer(1)]],
                                  device float *dst [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (p.vertical != 0u) {
        if (gid.x >= p.width || gid.y != 0u) return;
        spline_filter_line(src, dst, gid.x * 3u, p.width * 3u, int(p.height));
    } else {
        if (gid.y >= p.height || gid.x != 0u) return;
        spline_filter_line(src, dst, gid.y * p.width * 3u, 3u, int(p.width));
    }
}

struct ZoomParams {
    uint width;
    uint height;
    uint source_width;
    uint source_height;
    float clip_min;
    float clip_max;
};

// Index of the coefficient left of an output sample and the weights of the four
// coefficients around it. The position, (index + 0.5) * source / size - 0.5, is
// split into its whole and fractional parts with integers to keep it exact.
static inline int spline_taps(uint index, uint size, uint source_size, thread float4 &weights) {
    int numerator = int((2u * index + 1u) * source_size) - int(size);
    int denominator = int(2u * size);
    int whole = numerator >= 0 ? numerator / denominator : -((denominator - 1 - numerator) / denominator);
    float t = float(numerator - whole * denominator) / float(denominator);
    float t2 = t * t;
    float t3 = t2 * t;
    float u = 1.0f - t;
    weights = float4(u * u * u,
                     3.0f * t3 - 6.0f * t2 + 4.0f,
                     -3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f,
                     t3) / 6.0f;
    return whole - 1;
}

kernel void spline_zoom(constant ZoomParams &p [[buffer(0)]],
                        const device float *coefficients [[buffer(1)]],
                        device float *dst [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    float4 weights_x;
    float4 weights_y;
    int first_x = spline_taps(gid.x, p.width, p.source_width, weights_x);
    int first_y = spline_taps(gid.y, p.height, p.source_height, weights_y);

    uint columns[4];
    for (int i = 0; i < 4; ++i) {
        columns[i] = uint(mirror_index(first_x + i, int(p.source_width))) * 3u;
    }
    float3 sum = float3(0.0f);
    for (int j = 0; j < 4; ++j) {
        uint row = uint(mirror_index(first_y + j, int(p.source_height))) * p.source_width * 3u;
        float3 line = float3(0.0f);
        for (int i = 0; i < 4; ++i) {
            line += weights_x[i] * load3(coefficients, row + columns[i]);
        }
        sum += weights_y[j] * line;
    }
    // skimage clips to the range of the input: a spline overshoots at edges.
    store3(dst, pixel_offset(gid, p.width), clamp(sum, float3(p.clip_min), float3(p.clip_max)));
}
