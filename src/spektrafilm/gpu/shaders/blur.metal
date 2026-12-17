// Separable Gaussian blur matching scipy.ndimage.gaussian_filter(mode='reflect').

struct BlurParams {
    uint width;
    uint height;
    uint radius;
    uint vertical;
};

// Half-sample symmetric reflection (d c b a | a b c d | d c b a), valid for any offset.
static inline int reflect_index(int index, int size) {
    if (index >= 0 && index < size) {
        return index;
    }
    int period = 2 * size;
    int m = index % period;
    if (m < 0) {
        m += period;
    }
    return m < size ? m : period - 1 - m;
}

// One pass of the blur along a single axis. `weights` holds the centre and one
// side of the symmetric kernel for each channel, as (radius + 1) x 3 floats;
// channels with a shorter kernel are padded with zeros.
kernel void gaussian_blur_pass(constant BlurParams &p [[buffer(0)]],
                               const device float *src [[buffer(1)]],
                               const device float *weights [[buffer(2)]],
                               device float *dst [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 sum = load3(weights, 0u) * load3(src, o);
    int radius = int(p.radius);
    if (p.vertical != 0u) {
        int size = int(p.height);
        int position = int(gid.y);
        uint column = gid.x * 3u;
        uint stride = p.width * 3u;
        for (int t = 1; t <= radius; ++t) {
            uint before = uint(reflect_index(position - t, size)) * stride + column;
            uint after = uint(reflect_index(position + t, size)) * stride + column;
            sum += load3(weights, uint(t) * 3u) * (load3(src, before) + load3(src, after));
        }
    } else {
        int size = int(p.width);
        int position = int(gid.x);
        uint row = gid.y * p.width * 3u;
        for (int t = 1; t <= radius; ++t) {
            uint before = row + uint(reflect_index(position - t, size)) * 3u;
            uint after = row + uint(reflect_index(position + t, size)) * 3u;
            sum += load3(weights, uint(t) * 3u) * (load3(src, before) + load3(src, after));
        }
    }
    store3(dst, o, sum);
}

struct SampleParams {
    uint width;
    uint height;
    uint source_width;
    uint source_height;
    uint radius_x;
    uint radius_y;
};

// Whole-sample symmetric reflection (d c b | a b c d | c b a), scipy's 'mirror'.
static inline int mirror_index(int index, int size) {
    if (size == 1) {
        return 0;
    }
    int period = 2 * (size - 1);
    int m = abs(index) % period;
    return m < size ? m : period - m;
}

// Gaussian-filtered source evaluated only at the pixels rows[y], columns[x]:
// an anti-aliased downsample without filtering the whole image.
kernel void gaussian_sample(constant SampleParams &p [[buffer(0)]],
                            const device float *src [[buffer(1)]],
                            const device uint *rows [[buffer(2)]],
                            const device uint *columns [[buffer(3)]],
                            const device float *weights_y [[buffer(4)]],
                            const device float *weights_x [[buffer(5)]],
                            device float *dst [[buffer(6)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    int row = int(rows[gid.y]);
    int column = int(columns[gid.x]);
    int radius_x = int(p.radius_x);
    int radius_y = int(p.radius_y);
    int source_width = int(p.source_width);
    int source_height = int(p.source_height);
    float3 sum = float3(0.0f);
    for (int i = -radius_y; i <= radius_y; ++i) {
        uint line = uint(mirror_index(row + i, source_height)) * p.source_width;
        float3 line_sum = float3(0.0f);
        for (int j = -radius_x; j <= radius_x; ++j) {
            uint x = uint(mirror_index(column + j, source_width));
            line_sum += weights_x[abs(j)] * load3(src, (line + x) * 3u);
        }
        sum += weights_y[abs(i)] * line_sum;
    }
    store3(dst, pixel_offset(gid, p.width), sum);
}
