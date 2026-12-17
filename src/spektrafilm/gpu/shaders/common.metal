// Shared helpers for the spektrafilm Metal compute kernels.
//
// Images are H x W x 3 float32 buffers in row-major order, the same memory
// layout as a C-contiguous numpy array, so they can be shared without copies.
// Every kernel takes its parameters as a struct made only of 4-byte scalars
// and float arrays, which keeps the layout identical to struct.pack in Python.

#include <metal_stdlib>
using namespace metal;

#define VEC3(a) float3((a)[0], (a)[1], (a)[2])
#define MAT3_MUL(m, v) float3( \
    (m)[0] * (v).x + (m)[1] * (v).y + (m)[2] * (v).z, \
    (m)[3] * (v).x + (m)[4] * (v).y + (m)[5] * (v).z, \
    (m)[6] * (v).x + (m)[7] * (v).y + (m)[8] * (v).z)

static inline bool outside_grid(uint2 gid, uint width, uint height) {
    return gid.x >= width || gid.y >= height;
}

static inline uint pixel_offset(uint2 gid, uint width) {
    return (gid.y * width + gid.x) * 3u;
}

static inline float3 load3(const device float *image, uint offset) {
    return float3(image[offset], image[offset + 1u], image[offset + 2u]);
}

static inline void store3(device float *image, uint offset, float3 value) {
    image[offset] = value.x;
    image[offset + 1u] = value.y;
    image[offset + 2u] = value.z;
}

// np.fmax(value, 0): negative values and NaN both become zero.
static inline float3 positive_part(float3 value) {
    return select(float3(0.0f), value, value > float3(0.0f));
}

// np.log10(np.fmax(value, 0) + 1e-10)
static inline float3 floored_log10(float3 value) {
    return log10(positive_part(value) + 1e-10f);
}

// 1-D linear interpolation with the semantics of spektrafilm.utils.fast_interp:
// values outside the axis return the end points, repeated axis values resolve
// to the right-most sample. Tables are addressed as table[index * stride + offset].
static inline float interp_table(float x,
                                 const device float *axis, uint axis_stride, uint axis_offset,
                                 const device float *values, uint values_stride, uint values_offset,
                                 const device float *inv_dx, uint count) {
    if (!(x > axis[axis_offset])) {
        return values[values_offset];
    }
    uint last = count - 1u;
    if (x >= axis[last * axis_stride + axis_offset]) {
        return values[last * values_stride + values_offset];
    }
    uint lo = 0u;
    uint hi = count;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (axis[mid * axis_stride + axis_offset] <= x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    uint low = lo - 1u;
    float t = (x - axis[low * axis_stride + axis_offset]) * inv_dx[low * axis_stride + axis_offset];
    float y0 = values[low * values_stride + values_offset];
    float y1 = values[(low + 1u) * values_stride + values_offset];
    return y0 + t * (y1 - y0);
}
