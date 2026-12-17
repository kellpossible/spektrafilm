// Random number generation and the stochastic film effects (grain, glare).
//
// Every pixel gets its own PCG stream whose state and increment are hashed
// from the pixel index, a per-use stream id and the run seed, so results are
// reproducible for a given seed and independent of how the GPU schedules work.

struct Rng {
    uint state;
    uint increment;
};

static inline uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

static inline uint rng_next(thread Rng &rng) {
    uint state = rng.state;
    rng.state = state * 747796405u + rng.increment;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline Rng rng_seed(uint pixel, uint stream, uint seed) {
    uint key_state = hash_u32(seed ^ (stream * 0x9e3779b9u + 0x7f4a7c15u));
    uint key_increment = hash_u32(key_state + 0x632be5abu);
    Rng rng;
    rng.state = hash_u32(pixel ^ key_state);
    rng.increment = (hash_u32(pixel + key_increment) << 1u) | 1u;
    rng_next(rng);
    return rng;
}

// Uniform in the open interval (0, 1).
static inline float rng_uniform(thread Rng &rng) {
    return (float(rng_next(rng) >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

static inline float rng_normal(thread Rng &rng) {
    float u1 = rng_uniform(rng);
    float u2 = rng_uniform(rng);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530717958647692f * u2);
}

// Poisson variate, following spektrafilm.utils.fast_stats.fast_poisson:
// Knuth's method for small rates, a rounded normal approximation otherwise.
static inline float sample_poisson(float rate, thread Rng &rng) {
    if (!(rate > 0.0f)) {
        return 0.0f;
    }
    if (rate < 30.0f) {
        float limit = exp(-rate);
        float product = 1.0f;
        int count = 0;
        while (product > limit && count < 1000) {
            count += 1;
            product *= rng_uniform(rng);
        }
        return float(count - 1);
    }
    return max(rint(rate + sqrt(rate) * rng_normal(rng)), 0.0f);
}

// Binomial variate, following spektrafilm.utils.fast_stats.fast_binomial:
// direct simulation for few trials, a rounded normal approximation for large
// variance and inversion otherwise. Inversion runs on the smaller of p and
// 1 - p so that (1 - p)**n cannot underflow in single precision.
static inline float sample_binomial(float trials, float probability, thread Rng &rng) {
    if (!(probability > 0.0f)) {
        return 0.0f;
    }
    if (probability >= 1.0f) {
        return trials;
    }
    if (trials < 25.0f) {
        int n = int(trials);
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (rng_uniform(rng) < probability) {
                count += 1;
            }
        }
        return float(count);
    }
    float mean = trials * probability;
    float variance = mean * (1.0f - probability);
    if (variance > 10.0f) {
        return clamp(rint(mean + sqrt(variance) * rng_normal(rng)), 0.0f, trials);
    }
    bool flipped = probability > 0.5f;
    float q = flipped ? 1.0f - probability : probability;
    float u = rng_uniform(rng);
    float term = pow(1.0f - q, trials);
    float ratio = q / (1.0f - q);
    float cumulative = 0.0f;
    float k = 0.0f;
    while (cumulative < u && k <= trials && k < 4096.0f) {
        cumulative += term;
        if (k < trials) {
            term *= ((trials - k) / (k + 1.0f)) * ratio;
        }
        k += 1.0f;
    }
    float successes = max(k - 1.0f, 0.0f);
    return flipped ? trials - successes : successes;
}

// Developed density of one emulsion layer as a sum of discrete silver halide
// particles (spektrafilm.model.grain.layer_particle_model).
static inline float particle_density(float density, float density_max, float particles,
                                     float uniformity, thread Rng &rng) {
    float probability = clamp(density / density_max, 1e-6f, 1.0f - 1e-6f);
    float particle_optical_density = density_max / particles;
    float saturation = 1.0f - probability * uniformity * (1.0f - 1e-6f);
    float seeds = sample_poisson(particles / saturation, rng);
    float developed = sample_binomial(seeds, probability, rng);
    return developed * particle_optical_density * saturation;
}

struct LognormalParams {
    uint width;
    uint height;
    float mu[3];
    float sigma[3];
    uint channels;
    uint seed;
    uint stream;
};

// Lognormal noise exp(mu + sigma * z); channels beyond `channels` are zero.
kernel void lognormal_noise(constant LognormalParams &p [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    Rng rng = rng_seed(gid.y * p.width + gid.x, p.stream, p.seed);
    float3 value = float3(0.0f);
    for (uint c = 0u; c < min(p.channels, 3u); ++c) {
        if (p.sigma[c] < 1e-6f) {
            value[c] = exp(p.mu[c]);
        } else {
            value[c] = exp(p.mu[c] + p.sigma[c] * rng_normal(rng));
        }
    }
    store3(out, o, value);
}

struct GrainLayersParams {
    uint width;
    uint height;
    uint count;
    uint channel;
    float sign;
    float density_min[3];
    float density_max[3];
    float particles[3];
    float uniformity;
    uint seed;
};

// Grain of the three sub-layers of one colour channel. The channel density is
// split over the sub-layers with their density curves, then each sub-layer is
// developed as discrete particles. out holds one sub-layer per channel.
kernel void grain_sublayers(constant GrainLayersParams &p [[buffer(0)]],
                            const device float *density [[buffer(1)]],
                            const device float *axis [[buffer(2)]],
                            const device float *values [[buffer(3)]],
                            const device float *inv_dx [[buffer(4)]],
                            device float *out [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float x = density[o + p.channel] * p.sign;
    float3 result;
    for (uint layer = 0u; layer < 3u; ++layer) {
        Rng rng = rng_seed(gid.y * p.width + gid.x, 16u + p.channel * 4u + layer, p.seed);
        float layer_density = interp_table(x, axis, 1u, 0u, values, 3u, layer, inv_dx, p.count)
                              + p.density_min[layer];
        result[layer] = particle_density(layer_density, p.density_max[layer], p.particles[layer],
                                         p.uniformity, rng);
    }
    store3(out, o, result);
}

struct GrainSimpleParams {
    uint width;
    uint height;
    float density_min[3];
    float density_max[3];
    float particles[3];
    float uniformity[3];
    uint sub_layers;
    uint seed;
};

// Single-layer grain model: each channel is the mean of `sub_layers`
// independent particle layers.
kernel void grain_simple(constant GrainSimpleParams &p [[buffer(0)]],
                         const device float *density [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (outside_grid(gid, p.width, p.height)) return;
    uint o = pixel_offset(gid, p.width);
    float3 value = load3(density, o) + VEC3(p.density_min);
    float3 result;
    for (uint c = 0u; c < 3u; ++c) {
        Rng rng = rng_seed(gid.y * p.width + gid.x, 64u + c, p.seed);
        float sum = 0.0f;
        for (uint layer = 0u; layer < p.sub_layers; ++layer) {
            sum += particle_density(value[c], p.density_max[c], p.particles[c], p.uniformity[c], rng);
        }
        result[c] = sum / float(p.sub_layers) - p.density_min[c];
    }
    store3(out, o, result);
}
