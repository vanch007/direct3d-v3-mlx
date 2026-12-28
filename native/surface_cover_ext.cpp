// Native macOS C++20 multithreaded port of Direct3D-V3 third_party/texture_voxelization.
// Exact double-precision Sutherland-Hodgman conservative triangle-voxel cover (1:1 with CUDA kernel).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

constexpr int kTriangleBits = 31;

struct P {
    double x, y, z;
};

static inline int clip_poly(const P* src, int count, P* dst, int axis, double bound, bool lower) {
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const P& a = src[(i + count - 1) % count];
        const P& b = src[i];
        double da = (axis == 0 ? a.x : a.y) - bound;
        double db = (axis == 0 ? b.x : b.y) - bound;
        bool ai = lower ? da >= 0.0 : da <= 0.0;
        bool bi = lower ? db >= 0.0 : db <= 0.0;
        if (ai != bi) {
            double t = da / (da - db);
            dst[n++] = {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
        }
        if (bi) dst[n++] = b;
    }
    return n;
}

static inline int clamp_cell(double v, int r) {
    int c = static_cast<int>(std::floor(v));
    if (c < 0) return 0;
    if (c >= r) return r - 1;
    return c;
}

template <bool Emit>
static void run_range(
    const float* triangles,
    int64_t begin,
    int64_t end,
    int r,
    int64_t* counts,
    const int64_t* offsets,
    int64_t* out
) {
    for (int64_t tid = begin; tid < end; ++tid) {
        const float* v = triangles + tid * 9;
        double n[3];
        for (int d = 0; d < 3; ++d) {
            int i = (d + 1) % 3;
            int j = (d + 2) % 3;
            n[d] = static_cast<double>(v[3 + i] - v[i]) * (v[6 + j] - v[j]) -
                   static_cast<double>(v[3 + j] - v[j]) * (v[6 + i] - v[i]);
        }
        int z = 0;
        for (int d = 1; d < 3; ++d) {
            if (std::fabs(n[d]) > std::fabs(n[z])) z = d;
        }
        if (n[z] == 0.0) {
            if constexpr (!Emit) counts[tid] = 0;
            continue;
        }
        int x = (z + 1) % 3;
        int y = (z + 2) % 3;
        P tri[3];
        for (int i = 0; i < 3; ++i) {
            tri[i] = {
                static_cast<double>(v[3 * i + x]) * r,
                static_cast<double>(v[3 * i + y]) * r,
                static_cast<double>(v[3 * i + z]) * r,
            };
        }
        int x0 = clamp_cell(std::min({tri[0].x, tri[1].x, tri[2].x}), r);
        int x1 = clamp_cell(std::max({tri[0].x, tri[1].x, tri[2].x}), r);
        int y0 = clamp_cell(std::min({tri[0].y, tri[1].y, tri[2].y}), r);
        int y1 = clamp_cell(std::max({tri[0].y, tri[1].y, tri[2].y}), r);

        int64_t used = 0;
        int64_t base_off = Emit ? offsets[tid] : 0;
        int64_t r64 = static_cast<int64_t>(r);
        P a[12], b[12];
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int m = clip_poly(tri, 3, a, 0, static_cast<double>(ix), true);
                m = clip_poly(a, m, b, 0, static_cast<double>(ix + 1), false);
                m = clip_poly(b, m, a, 1, static_cast<double>(iy), true);
                m = clip_poly(a, m, b, 1, static_cast<double>(iy + 1), false);
                if (!m) continue;
                double low = b[0].z;
                double high = low;
                for (int j = 1; j < m; ++j) {
                    if (b[j].z < low) low = b[j].z;
                    if (b[j].z > high) high = b[j].z;
                }
                int start = clamp_cell(low, r);
                int finish = clamp_cell(high, r);
                if constexpr (Emit) {
                    for (int iz = start; iz <= finish; ++iz) {
                        int p[3];
                        p[x] = ix;
                        p[y] = iy;
                        p[z] = iz;
                        int64_t key = (static_cast<int64_t>(p[0]) * r64 + p[1]) * r64 + p[2];
                        out[base_off + used++] = (key << kTriangleBits) | tid;
                    }
                } else {
                    used += static_cast<int64_t>(finish - start + 1);
                }
            }
        }
        if constexpr (!Emit) counts[tid] = used;
    }
}

}  // namespace

extern "C" {

int32_t surface_cover_triangle_bits() {
    return kTriangleBits;
}

int32_t surface_cover_count(const float* triangles, int64_t num_tris, int32_t resolution, int64_t* counts_out) {
    if (resolution != 256 && resolution != 512 && resolution != 1024 && resolution != 1536) return -1;
    if (num_tris < 0 || num_tris >= (1LL << kTriangleBits)) return -2;
    if (num_tris == 0) return 0;

    unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
    if (num_tris < 4096 || hw <= 1) {
        run_range<false>(triangles, 0, num_tris, resolution, counts_out, nullptr, nullptr);
        return 0;
    }
    std::vector<std::thread> threads;
    int64_t chunk = (num_tris + static_cast<int64_t>(hw) - 1) / static_cast<int64_t>(hw);
    for (unsigned int t = 0; t < hw; ++t) {
        int64_t b = static_cast<int64_t>(t) * chunk;
        int64_t e = std::min(num_tris, b + chunk);
        if (b < e) threads.emplace_back(run_range<false>, triangles, b, e, resolution, counts_out, nullptr, nullptr);
    }
    for (auto& th : threads) th.join();
    return 0;
}

int32_t surface_cover_emit(
    const float* triangles,
    int64_t num_tris,
    int32_t resolution,
    const int64_t* offsets,
    int64_t* pairs_out
) {
    if (resolution != 256 && resolution != 512 && resolution != 1024 && resolution != 1536) return -1;
    if (num_tris < 0 || num_tris >= (1LL << kTriangleBits)) return -2;
    if (num_tris == 0) return 0;

    unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
    if (num_tris < 4096 || hw <= 1) {
        run_range<true>(triangles, 0, num_tris, resolution, nullptr, offsets, pairs_out);
        return 0;
    }
    std::vector<std::thread> threads;
    int64_t chunk = (num_tris + static_cast<int64_t>(hw) - 1) / static_cast<int64_t>(hw);
    for (unsigned int t = 0; t < hw; ++t) {
        int64_t b = static_cast<int64_t>(t) * chunk;
        int64_t e = std::min(num_tris, b + chunk);
        if (b < e) threads.emplace_back(run_range<true>, triangles, b, e, resolution, nullptr, offsets, pairs_out);
    }
    for (auto& th : threads) th.join();
    return 0;
}

}  // extern "C"
