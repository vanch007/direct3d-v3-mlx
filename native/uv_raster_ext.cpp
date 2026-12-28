// Native macOS C++20 multithreaded UV triangle rasterizer replacing nvdiffrast in bake.py.
// Pure forward non-differentiable barycentric rasterizer with top-left fill rule and
// forward/reverse draw-order overlap detection.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

static inline bool is_top_left(double ax, double ay, double bx, double by, bool ccw) {
    // Edge from a -> b in screen coordinates (x right, y down).
    // For CCW in y-down (positive signed area), top edge has dy==0 and dx<0, left edge has dy>0.
    double dx = bx - ax;
    double dy = by - ay;
    if (ccw) {
        return (dy == 0.0 && dx < 0.0) || (dy > 0.0);
    } else {
        return (dy == 0.0 && dx > 0.0) || (dy < 0.0);
    }
}

static inline void atomic_max_i32(std::atomic<int32_t>& target, int32_t val) {
    int32_t cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

static inline void atomic_min_i32(std::atomic<int32_t>& target, int32_t val) {
    int32_t cur = target.load(std::memory_order_relaxed);
    while (val < cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

static inline double edge_fn(double ax, double ay, double bx, double by, double px, double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

}  // namespace

extern "C" {

// Rasterizes UV atlas into (size, size, 4) float32 [u_bary, v_bary, 0, tri_id+1] matching nvdiffrast
// and writes overlapping face IDs (0-indexed) into conflicts_out (allocated via new[]).
// Returns number of conflict entries, or negative on error.
int64_t uv_rasterize_cpu(
    const float* uv,        // (V, 2)
    int64_t num_verts,
    const int32_t* faces,   // (F, 3)
    int64_t num_faces,
    int32_t size,
    float* rast_out,        // (size * size * 4) float32
    int32_t** conflicts_out
) {
    if (size <= 0 || num_verts <= 0 || num_faces < 0) return -1;
    const int64_t num_pixels = static_cast<int64_t>(size) * static_cast<int64_t>(size);
    const int32_t kInf = static_cast<int32_t>(num_faces) + 1;

    std::vector<std::atomic<int32_t>> max_tid(static_cast<size_t>(num_pixels));
    std::vector<std::atomic<int32_t>> min_tid(static_cast<size_t>(num_pixels));
    for (int64_t i = 0; i < num_pixels; ++i) {
        max_tid[i].store(-1, std::memory_order_relaxed);
        min_tid[i].store(kInf, std::memory_order_relaxed);
    }

    const double fsize = static_cast<double>(size);
    auto raster_range = [&](int64_t f_begin, int64_t f_end) {
        for (int64_t tid = f_begin; tid < f_end; ++tid) {
            int32_t i0 = faces[tid * 3];
            int32_t i1 = faces[tid * 3 + 1];
            int32_t i2 = faces[tid * 3 + 2];
            double x0 = static_cast<double>(uv[i0 * 2]) * fsize;
            double y0 = (1.0 - static_cast<double>(uv[i0 * 2 + 1])) * fsize;
            double x1 = static_cast<double>(uv[i1 * 2]) * fsize;
            double y1 = (1.0 - static_cast<double>(uv[i1 * 2 + 1])) * fsize;
            double x2 = static_cast<double>(uv[i2 * 2]) * fsize;
            double y2 = (1.0 - static_cast<double>(uv[i2 * 2 + 1])) * fsize;

            double area = edge_fn(x0, y0, x1, y1, x2, y2);
            if (area == 0.0) continue;
            bool ccw = area > 0.0;
            double sign = ccw ? 1.0 : -1.0;

            bool tl0 = is_top_left(x1, y1, x2, y2, ccw);
            bool tl1 = is_top_left(x2, y2, x0, y0, ccw);
            bool tl2 = is_top_left(x0, y0, x1, y1, ccw);

            int32_t px0 = std::max(0, static_cast<int32_t>(std::floor(std::min({x0, x1, x2}) - 0.5)));
            int32_t px1 = std::min(size - 1, static_cast<int32_t>(std::ceil(std::max({x0, x1, x2}) - 0.5)));
            int32_t py0 = std::max(0, static_cast<int32_t>(std::floor(std::min({y0, y1, y2}) - 0.5)));
            int32_t py1 = std::min(size - 1, static_cast<int32_t>(std::ceil(std::max({y0, y1, y2}) - 0.5)));

            int32_t tid32 = static_cast<int32_t>(tid);
            for (int32_t py = py0; py <= py1; ++py) {
                double cy = static_cast<double>(py) + 0.5;
                int64_t row_off = static_cast<int64_t>(py) * size;
                for (int32_t px = px0; px <= px1; ++px) {
                    double cx = static_cast<double>(px) + 0.5;
                    double w0 = edge_fn(x1, y1, x2, y2, cx, cy) * sign;
                    if (w0 < 0.0 || (w0 == 0.0 && !tl0)) continue;
                    double w1 = edge_fn(x2, y2, x0, y0, cx, cy) * sign;
                    if (w1 < 0.0 || (w1 == 0.0 && !tl1)) continue;
                    double w2 = edge_fn(x0, y0, x1, y1, cx, cy) * sign;
                    if (w2 < 0.0 || (w2 == 0.0 && !tl2)) continue;
                    int64_t p = row_off + px;
                    atomic_max_i32(max_tid[p], tid32);
                    atomic_min_i32(min_tid[p], tid32);
                }
            }
        }
    };

    unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
    if (num_faces >= 1024 && hw > 1) {
        std::vector<std::thread> threads;
        int64_t chunk = (num_faces + static_cast<int64_t>(hw) - 1) / static_cast<int64_t>(hw);
        for (unsigned int t = 0; t < hw; ++t) {
            int64_t b = static_cast<int64_t>(t) * chunk;
            int64_t e = std::min(num_faces, b + chunk);
            if (b < e) threads.emplace_back(raster_range, b, e);
        }
        for (auto& th : threads) th.join();
    } else {
        raster_range(0, num_faces);
    }

    // Pass 2: write exact barycentrics for the winning face (max_tid) and collect overlap conflicts.
    auto shade_range = [&](int64_t p_begin, int64_t p_end, std::vector<int32_t>& local_conflicts) {
        for (int64_t p = p_begin; p < p_end; ++p) {
            int32_t hi = max_tid[p].load(std::memory_order_relaxed);
            float* out = rast_out + p * 4;
            if (hi < 0) {
                out[0] = 0.0f;
                out[1] = 0.0f;
                out[2] = 0.0f;
                out[3] = 0.0f;
                continue;
            }
            int32_t lo = min_tid[p].load(std::memory_order_relaxed);
            if (lo != hi) {
                local_conflicts.push_back(hi);
                local_conflicts.push_back(lo);
            }
            int32_t py = static_cast<int32_t>(p / size);
            int32_t px = static_cast<int32_t>(p - static_cast<int64_t>(py) * size);
            double cx = static_cast<double>(px) + 0.5;
            double cy = static_cast<double>(py) + 0.5;

            int32_t i0 = faces[static_cast<int64_t>(hi) * 3];
            int32_t i1 = faces[static_cast<int64_t>(hi) * 3 + 1];
            int32_t i2 = faces[static_cast<int64_t>(hi) * 3 + 2];
            double x0 = static_cast<double>(uv[i0 * 2]) * fsize;
            double y0 = (1.0 - static_cast<double>(uv[i0 * 2 + 1])) * fsize;
            double x1 = static_cast<double>(uv[i1 * 2]) * fsize;
            double y1 = (1.0 - static_cast<double>(uv[i1 * 2 + 1])) * fsize;
            double x2 = static_cast<double>(uv[i2 * 2]) * fsize;
            double y2 = (1.0 - static_cast<double>(uv[i2 * 2 + 1])) * fsize;
            double area = edge_fn(x0, y0, x1, y1, x2, y2);
            double inv_area = 1.0 / area;
            double b0 = edge_fn(x1, y1, x2, y2, cx, cy) * inv_area;
            double b1 = edge_fn(x2, y2, x0, y0, cx, cy) * inv_area;
            out[0] = static_cast<float>(b0);
            out[1] = static_cast<float>(b1);
            out[2] = 0.0f;
            out[3] = static_cast<float>(hi + 1);
        }
    };

    std::vector<std::vector<int32_t>> thread_conflicts(hw);
    if (num_pixels >= 65536 && hw > 1) {
        std::vector<std::thread> threads;
        int64_t chunk = (num_pixels + static_cast<int64_t>(hw) - 1) / static_cast<int64_t>(hw);
        for (unsigned int t = 0; t < hw; ++t) {
            int64_t b = static_cast<int64_t>(t) * chunk;
            int64_t e = std::min(num_pixels, b + chunk);
            if (b < e) threads.emplace_back(shade_range, b, e, std::ref(thread_conflicts[t]));
        }
        for (auto& th : threads) th.join();
    } else {
        shade_range(0, num_pixels, thread_conflicts[0]);
    }

    int64_t total_conflicts = 0;
    for (const auto& v : thread_conflicts) total_conflicts += static_cast<int64_t>(v.size());
    if (total_conflicts > 0) {
        int32_t* buf = new int32_t[static_cast<size_t>(total_conflicts)];
        int64_t pos = 0;
        for (const auto& v : thread_conflicts) {
            if (!v.empty()) {
                std::copy(v.begin(), v.end(), buf + pos);
                pos += static_cast<int64_t>(v.size());
            }
        }
        *conflicts_out = buf;
    } else {
        *conflicts_out = nullptr;
    }
    return total_conflicts;
}

void uv_rasterize_free(int32_t* ptr) {
    delete[] ptr;
}

}  // extern "C"
