// Native macOS C++20 port of Direct3D-V3 third_party/fill_holes.
// Matches upstream build_boundary_loops1 and ear_clipping_batch_kernel semantics.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

struct Float3 {
    float x, y, z;
};

static inline float compute_angle_score(
    const Float3& prev, const Float3& curr, const Float3& next, const Float3& normal
) {
    Float3 v1{curr.x - prev.x, curr.y - prev.y, curr.z - prev.z};
    Float3 v2{next.x - curr.x, next.y - curr.y, next.z - curr.z};
    float len1 = std::sqrt(v1.x * v1.x + v1.y * v1.y + v1.z * v1.z) + 1e-8f;
    float len2 = std::sqrt(v2.x * v2.x + v2.y * v2.y + v2.z * v2.z) + 1e-8f;
    float dot = -(v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (len1 * len2);
    dot = std::max(-1.0f, std::min(1.0f, dot));
    float theta = std::acos(dot);
    Float3 cross{
        v1.y * v2.z - v1.z * v2.y,
        v1.z * v2.x - v1.x * v2.z,
        v1.x * v2.y - v1.y * v2.x,
    };
    float orient = cross.x * normal.x + cross.y * normal.y + cross.z * normal.z;
    if (orient < 0.0f) {
        theta = static_cast<float>(2.0 * M_PI) - theta;
    }
    return theta;
}

static inline Float3 compute_oriented_loop_normal(
    const int32_t* loops_flat, int32_t loop_start, int32_t loop_len, const Float3* vertices
) {
    Float3 normal{0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < loop_len; ++i) {
        int32_t vi = loops_flat[loop_start + i];
        int32_t vj = loops_flat[loop_start + (i + 1) % loop_len];
        const Float3& v0 = vertices[vi];
        const Float3& v1 = vertices[vj];
        normal.x += v0.y * v1.z - v0.z * v1.y;
        normal.y += v0.z * v1.x - v0.x * v1.z;
        normal.z += v0.x * v1.y - v0.y * v1.x;
    }
    float len = std::sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z) + 1e-12f;
    normal.x /= len;
    normal.y /= len;
    normal.z /= len;
    return normal;
}

static inline bool edge_exists(int32_t u, int32_t v, const int64_t* keys, int64_t num_edges) {
    int64_t key = (static_cast<int64_t>(std::min(u, v)) << 32) | static_cast<uint32_t>(std::max(u, v));
    return std::binary_search(keys, keys + num_edges, key);
}

static inline bool edge_within_limit(const Float3& a, const Float3& b, double limit_sq) {
    double dx = static_cast<double>(a.x) - b.x;
    double dy = static_cast<double>(a.y) - b.y;
    double dz = static_cast<double>(a.z) - b.z;
    return dx * dx + dy * dy + dz * dz <= limit_sq;
}

static std::vector<std::vector<int32_t>> build_boundary_loops(const int32_t* boundary_edges, int64_t num_boundary) {
    std::map<int32_t, std::vector<int32_t>> edge_map;
    std::map<int32_t, int32_t> edge_stat;
    for (int64_t i = 0; i < num_boundary; ++i) {
        int32_t v0 = boundary_edges[i * 2];
        int32_t v1 = boundary_edges[i * 2 + 1];
        edge_map[v0].push_back(v1);
        edge_stat[v0] = 0;
        edge_stat[v1] = 0;
    }
    std::unordered_set<int32_t> visited;
    std::vector<std::vector<int32_t>> loops;
    for (const auto& kv : edge_map) {
        int32_t start = kv.first;
        if (visited.count(start)) continue;
        std::vector<int32_t> loop;
        std::unordered_set<int32_t> temp_visited;
        int32_t curr = start;
        int32_t prev = -1;
        visited.insert(curr);
        loop.push_back(curr);
        temp_visited.insert(curr);
        int32_t next_v = -1;
        while (true) {
            auto it = edge_map.find(curr);
            if (it == edge_map.end() || it->second.empty()) break;
            const auto& neighbors = it->second;
            if (neighbors.size() == 1 || prev == -1) {
                next_v = neighbors[0];
            } else {
                int32_t idx = edge_stat[curr] % 2;
                if (idx >= static_cast<int32_t>(neighbors.size())) idx = 0;
                next_v = neighbors[idx];
            }
            if (next_v == -1 || temp_visited.count(next_v)) break;
            loop.push_back(next_v);
            temp_visited.insert(next_v);
            prev = curr;
            curr = next_v;
        }
        if (next_v != loop[0]) {
            edge_stat[next_v] = edge_stat[next_v] + 1;
            continue;
        }
        if (loop.size() >= 3) {
            for (int32_t v : loop) {
                edge_stat[v] = edge_stat[v] + 1;
                visited.insert(v);
            }
            loops.push_back(std::move(loop));
        }
    }
    return loops;
}

}  // namespace

extern "C" {

struct FillHolesResult {
    int32_t* tris;
    int64_t num_tris;
    int32_t kept_loops;
    int32_t total_loops;
};

void fill_holes_free(int32_t* ptr) {
    delete[] ptr;
}

FillHolesResult fill_holes_cpu(
    const float* vertices_ptr,
    int64_t num_vertices,
    const int32_t* boundary_edges,
    int64_t num_boundary,
    const int32_t* unique_edges,
    int64_t num_unique_edges,
    double max_edge_length
) {
    FillHolesResult res{nullptr, 0, 0, 0};
    if (num_boundary <= 0 || num_vertices <= 0) return res;
    auto loops = build_boundary_loops(boundary_edges, num_boundary);
    int32_t total_loops = static_cast<int32_t>(loops.size());
    res.total_loops = total_loops;
    if (total_loops == 0) return res;

    std::vector<int64_t> edge_keys(static_cast<size_t>(num_unique_edges));
    for (int64_t i = 0; i < num_unique_edges; ++i) {
        int32_t u = unique_edges[i * 2];
        int32_t v = unique_edges[i * 2 + 1];
        int32_t a = std::min(u, v);
        int32_t b = std::max(u, v);
        edge_keys[static_cast<size_t>(i)] = (static_cast<int64_t>(a) << 32) | static_cast<uint32_t>(b);
    }
    std::sort(edge_keys.begin(), edge_keys.end());

    std::vector<int32_t> loops_flat;
    std::vector<int32_t> loop_offsets(static_cast<size_t>(total_loops));
    std::vector<int32_t> loop_sizes(static_cast<size_t>(total_loops));
    int32_t offset = 0;
    int64_t total_tris = 0;
    for (int32_t i = 0; i < total_loops; ++i) {
        loop_offsets[i] = offset;
        int32_t sz = static_cast<int32_t>(loops[i].size());
        loop_sizes[i] = sz;
        loops_flat.insert(loops_flat.end(), loops[i].begin(), loops[i].end());
        offset += sz;
        total_tris += sz - 2;
    }

    const auto* verts = reinterpret_cast<const Float3*>(vertices_ptr);
    std::vector<int32_t> tris_out(static_cast<size_t>(total_tris * 3));
    std::vector<uint8_t> completed(static_cast<size_t>(total_loops), 0);
    double limit_sq = std::isfinite(max_edge_length) ? max_edge_length * max_edge_length : std::numeric_limits<double>::infinity();
    bool limited = std::isfinite(limit_sq);

    auto worker = [&](int32_t begin, int32_t end) {
        for (int32_t lid = begin; lid < end; ++lid) {
            int32_t lstart = loop_offsets[lid];
            int32_t llen = loop_sizes[lid];
            int64_t toff = static_cast<int64_t>(lstart) - 2LL * lid;
            if (limited) {
                bool ok = true;
                for (int32_t i = 0; i < llen; ++i) {
                    int32_t u = loops_flat[lstart + i];
                    int32_t v = loops_flat[lstart + (i + 1) % llen];
                    if (!edge_within_limit(verts[u], verts[v], limit_sq)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
            }
            Float3 normal = compute_oriented_loop_normal(loops_flat.data(), lstart, llen, verts);
            int32_t remain = llen;
            int32_t tcount = 0;
            bool ok = true;
            while (remain > 2) {
                float min_angle = 1e9f;
                int32_t min_idx = -1;
                for (int32_t i = 0; i < remain; ++i) {
                    int32_t i_prev = loops_flat[lstart + (i - 1 + remain) % remain];
                    int32_t i_curr = loops_flat[lstart + i];
                    int32_t i_next = loops_flat[lstart + (i + 1) % remain];
                    if (limited && !edge_within_limit(verts[i_prev], verts[i_next], limit_sq)) continue;
                    float angle = compute_angle_score(verts[i_prev], verts[i_curr], verts[i_next], normal);
                    if (edge_exists(i_prev, i_next, edge_keys.data(), num_unique_edges)) {
                        angle += 10.0f;
                    }
                    if (angle < min_angle) {
                        min_angle = angle;
                        min_idx = i;
                    }
                }
                if (min_idx < 0) {
                    ok = false;
                    break;
                }
                int64_t oidx = (toff + tcount) * 3;
                tris_out[oidx] = loops_flat[lstart + (min_idx - 1 + remain) % remain];
                tris_out[oidx + 1] = loops_flat[lstart + min_idx];
                tris_out[oidx + 2] = loops_flat[lstart + (min_idx + 1) % remain];
                ++tcount;
                for (int32_t i = min_idx; i < remain - 1; ++i) {
                    loops_flat[lstart + i] = loops_flat[lstart + i + 1];
                }
                --remain;
            }
            if (ok) completed[lid] = 1;
        }
    };

    unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
    if (total_loops >= 64 && hw > 1) {
        std::vector<std::thread> threads;
        int32_t chunk = (total_loops + static_cast<int32_t>(hw) - 1) / static_cast<int32_t>(hw);
        for (unsigned int t = 0; t < hw; ++t) {
            int32_t b = static_cast<int32_t>(t) * chunk;
            int32_t e = std::min(total_loops, b + chunk);
            if (b < e) threads.emplace_back(worker, b, e);
        }
        for (auto& th : threads) th.join();
    } else {
        worker(0, total_loops);
    }

    int64_t kept_tris = 0;
    int32_t kept_loops = 0;
    for (int32_t i = 0; i < total_loops; ++i) {
        if (completed[i]) {
            ++kept_loops;
            kept_tris += loop_sizes[i] - 2;
        }
    }
    res.kept_loops = kept_loops;
    res.num_tris = kept_tris;
    if (kept_tris == 0) return res;
    int32_t* out = new int32_t[static_cast<size_t>(kept_tris * 3)];
    int64_t write_pos = 0;
    for (int32_t i = 0; i < total_loops; ++i) {
        if (!completed[i]) continue;
        int64_t toff = (static_cast<int64_t>(loop_offsets[i]) - 2LL * i) * 3;
        int64_t cnt = static_cast<int64_t>(loop_sizes[i] - 2) * 3;
        std::copy(tris_out.data() + toff, tris_out.data() + toff + cnt, out + write_pos);
        write_pos += cnt;
    }
    res.tris = out;
    return res;
}

}  // extern "C"
