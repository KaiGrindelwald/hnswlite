#pragma once
// HNSW (Malkov & Yashunin, 2016) — single-threaded, header-only.
//
// Layout decisions that matter for speed:
//  * vectors: one contiguous std::vector<float> (n * dim), cache-friendly
//  * level-0 links (the hot path — every query ends here): one flat
//    std::vector<uint32_t> with a fixed stride of (Mmax0 + 1) per node,
//    slot 0 = neighbor count. No pointer chasing.
//  * upper-level links: nested vectors (cold path, tiny fraction of nodes)
//  * visited set: epoch-stamped array, reset is O(1) per query
//
// Not thread-safe. Build once, then concurrent reads are fine if you add
// per-query VisitedTable instances (v2 roadmap, see README).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "distance.hpp"

namespace hnswlite {

struct SearchResult {
    std::uint32_t id;
    float dist;
};

class VisitedTable {
public:
    void resize(std::size_t n) { stamp_.resize(n, 0); }
    void next_epoch() {
        if (++epoch_ == 0) {                 // uint16 wrapped: hard reset
            std::fill(stamp_.begin(), stamp_.end(), 0);
            epoch_ = 1;
        }
    }
    bool test_and_set(std::uint32_t v) {
        if (stamp_[v] == epoch_) return true;
        stamp_[v] = epoch_;
        return false;
    }

private:
    std::vector<std::uint16_t> stamp_;
    std::uint16_t epoch_ = 0;
};

class Index {
public:
    Index(std::size_t dim, Metric metric = Metric::L2, std::size_t M = 16,
          std::size_t ef_construction = 200, std::uint64_t seed = 42)
        : dim_(dim), M_(M), Mmax0_(2 * M), ef_construction_(ef_construction),
          mult_(1.0 / std::log(static_cast<double>(M))),
          dist_(pick_distance(metric)), metric_(metric), rng_(seed) {
        if (dim == 0) throw std::invalid_argument("dim must be >= 1");
        if (M < 2) throw std::invalid_argument("M must be >= 2 (level multiplier is 1/ln M)");
    }

    std::size_t size() const { return n_; }
    std::size_t dim() const { return dim_; }

    // ---- insertion -----------------------------------------------------

    void add(const float* vec) {
        const std::uint32_t id = static_cast<std::uint32_t>(n_++);
        data_.insert(data_.end(), vec, vec + dim_);
        const int level = random_level();
        levels_.push_back(level);
        links0_.resize(n_ * stride0(), 0);
        upper_.emplace_back(static_cast<std::size_t>(level));  // level slots 1..level
        for (auto& lvl : upper_.back()) lvl.reserve(M_);
        visited_.resize(n_);

        if (n_ == 1) {  // first element becomes the entry point
            entry_ = id;
            max_level_ = level;
            return;
        }

        std::uint32_t ep = entry_;
        // Greedy descent through layers above the new node's level.
        for (int lc = max_level_; lc > level; --lc) ep = greedy_closest(vec, ep, lc);

        // Insert with full search on each layer from min(level, max_level_) down.
        for (int lc = std::min(level, max_level_); lc >= 0; --lc) {
            auto cand = search_layer(vec, ep, ef_construction_, lc);
            auto selected = select_neighbors(cand, M_);
            for (auto& s : selected) link(id, s.id, lc);
            ep = cand.front().id;  // best candidate seeds the next layer down
        }

        if (level > max_level_) {
            max_level_ = level;
            entry_ = id;
        }
    }

    // ---- query ---------------------------------------------------------

    std::vector<SearchResult> search(const float* q, std::size_t k,
                                     std::size_t ef_search = 64) const {
        if (n_ == 0) return {};
        std::uint32_t ep = entry_;
        for (int lc = max_level_; lc > 0; --lc) ep = greedy_closest(q, ep, lc);
        auto res = search_layer(q, ep, std::max(ef_search, k), 0);
        if (res.size() > k) res.resize(k);
        return res;
    }

    // ---- persistence (simple binary dump) --------------------------------

    // File layout: magic, format version, header[6], entry point, vectors,
    // levels, level-0 links, then per-node upper-level lists (count + ids).
    static constexpr std::uint64_t kMagic = 0x57534E48'4C495445ULL;  // "HNSWLITE"
    static constexpr std::uint32_t kFormatVersion = 1;

    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        auto w = [&f](const void* p, std::size_t bytes) {
            f.write(static_cast<const char*>(p), static_cast<std::streamsize>(bytes));
        };
        w(&kMagic, sizeof(kMagic));
        w(&kFormatVersion, sizeof(kFormatVersion));
        std::uint64_t header[6] = {n_, dim_, M_, ef_construction_,
                                   static_cast<std::uint64_t>(max_level_),
                                   static_cast<std::uint64_t>(metric_)};
        w(header, sizeof(header));
        w(&entry_, sizeof(entry_));
        w(data_.data(), data_.size() * sizeof(float));
        w(levels_.data(), levels_.size() * sizeof(int));
        w(links0_.data(), links0_.size() * sizeof(std::uint32_t));
        for (const auto& node : upper_) {
            for (const auto& lvl : node) {
                const std::uint32_t cnt = static_cast<std::uint32_t>(lvl.size());
                w(&cnt, sizeof(cnt));
                w(lvl.data(), lvl.size() * sizeof(std::uint32_t));
            }
        }
        if (!f) throw std::runtime_error("write failed: " + path);
    }

    // Every field read from disk is validated before it is used to size an allocation
    // or index an array, so a corrupt or hostile file throws instead of crashing.
    static Index load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + path);
        const auto file_size = static_cast<std::uint64_t>(f.tellg());
        f.seekg(0);
        auto corrupt = [&path](const char* what) {
            return std::runtime_error(std::string("corrupt index file (") + what + "): " + path);
        };
        auto r = [&f, &path](void* p, std::size_t bytes) {
            f.read(static_cast<char*>(p), static_cast<std::streamsize>(bytes));
            if (!f) throw std::runtime_error("truncated or corrupt index file: " + path);
        };
        std::uint64_t magic = 0;
        std::uint32_t version = 0;
        r(&magic, sizeof(magic));
        if (magic != kMagic) throw std::runtime_error("not an hnswlite index: " + path);
        r(&version, sizeof(version));
        if (version != kFormatVersion)
            throw std::runtime_error("unsupported index format version " + std::to_string(version));
        std::uint64_t header[6];
        r(header, sizeof(header));
        if (header[5] > static_cast<std::uint64_t>(Metric::InnerProduct))
            throw std::runtime_error("corrupt metric field in " + path);
        const std::uint64_t n = header[0], dim = header[1], M = header[2];
        if (dim == 0 || M < 2 || M > 4096) throw corrupt("dim/M");
        if (header[4] > 64) throw corrupt("max level");
        // n vectors + n levels + n level-0 rows must fit in the file (checked without overflow)
        const std::uint64_t per_node = dim * sizeof(float) + sizeof(int) + (2 * M + 1) * sizeof(std::uint32_t);
        if (n > file_size / per_node) throw corrupt("node count larger than file");
        Index idx(static_cast<std::size_t>(dim), static_cast<Metric>(header[5]),
                  static_cast<std::size_t>(M), static_cast<std::size_t>(header[3]));
        idx.n_ = static_cast<std::size_t>(n);
        idx.max_level_ = static_cast<int>(header[4]);
        r(&idx.entry_, sizeof(idx.entry_));
        if (n > 0 && idx.entry_ >= n) throw corrupt("entry point");
        idx.data_.resize(idx.n_ * idx.dim_);
        r(idx.data_.data(), idx.data_.size() * sizeof(float));
        idx.levels_.resize(idx.n_);
        r(idx.levels_.data(), idx.levels_.size() * sizeof(int));
        for (int lv : idx.levels_)
            if (lv < 0 || lv > idx.max_level_) throw corrupt("node level");
        idx.links0_.resize(idx.n_ * idx.stride0());
        r(idx.links0_.data(), idx.links0_.size() * sizeof(std::uint32_t));
        for (std::size_t v = 0; v < idx.n_; ++v) {
            const std::uint32_t* row = idx.links0_.data() + v * idx.stride0();
            if (row[0] > idx.Mmax0_) throw corrupt("level-0 degree");
            for (std::uint32_t i = 1; i <= row[0]; ++i)
                if (row[i] >= n) throw corrupt("level-0 neighbor id");
        }
        idx.upper_.resize(idx.n_);
        for (std::size_t v = 0; v < idx.n_; ++v) {
            idx.upper_[v].resize(static_cast<std::size_t>(idx.levels_[v]));
            for (auto& lvl : idx.upper_[v]) {
                std::uint32_t cnt = 0;
                r(&cnt, sizeof(cnt));
                if (cnt > idx.M_) throw corrupt("upper-level degree");
                lvl.resize(cnt);
                r(lvl.data(), cnt * sizeof(std::uint32_t));
                for (auto id : lvl)
                    if (id >= n) throw corrupt("upper-level neighbor id");
            }
        }
        idx.visited_.resize(idx.n_);
        return idx;
    }

private:
    // ---- storage ---------------------------------------------------------
    std::size_t dim_, M_, Mmax0_, ef_construction_;
    double mult_;
    dist_fn dist_;
    Metric metric_;
    std::mt19937_64 rng_;

    std::size_t n_ = 0;
    std::vector<float> data_;                                   // n * dim
    std::vector<int> levels_;                                   // top level per node
    std::vector<std::uint32_t> links0_;                         // flat, stride Mmax0_+1
    std::vector<std::vector<std::vector<std::uint32_t>>> upper_;  // [node][level-1]
    std::uint32_t entry_ = 0;
    int max_level_ = 0;
    mutable VisitedTable visited_;

    std::size_t stride0() const { return Mmax0_ + 1; }
    const float* vec(std::uint32_t v) const { return data_.data() + v * dim_; }

    int random_level() {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double x = u(rng_);
        if (x <= 0.0) x = 1e-12;  // guard log(0)
        return static_cast<int>(-std::log(x) * mult_);
    }

    // ---- neighbor list access (level 0 flat / upper nested) ---------------

    std::pair<const std::uint32_t*, std::size_t> neighbors(std::uint32_t v, int level) const {
        if (level == 0) {
            const std::uint32_t* base = links0_.data() + v * stride0();
            return {base + 1, base[0]};
        }
        const auto& lvl = upper_[v][static_cast<std::size_t>(level) - 1];
        return {lvl.data(), lvl.size()};
    }

    std::size_t max_degree(int level) const { return level == 0 ? Mmax0_ : M_; }

    void set_neighbors(std::uint32_t v, int level, const std::vector<std::uint32_t>& nbrs) {
        assert(nbrs.size() <= max_degree(level));
        if (level == 0) {
            std::uint32_t* base = links0_.data() + v * stride0();
            base[0] = static_cast<std::uint32_t>(nbrs.size());
            std::copy(nbrs.begin(), nbrs.end(), base + 1);
        } else {
            upper_[v][static_cast<std::size_t>(level) - 1] = nbrs;
        }
    }

    // Add a bidirectional edge; shrink with the selection heuristic on overflow.
    void link(std::uint32_t a, std::uint32_t b, int level) {
        for (auto [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
            auto [ptr, cnt] = neighbors(from, level);
            std::vector<std::uint32_t> nbrs(ptr, ptr + cnt);
            if (std::find(nbrs.begin(), nbrs.end(), to) != nbrs.end()) continue;
            nbrs.push_back(to);
            if (nbrs.size() > max_degree(level)) {
                std::vector<SearchResult> cand;
                cand.reserve(nbrs.size());
                for (auto nb : nbrs) cand.push_back({nb, dist_(vec(from), vec(nb), dim_)});
                std::sort(cand.begin(), cand.end(),
                          [](const SearchResult& x, const SearchResult& y) { return x.dist < y.dist; });
                auto sel = select_neighbors(cand, max_degree(level));
                nbrs.clear();
                for (auto& s : sel) nbrs.push_back(s.id);
            }
            set_neighbors(from, level, nbrs);
        }
    }

    // ---- search primitives -------------------------------------------------

    std::uint32_t greedy_closest(const float* q, std::uint32_t ep, int level) const {
        float best = dist_(q, vec(ep), dim_);
        bool improved = true;
        while (improved) {
            improved = false;
            auto [ptr, cnt] = neighbors(ep, level);
            for (std::size_t i = 0; i < cnt; ++i) {
                const float d = dist_(q, vec(ptr[i]), dim_);
                if (d < best) {
                    best = d;
                    ep = ptr[i];
                    improved = true;
                }
            }
        }
        return ep;
    }

    // Beam search on one layer; returns candidates sorted by ascending distance.
    std::vector<SearchResult> search_layer(const float* q, std::uint32_t ep,
                                           std::size_t ef, int level) const {
        visited_.next_epoch();
        visited_.test_and_set(ep);

        auto cmp_min = [](const SearchResult& a, const SearchResult& b) { return a.dist > b.dist; };
        auto cmp_max = [](const SearchResult& a, const SearchResult& b) { return a.dist < b.dist; };
        std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(cmp_min)>
            candidates(cmp_min);   // closest first
        std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(cmp_max)>
            best(cmp_max);         // farthest of the ef best on top

        const float d0 = dist_(q, vec(ep), dim_);
        candidates.push({ep, d0});
        best.push({ep, d0});

        while (!candidates.empty()) {
            const SearchResult c = candidates.top();
            if (c.dist > best.top().dist && best.size() >= ef) break;
            candidates.pop();
            auto [ptr, cnt] = neighbors(c.id, level);
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::uint32_t nb = ptr[i];
                if (visited_.test_and_set(nb)) continue;
                const float d = dist_(q, vec(nb), dim_);
                if (best.size() < ef || d < best.top().dist) {
                    candidates.push({nb, d});
                    best.push({nb, d});
                    if (best.size() > ef) best.pop();
                }
            }
        }

        std::vector<SearchResult> out(best.size());
        for (std::size_t i = out.size(); i-- > 0;) {
            out[i] = best.top();
            best.pop();
        }
        return out;  // ascending by distance
    }

    // Paper's Algorithm 4 heuristic: keep a candidate only if it is closer to
    // the query than to every already-selected neighbor (diversity pruning).
    // `cand` must be sorted ascending by distance-to-query (c.dist).
    std::vector<SearchResult> select_neighbors(const std::vector<SearchResult>& cand,
                                               std::size_t m) const {
        std::vector<SearchResult> selected;
        selected.reserve(m);
        for (const auto& c : cand) {
            if (selected.size() >= m) break;
            bool keep = true;
            for (const auto& s : selected) {
                if (dist_(vec(c.id), vec(s.id), dim_) < c.dist) {
                    keep = false;
                    break;
                }
            }
            if (keep) selected.push_back(c);
        }
        return selected;
    }
};

}  // namespace hnswlite
