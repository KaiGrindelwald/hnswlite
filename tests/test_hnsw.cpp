#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnswlite/hnsw.hpp"

using hnswlite::Index;
using hnswlite::Metric;

namespace {

std::vector<float> gaussian_data(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> data(n * dim);
    for (auto& x : data) x = g(rng);
    return data;
}

std::vector<std::uint32_t> brute_force_knn(const std::vector<float>& data, std::size_t dim,
                                           const float* q, std::size_t k) {
    const std::size_t n = data.size() / dim;
    std::vector<std::pair<float, std::uint32_t>> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        all[i] = {hnswlite::l2_scalar(q, data.data() + i * dim, dim),
                  static_cast<std::uint32_t>(i)};
    }
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end());
    std::vector<std::uint32_t> ids(k);
    for (std::size_t i = 0; i < k; ++i) ids[i] = all[i].second;
    return ids;
}

}  // namespace

TEST_CASE("empty index returns nothing") {
    Index idx(16);
    REQUIRE(idx.search(std::vector<float>(16, 0.f).data(), 5).empty());
}

TEST_CASE("single element") {
    Index idx(4);
    const float v[4] = {1, 2, 3, 4};
    idx.add(v);
    auto res = idx.search(v, 3);
    REQUIRE(res.size() == 1);
    REQUIRE(res[0].id == 0);
    REQUIRE(res[0].dist == 0.f);
}

TEST_CASE("exact match is found first") {
    const std::size_t n = 500, dim = 16;
    auto data = gaussian_data(n, dim, 1);
    Index idx(dim);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);
    for (std::size_t probe = 0; probe < n; probe += 97) {
        auto res = idx.search(data.data() + probe * dim, 1, 64);
        REQUIRE(res[0].id == probe);
    }
}

TEST_CASE("recall@10 vs brute force on random gaussians") {
    const std::size_t n = 2000, dim = 32, k = 10, n_queries = 50;
    auto data = gaussian_data(n, dim, 2);
    auto queries = gaussian_data(n_queries, dim, 3);

    Index idx(dim, Metric::L2, /*M=*/16, /*ef_construction=*/200);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);

    std::size_t hits = 0;
    for (std::size_t qi = 0; qi < n_queries; ++qi) {
        const float* q = queries.data() + qi * dim;
        auto truth = brute_force_knn(data, dim, q, k);
        auto res = idx.search(q, k, /*ef_search=*/64);
        for (const auto& r : res) {
            if (std::find(truth.begin(), truth.end(), r.id) != truth.end()) ++hits;
        }
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(k * n_queries);
    INFO("recall@10 = " << recall);
    REQUIRE(recall >= 0.85);
}

TEST_CASE("results are sorted ascending by distance") {
    const std::size_t n = 300, dim = 8;
    auto data = gaussian_data(n, dim, 4);
    Index idx(dim);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);
    auto res = idx.search(data.data(), 10, 64);
    for (std::size_t i = 1; i < res.size(); ++i) REQUIRE(res[i - 1].dist <= res[i].dist);
}

TEST_CASE("save/load roundtrip returns identical results") {
    const std::size_t n = 1000, dim = 16;
    auto data = gaussian_data(n, dim, 5);
    auto queries = gaussian_data(20, dim, 6);

    Index idx(dim);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);

    const std::string path = "hnswlite_test_index.bin";
    idx.save(path);
    Index loaded = Index::load(path);
    std::remove(path.c_str());

    REQUIRE(loaded.size() == idx.size());
    for (std::size_t qi = 0; qi < 20; ++qi) {
        const float* q = queries.data() + qi * dim;
        auto a = idx.search(q, 10, 64);
        auto b = loaded.search(q, 10, 64);
        REQUIRE(a.size() == b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            REQUIRE(a[i].id == b[i].id);
            REQUIRE(a[i].dist == b[i].dist);
        }
    }
}

#if defined(__AVX2__)
TEST_CASE("AVX2 kernels agree with scalar") {
    const std::size_t dim = 37;  // deliberately not a multiple of 8 (tail path)
    auto a = gaussian_data(1, dim, 7);
    auto b = gaussian_data(1, dim, 8);
    REQUIRE(hnswlite::l2_avx2(a.data(), b.data(), dim) ==
            Catch::Approx(hnswlite::l2_scalar(a.data(), b.data(), dim)).epsilon(1e-4));
    REQUIRE(hnswlite::ip_avx2(a.data(), b.data(), dim) ==
            Catch::Approx(hnswlite::ip_scalar(a.data(), b.data(), dim)).epsilon(1e-4));
}
#endif

TEST_CASE("load rejects files that are not hnswlite indexes") {
    const std::string path = "hnswlite_bad_magic.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        const char junk[64] = "definitely not an index";
        std::fwrite(junk, 1, sizeof(junk), f);
        std::fclose(f);
    }
    REQUIRE_THROWS_AS(Index::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST_CASE("load rejects a truncated index file") {
    const std::size_t n = 200, dim = 8;
    auto data = gaussian_data(n, dim, 9);
    Index idx(dim);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);
    const std::string path = "hnswlite_truncated.bin";
    idx.save(path);
    {   // keep only the first 100 bytes: header survives, payload does not
        std::FILE* f = std::fopen(path.c_str(), "rb");
        std::vector<char> head(100);
        const std::size_t got = std::fread(head.data(), 1, head.size(), f);
        std::fclose(f);
        f = std::fopen(path.c_str(), "wb");
        std::fwrite(head.data(), 1, got, f);
        std::fclose(f);
    }
    REQUIRE_THROWS_AS(Index::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST_CASE("load rejects out-of-range neighbor ids instead of reading out of bounds") {
    const std::size_t n = 50, dim = 4;
    auto data = gaussian_data(n, dim, 3);
    Index idx(dim);
    for (std::size_t i = 0; i < n; ++i) idx.add(data.data() + i * dim);
    const std::string path = "hnswlite_bad_link.bin";
    idx.save(path);
    {   // first level-0 neighbor of node 0 lives after magic, version, header, entry, vectors, levels, count
        const long off = 8 + 4 + 48 + 4 + static_cast<long>(n * dim * 4) + static_cast<long>(n * 4) + 4;
        std::FILE* f = std::fopen(path.c_str(), "r+b");
        std::fseek(f, off, SEEK_SET);
        const std::uint32_t bad = 0xFFFFFFF0u;
        std::fwrite(&bad, sizeof(bad), 1, f);
        std::fclose(f);
    }
    REQUIRE_THROWS_AS(Index::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST_CASE("load rejects a forged node count without a huge allocation") {
    const std::size_t dim = 4;
    auto data = gaussian_data(10, dim, 4);
    Index idx(dim);
    for (std::size_t i = 0; i < 10; ++i) idx.add(data.data() + i * dim);
    const std::string path = "hnswlite_big_n.bin";
    idx.save(path);
    {
        std::FILE* f = std::fopen(path.c_str(), "r+b");
        std::fseek(f, 8 + 4, SEEK_SET);   // header[0] = n
        const std::uint64_t huge = 1ULL << 40;
        std::fwrite(&huge, sizeof(huge), 1, f);
        std::fclose(f);
    }
    REQUIRE_THROWS_AS(Index::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST_CASE("constructor rejects parameters that would be undefined behaviour") {
    REQUIRE_THROWS_AS(Index(0), std::invalid_argument);
    REQUIRE_THROWS_AS(Index(8, hnswlite::Metric::L2, 1), std::invalid_argument);
}
