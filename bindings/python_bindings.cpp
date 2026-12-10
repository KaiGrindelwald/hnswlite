// pybind11 bindings: numpy in, numpy out.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "hnswlite/hnsw.hpp"

namespace py = pybind11;
using hnswlite::Index;
using hnswlite::Metric;

namespace {

void check_matrix(const py::array_t<float>& arr, std::size_t dim, const char* name) {
    if (arr.ndim() != 2 || static_cast<std::size_t>(arr.shape(1)) != dim) {
        throw std::invalid_argument(std::string(name) + " must be [n, " +
                                    std::to_string(dim) + "] float32");
    }
}

}  // namespace

PYBIND11_MODULE(_hnswlite, m) {
    m.doc() = "hnswlite: HNSW approximate nearest neighbor search";

    py::enum_<Metric>(m, "Metric")
        .value("L2", Metric::L2)
        .value("InnerProduct", Metric::InnerProduct);

    py::class_<Index>(m, "Index")
        .def(py::init<std::size_t, Metric, std::size_t, std::size_t, std::uint64_t>(),
             py::arg("dim"), py::arg("metric") = Metric::L2, py::arg("M") = 16,
             py::arg("ef_construction") = 200, py::arg("seed") = 42)
        .def_property_readonly("size", &Index::size)
        .def_property_readonly("dim", &Index::dim)
        .def("add_items",
             [](Index& self, py::array_t<float, py::array::c_style | py::array::forcecast> data) {
                 check_matrix(data, self.dim(), "data");
                 const auto n = static_cast<std::size_t>(data.shape(0));
                 const float* ptr = data.data();
                 for (std::size_t i = 0; i < n; ++i) self.add(ptr + i * self.dim());
             },
             py::arg("data"))
        .def("search",
             [](const Index& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> queries,
                std::size_t k, std::size_t ef_search) {
                 check_matrix(queries, self.dim(), "queries");
                 if (k == 0) throw std::invalid_argument("k must be >= 1");
                 const auto nq = static_cast<std::size_t>(queries.shape(0));
                 py::array_t<std::uint32_t> ids({nq, k});
                 py::array_t<float> dists({nq, k});
                 auto ids_m = ids.mutable_unchecked<2>();
                 auto dists_m = dists.mutable_unchecked<2>();
                 const float* qptr = queries.data();
                 for (std::size_t qi = 0; qi < nq; ++qi) {
                     auto res = self.search(qptr + qi * self.dim(), k, ef_search);
                     for (std::size_t j = 0; j < k; ++j) {
                         if (j < res.size()) {
                             ids_m(qi, j) = res[j].id;
                             dists_m(qi, j) = res[j].dist;
                         } else {  // fewer than k items in index
                             ids_m(qi, j) = std::numeric_limits<std::uint32_t>::max();
                             dists_m(qi, j) = std::numeric_limits<float>::infinity();
                         }
                     }
                 }
                 return py::make_tuple(ids, dists);
             },
             py::arg("queries"), py::arg("k") = 10, py::arg("ef_search") = 64)
        .def("__len__", &Index::size)
        .def("save", &Index::save, py::arg("path"))
        .def_static("load", &Index::load, py::arg("path"));
}
