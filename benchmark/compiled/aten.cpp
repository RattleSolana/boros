// SPDX-License-Identifier: Apache-2.0
// Standalone CPU benchmark linked to the libraries in a PyTorch wheel.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/autograd/autograd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using at::Tensor;
using Model = std::pair<Tensor, Tensor>;
constexpr double rate = 0.001;
constexpr int steps = 20;
constexpr int warmups = 10;
constexpr int64_t minimum_ns = 50000000;
constexpr auto dtype = at::kDouble;

struct Shape {
    int64_t m, k, n, calls;
};
constexpr Shape small{4, 3, 2, 20}, large{32, 16, 8, 20};

Tensor inputs(int64_t rows, int64_t cols, int64_t period) {
    auto tensor = at::empty({rows, cols}, dtype);
    auto *p = tensor.data_ptr<double>();
    for (int64_t i = 0; i < rows * cols; ++i) {
        p[i] = (i % period - period / 2) / 8.0;
    }
    return tensor;
}

Model initial(Shape s) {
    if (s.k == small.k) {
        auto w = at::tensor({0.125, -0.25, 0.375, 0.5, -0.125, 0.25}, dtype);
        auto b = at::tensor({0.0625, -0.125}, dtype);
        return {w.reshape({s.k, s.n}), b.reshape({1, s.n})};
    }
    return {at::zeros({s.k, s.n}, dtype), at::zeros({1, s.n}, dtype)};
}

// Match the expression-by-expression Python PyTorch loop in compare.py.
Model explicit_gradients(Shape s, const Tensor &x, const Tensor &y) {
    auto [w, b] = initial(s);
    for (int i = 0; i < steps; ++i) {
        auto residual = at::matmul(x, w) + b - y;
        auto db = residual.sum(at::IntArrayRef{0}, true);
        w = w - rate * (2 * at::matmul(x.t(), residual));
        b = b - rate * (2 * db);
    }
    return {std::move(w), std::move(b)};
}

// Allocate scratch once per fit and update the parameters in place.
// Folding -2 * rate into addmm_ allows different rounding from Boros.
Model reuse(Shape s, const Tensor &x, const Tensor &y) {
    c10::InferenceMode guard;
    auto [w, b] = initial(s);
    auto xt = x.t();
    auto residual = at::empty_like(y);
    auto db = at::empty_like(b);
    for (int i = 0; i < steps; ++i) {
        at::addmm_out(residual, b, x, w);
        residual.sub_(y);
        at::sum_out(db, residual, at::IntArrayRef{0}, true);
        w.addmm_(xt, residual, 1, -2 * rate);
        b.add_(db, -2 * rate);
    }
    return {std::move(w), std::move(b)};
}

Model reverse_mode(Shape s, const Tensor &x, const Tensor &y) {
    auto [w, b] = initial(s);
    w.requires_grad_(true);
    b.requires_grad_(true);
    for (int i = 0; i < steps; ++i) {
        auto loss = (at::matmul(x, w) + b - y).pow(2).sum();
        const auto grad = torch::autograd::grad({loss}, {w, b});
        at::NoGradGuard guard;
        w = w - rate * grad.at(0);
        b = b - rate * grad.at(1);
        w.requires_grad_(true);
        b.requires_grad_(true);
    }
    return {w.detach(), b.detach()};
}

void emit(const Tensor &t) {
    auto flat = t.contiguous();
    for (int64_t i = 0; i < flat.numel(); ++i) {
        std::cout << flat.const_data_ptr<double>()[i] << '\n';
    }
}

void emit(const Model &model) {
    emit(model.first);
    emit(model.second);
}

template <typename F> void measure(const char *tag, Shape shape, F run) {
    using namespace std::chrono;
    auto result = run();
    for (int i = 1; i < warmups; ++i)
        result = run();
    for (auto calls = shape.calls;; calls *= 2) {
        const auto start = steady_clock::now();
        for (int64_t i = 0; i < calls; ++i)
            result = run();
        const auto ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
        if (ns >= minimum_ns) {
            std::cout << tag << ' ' << shape.m << ' ' << shape.k << ' ' << shape.n << ' ' << calls
                      << ' ' << ns << '\n';
            emit(result);
            return;
        }
        if (calls > std::numeric_limits<int64_t>::max() / 2) {
            throw std::overflow_error("block length");
        }
    }
}

void products(bool reverse) {
    std::array<Shape, 3> shapes{{{13, 17, 11, 100}, {32, 32, 32, 40}, {64, 64, 64, 10}}};
    if (reverse)
        std::reverse(shapes.begin(), shapes.end());
    for (auto s : shapes) {
        const auto a = inputs(s.m, s.k, 19);
        const auto b = inputs(s.k, s.n, 13);
        measure("MAT", s, [&] { return at::matmul(a, b); });
    }
}

void training(bool reverse, bool fused) {
    std::array<Shape, 2> shapes{small, large};
    if (reverse)
        std::reverse(shapes.begin(), shapes.end());
    for (auto s : shapes) {
        auto x =
            s.k == small.k
                ? at::tensor({1., -2., .5, .25, 1., -1., -.5, .75, 2., 1.25, -.25, .75}, dtype)
                      .reshape({s.m, s.k})
                : inputs(s.m, s.k, 19);
        auto y =
            s.k == small.k
                ? at::tensor({1., -1., .5, .25, -.75, 1.5, .125, -.5}, dtype).reshape({s.m, s.n})
                : inputs(s.m, s.n, 13);
        if (fused) {
            measure("REUSE", s, [&] { return reuse(s, x, y); });
            continue;
        }
        auto manual = [&] { return explicit_gradients(s, x, y); };
        auto automatic = [&] { return reverse_mode(s, x, y); };
        if (reverse)
            measure("AUTO", s, automatic);
        measure("TRAIN", s, manual);
        if (!reverse)
            measure("AUTO", s, automatic);
    }
}
} // namespace

int main(int argc, char **argv) {
    bool reverse = false, fused = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--reverse" && !reverse)
            reverse = true;
        else if (arg == "--reuse" && !fused)
            fused = true;
        else {
            std::cerr << "usage: aten [--reverse] [--reuse]\n";
            return 2;
        }
    }
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    if (at::get_num_threads() != 1 || at::get_num_interop_threads() != 1) {
        std::cerr << "Expected single-threaded ATen\n";
        return 1;
    }
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    if (!reverse && !fused)
        products(false);
    training(reverse, fused);
    if (reverse && !fused)
        products(true);
}
