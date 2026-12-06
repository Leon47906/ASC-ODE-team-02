// Catch2 tests for autodiff.hpp
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <implicitRK.hpp>
#include <vector.hpp>

using namespace ASC_ode;
using Catch::Approx;

Approx approx(double v) { return Approx(v).epsilon(1e-12).margin(1e-12); }

TEST_CASE("computeABfromC correctness") {
  SECTION("GaussLegendre2") {
    Vector<double> x(2), w(2);
    GaussLegendre(x, w);
    auto ab = computeABfromC(x);
    auto a = std::get<0>(ab);
    auto b = std::get<1>(ab);
    for (size_t i = 0; i < 2; i++) {
      CHECK(b(i) == approx(Gauss2b(i)));
      CHECK(x(i) == approx(Gauss2c(i)));
      for (size_t j = 0; j < 2; j++) {
        CHECK(a(i, j) == approx(Gauss2a(i, j)));
      }
    }
  }

  SECTION("GaussLegendre3") {
    Vector<double> x(3), w(3);
    GaussLegendre(x, w);
    auto ab = computeABfromC(x);
    auto a = std::get<0>(ab);
    auto b = std::get<1>(ab);
    for (size_t i = 0; i < 3; i++) {
      CHECK(b(i) == approx(Gauss3b(i)));
      CHECK(x(i) == approx(Gauss3c(i)));
      for (size_t j = 0; j < 3; j++) {
        CHECK(a(i, j) == approx(Gauss3a(i, j)));
      }
    }
  }

  SECTION("GaussRadau2") {
    Vector<double> x(2), w(2);
    GaussRadau(x, w);
    auto ab = computeABfromC(x);
    auto a = std::get<0>(ab);
    auto b = std::get<1>(ab);
    for (size_t i = 0; i < 2; i++) {
      CHECK(b(i) == approx(Radau2b(i)));
      CHECK(x(i) == approx(Radau2c(i)));
      for (size_t j = 0; j < 2; j++) {
        CHECK(a(i, j) == approx(Radau2a(i, j)));
      }
    }
  }
}
