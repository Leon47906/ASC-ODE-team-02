#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "matrix.hpp"
#include "nonlinfunc.hpp"
#include "vector.hpp"
#include <Newton.hpp>
#include <autodiff.hpp>
#include <cmath>
#include <implicitRK.hpp>
#include <memory>
#include <numbers>
#include <vector>

using namespace ASC_ode;
using AD = AutoDiff<1>;

class LegendrePolynomialAD : public NonlinearFunction {
private:
  int m_order;

public:
  LegendrePolynomialAD(int order) : m_order(order) {};
  size_t dimX() const override { return 1; }
  size_t dimF() const override { return 1; }

  void evaluate(VectorView<double> x, VectorView<double> f) const override {
    std::vector<double> p;
    LegendrePolynomials(m_order, x(0), p);
    f(0) = p[m_order];
  };
  void evaluateDeriv(VectorView<double> x,
                     MatrixView<double> df) const override {
    AD adx = Variable<0>(x(0));
    std::vector<AD> p;
    LegendrePolynomials(m_order, adx, p);
    df(0, 0) = p[m_order].deriv()[0];
  };
};

void GaussPoints(VectorView<double>& x) {
  int n = x.size();
  auto lp = std::make_shared<LegendrePolynomialAD>(n);
  Vector<double> temp(1);
  for (int j = 0; j < n; j++) {
    temp[0] = -cos(std::numbers::pi * (j + 0.75) / (n + 0.5));
    NewtonSolver(lp, temp);
    x[j] = (temp[0] + 1.0) / 2.0;
  }
}

using Catch::Approx;

Approx approx(double v) { return Approx(v).epsilon(1e-12).margin(1e-12); }

TEST_CASE("gauss points") {
  SECTION("2nd order") {
    Vector<double> x(2), xtest(2), w(2);
    GaussPoints(x);
    GaussLegendre(xtest, w);
    for (int i = 0; i < 2; i++) {
      CHECK(x(i) == approx(xtest(i)));
    }
  }

  SECTION("3rd order") {
    Vector<double> x(3), xtest(3), w(3);
    GaussPoints(x);
    GaussLegendre(xtest, w);
    for (int i = 0; i < 3; i++) {
      CHECK(x(i) == approx(xtest(i)));
    }
  }
}