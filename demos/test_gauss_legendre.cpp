// #include <catch2/catch_approx.hpp>
// #include <catch2/catch_test_macros.hpp>

#include "matrix.hpp"
#include "nonlinfunc.hpp"
#include "vector.hpp"
#include <Newton.hpp>
#include <autodiff.hpp>
#include <cstddef>
#include <implicitRK.hpp>
#include <iostream>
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

int main(int argc, char *argv[]) {
  auto lp = LegendrePolynomialAD(2);
  Vector<double> x{1.0}, f(1);
  Matrix<double> df(1, 1);
  lp.evaluate(x, f);
  lp.evaluateDeriv(x, df);
  std::cout << "f: " << f << " df: " << df << std::endl;
  return 0;
}
