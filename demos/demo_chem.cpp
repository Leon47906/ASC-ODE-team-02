#include "autodiff.hpp"
#include "explicitRK.hpp"
#include "nonlinfunc.hpp"
#include "vector.hpp"
#include <cstddef>
#include <fstream>
#include <implicitRK.hpp>

using namespace ASC_ode;
using AD = AutoDiff<5>;

constexpr double k1 = 1.34;
constexpr double k2 = 1.6e9;
constexpr double k3 = 8.0e3;
constexpr double k4 = 4.0e7;
constexpr double k5 = 1.0;

class ChemReacAD : public NonlinearFunction {

public:
  size_t dimX() const override { return 5; }
  size_t dimF() const override { return 5; }

  void evaluate(VectorView<double> x, VectorView<double> f) const override {
    T_evaluate<double>(x, f);
  }

  void evaluateDeriv(VectorView<double> x,
                     MatrixView<double> df) const override {
    Vector<AD> x_ad(5);
    Vector<AD> f_ad(5);
    x_ad(0) = Variable<0>(x(0));
    x_ad(1) = Variable<1>(x(1));
    x_ad(2) = Variable<2>(x(2));
    x_ad(3) = Variable<3>(x(3));
    x_ad(4) = Variable<4>(x(4));
    T_evaluate<AD>(x_ad, f_ad);

    for (size_t i = 0; i < 5; i++) {
      for (size_t j = 0; j < 5; j++) {
        df(i, j) = f_ad(i).deriv()[j];
      }
    }
  }

  template <typename T>
  void T_evaluate(VectorView<T> x, VectorView<T> f) const {
    // x(i) = c(i+1) i = 1..=5
    // f(i) = x(i)'
    f(0) = -k1 * x(0) * x(1) - k3 * x(0) * x(2) + k4 * x(2) * x(2);
    f(1) = -k1 * x(0) * x(1) - k2 * x(1) * x(2) + k5 * x(4);
    f(2) = k1 * x(0) * x(1) - k2 * x(1) * x(2) + k3 * x(0) * x(2) -
           2 * k4 * x(2) * x(2);
    f(3) = k1 * x(0) * x(1) + 2 * k2 * x(1) * x(2) + k4 * x(2) * x(2);
    f(4) = k3 * x(0) * x(2) - k5 * x(4);
  }
};

AdaptiveStats runOregonator(ErrorEstimatingStepper &stepper,
                            const std::string &filename, double tend,
                            double tau0) {
  Vector<> y{0.05, 1e-4, 1e-10, 0.1, 1e-4};
  std::ofstream outfile(filename);
  double tprev = 0;
  size_t count = 0;
  auto callback = [&](double t, VectorView<double> yc) {
    outfile << t;
    for (int i = 0; i < 5; i++) {
      outfile << "  " << yc(i);
    }
    outfile << "  " << (t - tprev) << "\n";
    tprev = t;
    count++;
  };

  return SolveODE_Adaptive(stepper, tend, tau0, 1.0, y, callback);
}

int main() {
  const double tend = 300.0;
  const double tau0 = 1e-3;
  const double atol = 1e-12, rtol = 1e-4;

  auto rhs = std::make_shared<ChemReacAD>();

  // low order: Implicit Euler (order 1)
  auto low = std::make_shared<ImplicitEuler>(rhs);

  // high order: Radau-IIa 2 stages (order 3)
  auto high =
      std::make_shared<ImplicitRungeKutta>(rhs, Radau2a, Radau2b, Radau2c);

  // the error estimate belongs to the lower method, so order = 1
  PairEmbeddedTimeStepper implicitPair(rhs, low, high, 1);
  implicitPair.setTolerances(atol, rtol);

  // --- explicit pair: Bogacki-Shampine 3(2)
  Matrix<> a(4, 4);
  a = 0.0;
  a(1, 0) = 1.0 / 2;
  a(2, 1) = 3.0 / 4;
  a(3, 0) = 2.0 / 9;
  a(3, 1) = 1.0 / 3;
  a(3, 2) = 4.0 / 9;
  Vector<> b = {2.0 / 9, 1.0 / 3, 4.0 / 9, 0.0};         // order 3
  Vector<> bhat = {7.0 / 24, 1.0 / 4, 1.0 / 3, 1.0 / 8}; // order 2
  Vector<> c = {0.0, 1.0 / 2, 3.0 / 4, 1.0};
  // the error estimate belongs to bhat, so order = 2
  EmbeddedExplicitRK bogacki(rhs, 2, a, b, bhat, c);
  bogacki.setTolerances(atol, rtol);

  AdaptiveStats si =
      runOregonator(implicitPair, "output_oregonator_implicit.txt", tend, tau0);
  std::cout << "implicit Euler + Radau IIA: accepted " << si.naccept
            << ", declined " << si.ndecline << std::endl;

  // adjust the stride so that the file has a few thousand lines
  AdaptiveStats se =
      runOregonator(bogacki, "output_oregonator_explicit.txt", tend, tau0);
  std::cout << "Bogacki-Shampine:           accepted " << se.naccept
            << ", declined " << se.ndecline << std::endl;

  return 0;
}
