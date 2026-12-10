#include "autodiff.hpp"
#include "nonlinfunc.hpp"
#include "timestepper.hpp"
#include "vector.hpp"
#include <fstream>
#include <implicitRK.hpp>
#include <iostream>
#include <memory>

using namespace ASC_ode;
using AD = AutoDiff<2>;

// Van der Pol oscillator:
//   y0' = y1
//   y1' = mu * (1 - y0^2) * y1 - y0
// For large mu the problem is stiff: long slow phases where the solution
// creeps along a slow manifold, interrupted by very fast jumps. A good
// adaptive method takes huge steps in the slow phases and tiny ones in the
// jumps.
class VanDerPolAD : public NonlinearFunction {
private:
  double m_mu;

public:
  VanDerPolAD(double mu) : m_mu(mu) {};

  size_t dimX() const override { return 2; }
  size_t dimF() const override { return 2; }

  void evaluate(VectorView<double> x, VectorView<double> f) const override {
    T_evaluate<double>(x, f);
  }

  void evaluateDeriv(VectorView<double> x,
                     MatrixView<double> df) const override {
    Vector<AD> x_ad(2);
    Vector<AD> f_ad(2);

    x_ad(0) = Variable<0>(x(0));
    x_ad(1) = Variable<1>(x(1));
    T_evaluate<AD>(x_ad, f_ad);

    for (size_t i = 0; i < 2; i++) {
      for (size_t j = 0; j < 2; j++) {
        df(i, j) = f_ad(i).deriv()[j];
      }
    }
  }

  template <typename T = double>
  void T_evaluate(VectorView<T> x, VectorView<T> f) const {
    f(0) = x(1);
    // written as mu*y1 - mu*y0^2*y1 - y0 so that only (double * T) and
    // (T * T) products appear, which the AutoDiff type supports
    f(1) = m_mu * x(1) - m_mu * x(0) * x(0) * x(1) - x(0);
  }
};

int main() {
  double mu = 100.0;
  double tend = 250.0; // a bit more than one period (about 1.6 * mu)
  double tau0 = 1e-3;  // initial step size suggestion

  Vector<> y = {2.0, 0.0}; // initializer list
  auto rhs = std::make_shared<VanDerPolAD>(mu);

  // low order: implicit Euler (order 1)
  auto low = std::make_shared<ImplicitEuler>(rhs);

  // high order: Radau IIA, 2 stages, order 3
  auto high =
      std::make_shared<ImplicitRungeKutta>(rhs, Radau2a, Radau2b, Radau2c);

  // the error estimate belongs to the lower method, so order = 1
  PairEmbeddedTimeStepper stepper(rhs, low, high, 1);
  stepper.setTolerances(1e-6, 1e-4); // atol, rtol

  std::ofstream outfile("output_demo_vanderpol_adaptive.txt");
  // columns: t, y0, y1, accepted step size
  double tprev = 0.0;
  size_t nsteps = 0;
  auto callback = [&](double t, VectorView<double> y) {
    outfile << t << "  " << y(0) << " " << y(1) << " " << (t - tprev)
            << std::endl;
    tprev = t;
    nsteps++;
  };

  // tol = 1 because the scaled norm already contains atol and rtol
  SolveODE_Adaptive(stepper, tend, tau0, 1.0, y, callback);

  std::cout << "output points (incl. t=0): " << nsteps << std::endl;
}
