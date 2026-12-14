#include "autodiff.hpp"
#include "nonlinfunc.hpp"
#include "vector.hpp"
#include <cstddef>
#include <fstream>
#include <implicitRK.hpp>
using namespace ASC_ode;
using AD = AutoDiff<4>;

class ArenstorfAD : public NonlinearFunction {
  double m_mu, m_muhat;

public:
  ArenstorfAD(double mu) : m_mu(mu), m_muhat(1.0 - mu) {};

  size_t dimX() const override { return 4; }
  size_t dimF() const override { return 4; }

  void evaluate(VectorView<double> x, VectorView<double> f) const override {
    T_evaluate<double>(x, f);
  }

  void evaluateDeriv(VectorView<double> x,
                     MatrixView<double> df) const override {
    Vector<AD> x_ad(4);
    Vector<AD> f_ad(4);
    x_ad(0) = Variable<0>(x(0));
    x_ad(1) = Variable<1>(x(1));
    x_ad(2) = Variable<2>(x(2));
    x_ad(3) = Variable<3>(x(3));
    T_evaluate(x_ad, f_ad);

    for (size_t i = 0; i < 4; i++) {
      for (size_t j = 0; j < 4; j++) {
        df(i, j) = f_ad(i).deriv()[j];
      }
    }
  }

  template <typename T>
  void T_evaluate(VectorView<T> x, VectorView<T> f) const {
    // x1 = x(0), x1' = x(1), x2 = x(2), x2' = x(3)
    // f(0) = x1', f(1) = x1'', f(2) = x2', f(3) = x2''
    T N1 = (m_mu + x(0)) * (m_mu + x(0)) + x(2) * x(2);
    N1 = N1 * sqrt_ad(N1);
    T N2 = (-m_muhat + x(0)) * (-m_muhat + x(0)) + x(2) * x(2);
    N2 = N2 * sqrt_ad(N2);
    f(0) = x(1);
    f(1) = x(0) + 2 * x(3) - m_muhat * (x(0) + m_mu) / N1 -
           m_mu * (x(0) - m_muhat) / N2;
    f(2) = x(3);
    f(3) = x(2) - 2 * x(1) - m_muhat * x(2) / N1 - m_mu * x(2) / N2;
  }
};

int main() {
  double mu = 0.012277471;
  double tend = 100.0;
  double tau0 = 1e-3;

  Vector<> y{0.994, 0, 0, -2.0015851063790825};
  auto rhs = std::make_shared<ArenstorfAD>(mu);

  // low order: Radau IIA, 2 stages, (order 3)
  auto low =
      std::make_shared<ImplicitRungeKutta>(rhs, Radau2a, Radau2b, Radau2c);

  // high order: Legendre Gauss 2 (order 4)
  auto high =
      std::make_shared<ImplicitRungeKutta>(rhs, Gauss2a, Gauss2b, Gauss2c);
      
  // the error estimate belongs to the lower method, so order = 2
  PairEmbeddedTimeStepper stepper(rhs, low, high, 2);
  stepper.setTolerances(1e-6, 1e-4); // atol, rtol

  std::ofstream outfile("output_demo_arenstorf_adaptive.txt");
  // columns: t, x0, x1, x2, x3, accepted step size
  double tprev = 0.0;
  size_t nsteps = 0;
  auto callback = [&](double t, VectorView<double> y) {
    outfile << t << "  " << y(0) << " " << y(1) << " " << y(2) << " " << y(3)
            << " " << (t - tprev) << std::endl;
    tprev = t;
    nsteps++;
  };

  // tol = 1 because the scaled norm already contains atol and rtol
  SolveODE_Adaptive(stepper, tend, tau0, 1.0, y, callback);

  std::cout << "output points (incl. t=0): " << nsteps << std::endl;
  return 0;
}
