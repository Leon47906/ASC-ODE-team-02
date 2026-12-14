#ifndef EXPLICITRK_HPP
#define EXPLICITRK_HPP

#include "matrix.hpp"
#include "timestepper.hpp"
#include "vector.hpp"

namespace ASC_ode {
using namespace nanoblas;

class ExplicitRungeKutta : public TimeStepper {
protected:
  Matrix<> m_a;
  Vector<> m_b, m_c;
  int m_stages;
  int m_n;
  Vector<> m_k, m_y;

  // all stages from the current y, stored in m_k
  void computeStages(double tau, VectorView<double> y) {
    for (int j = 0; j < m_stages; j++) {
      m_y = y;
      for (int l = 0; l < j; l++)
        m_y += tau * m_a(j, l) * m_k.range(l * m_n, (l + 1) * m_n);
      m_rhs->evaluate(m_y, m_k.range(j * m_n, (j + 1) * m_n));
    }
  }

public:
  ExplicitRungeKutta(std::shared_ptr<NonlinearFunction> rhs, const Matrix<> &a,
                     const Vector<> &b, const Vector<> &c)
      : TimeStepper(rhs), m_a(a), m_b(b), m_c(c), m_stages(c.size()),
        m_n(rhs->dimX()), m_k(m_stages * m_n), m_y(m_n) {}

  void doStep(double tau, VectorView<double> y) override {
    computeStages(tau, y);

    for (int j = 0; j < m_stages; j++) {
      y += tau * m_b(j) * m_k.range(j * m_n, (j + 1) * m_n);
    }
  }
};

class EmbeddedExplicitRK : public ExplicitRungeKutta,
                           public ErrorEstimatingStepper {
  Matrix<> m_a;
  Vector<> m_b, m_bhat, m_c;
  Vector<> m_k, m_yold, m_ylow;
  int m_stages, m_n;

public:
  EmbeddedExplicitRK(std::shared_ptr<NonlinearFunction> rhs, int order,
                     const Matrix<> &a, const Vector<> &b, const Vector<> &bhat,
                     const Vector<> &c)
      : ExplicitRungeKutta(rhs, a, b, c), ErrorEstimatingStepper(order), m_a(a),
        m_b(b), m_bhat(bhat), m_c(c), m_stages(c.size()), m_n(rhs->dimX()),
        m_k(c.size() * rhs->dimX()), m_yold(rhs->dimX()),
        m_ylow(rhs->dimX()) {};

  void doStepLow(double tau, VectorView<double> y) {
    computeStages(tau, y);
    for (int j = 0; j < m_stages; j++)
      y += tau * m_bhat(j) * m_k.range(j * m_n, (j + 1) * m_n);
  }

  double doStepWithError(double tau, VectorView<double> y) override {
    m_yold = y;
    computeStages(tau, y);
    m_ylow = y;
    for (int j = 0; j < m_stages; j++) {
      auto kj = m_k.range(j * m_n, (j + 1) * m_n);
      m_ylow += tau * m_bhat(j) * kj;
      y += tau * m_b(j) * kj;
    }
    return ErrEst(m_ylow, y, m_yold);
  }
};

inline Matrix<double> RK4a{
    {0, 0, 0, 0}, {0.5, 0, 0, 0}, {0, 0.5, 0, 0}, {0, 0, 1.0, 0}};
inline Vector<double> RK4b{1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0};
inline Vector<double> RK4c{0, 0.5, 0.5, 1.0};
}; // namespace ASC_ode

#endif // !EXPLICITRK_HPP
