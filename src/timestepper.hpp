#ifndef TIMERSTEPPER_HPP
#define TIMERSTEPPER_HPP

#include <algorithm>
#include <functional>
#include <memory>

#include "Newton.hpp"
#include "matrix.hpp"
#include "vector.hpp"

namespace ASC_ode {

// base class of all time-stepping methods for y' = rhs(y)
class TimeStepper {
protected:
  std::shared_ptr<NonlinearFunction> m_rhs;

public:
  TimeStepper(std::shared_ptr<NonlinearFunction> rhs) : m_rhs(rhs) {}
  virtual ~TimeStepper() = default;
  // advances y by one time-step tau
  virtual void doStep(double tau, VectorView<double> y) = 0;
};

// y_{n+1} = y_n + tau f(y_n)
class ExplicitEuler : public TimeStepper {
  Vector<> m_vecf; // allocated once, not in every step
public:
  ExplicitEuler(std::shared_ptr<NonlinearFunction> rhs)
      : TimeStepper(rhs), m_vecf(rhs->dimF()) {}
  void doStep(double tau, VectorView<double> y) override {
    this->m_rhs->evaluate(y, m_vecf);
    y += tau * m_vecf;
  }
};

// solves y - y_n - tau f(y) = 0 with Newton's method. The equation is built
// once by the function algebra, y_n and tau are updated in every step.
class ImplicitEuler : public TimeStepper {
  std::shared_ptr<NonlinearFunction> m_equ;
  std::shared_ptr<Parameter> m_tau;
  std::shared_ptr<ConstantFunction> m_yold;

public:
  ImplicitEuler(std::shared_ptr<NonlinearFunction> rhs)
      : TimeStepper(rhs), m_tau(std::make_shared<Parameter>(0.0)) {
    m_yold = std::make_shared<ConstantFunction>(rhs->dimX());
    auto ynew = std::make_shared<IdentityFunction>(rhs->dimX());
    m_equ = ynew - m_yold - m_tau * m_rhs;
  }

  void doStep(double tau, VectorView<double> y) override {
    m_yold->set(y);
    m_tau->set(tau);
    NewtonSolver(m_equ, y);
  }
};

class ImprovedEuler : public TimeStepper {
  Vector<> m_vecf;
  Vector<> ytilde;

public:
  ImprovedEuler(std::shared_ptr<NonlinearFunction> rhs)
      : TimeStepper(rhs), m_vecf(rhs->dimF()), ytilde(rhs->dimX()) {};
  void doStep(double tau, VectorView<double> y) override {
    this->m_rhs->evaluate(y, m_vecf);
    ytilde = y + tau / 2.0 * m_vecf;
    this->m_rhs->evaluate(ytilde, m_vecf);
    y += tau * m_vecf;
  }
};

class CrankNicolson : public TimeStepper {
  Vector<> m_vecf;
  std::shared_ptr<NonlinearFunction> m_equ;
  std::shared_ptr<Parameter> m_tauhalf;
  std::shared_ptr<ConstantFunction> m_yold, m_fyold;

public:
  CrankNicolson(std::shared_ptr<NonlinearFunction> rhs)
      : TimeStepper(rhs), m_vecf(rhs->dimF()),
        m_tauhalf(std::make_shared<Parameter>(0.0)) {
    m_fyold = std::make_shared<ConstantFunction>(rhs->dimF());
    m_yold = std::make_shared<ConstantFunction>(rhs->dimX());
    auto ynew = std::make_shared<IdentityFunction>(rhs->dimX());
    m_equ = ynew - m_yold - m_tauhalf * m_rhs - m_tauhalf * m_fyold;
  }
  void doStep(double tau, VectorView<double> y) override {
    m_yold->set(y);
    m_tauhalf->set(tau / 2.0);
    this->m_rhs->evaluate(y, m_vecf);
    m_fyold->set(m_vecf);
    NewtonSolver(m_equ, y);
  }
};

class ErrorEstimatingStepper : public TimeStepper {
protected:
  double m_atol = 1e-8, m_rtol = 1e-6;
  int m_low_order;

public:
  ErrorEstimatingStepper(std::shared_ptr<NonlinearFunction> rhs, int order)
      : TimeStepper(rhs), m_low_order(order) {}
  // advances y by tau, returns the estimated local error
  double ErrEst(VectorView<double> ylow, VectorView<double> yhigh,
                VectorView<double> yold) {
    double sum = 0;
    int d = yold.size();
    for (int k = 0; k < d; k++) {
      double den =
          m_atol + m_rtol * std::max(std::abs(yold(k)), std::abs(yhigh(k)));
      double e = (yhigh(k) - ylow(k)) / den;
      sum += e * e;
    }
    return std::sqrt(sum / d);
  }
  virtual double doStepWithError(double tau, VectorView<double> y) = 0;
  void doStep(double tau, VectorView<double> y) override {
    doStepWithError(tau, y);
  }
  // order p of the method used for the error estimate
  int order() const { return m_low_order; }
  void setTolerances(double atol, double rtol) {
    m_atol = atol;
    m_rtol = rtol;
  }
};

class PairEmbeddedTimeStepper : public ErrorEstimatingStepper {
  std::shared_ptr<TimeStepper> m_low, m_high;
  Vector<> m_ylow, m_yhigh;

public:
  PairEmbeddedTimeStepper(std::shared_ptr<NonlinearFunction> rhs,
                          std::shared_ptr<TimeStepper> low,
                          std::shared_ptr<TimeStepper> high, int order)
      : ErrorEstimatingStepper(rhs, order), m_low(low), m_high(high),
        m_ylow(rhs->dimX()), m_yhigh(rhs->dimX()) {};
  // advances y by tau, returns the estimated local error
  double doStepWithError(double tau, VectorView<double> y) override {
    m_ylow = y;
    m_yhigh = y;
    m_low->doStep(tau, m_ylow);
    m_high->doStep(tau, m_yhigh);
    double e = this->ErrEst(m_ylow, m_yhigh, y);
    y = m_yhigh;
    return e;
  };
};

class EmbeddedExplicitRK : public ErrorEstimatingStepper {
  Matrix<> m_a;
  Vector<> m_b, m_bhat, m_c;
  Vector<> m_k, m_ytmp, m_ylow;
  int m_stages, m_n;

public:
  EmbeddedExplicitRK(std::shared_ptr<NonlinearFunction> rhs, int order,
                     const Matrix<> &a, const Vector<> &b, const Vector<> &bhat,
                     const Vector<> &c)
      : ErrorEstimatingStepper(rhs, order), m_a(a), m_b(b), m_bhat(bhat),
        m_c(c), m_stages(c.size()), m_n(rhs->dimX()),
        m_k(c.size() * rhs->dimX()), m_ytmp(rhs->dimX()),
        m_ylow(rhs->dimX()) {};

  double doStepWithError(double tau, VectorView<double> y) override {
    for (int j = 0; j < m_stages; j++) {
      m_ytmp = y;
      for (int l = 0; l < j; l++) {
        m_ytmp += tau * m_a(j, l) * m_k.range(l * m_n, (l + 1) * m_n);
      }
      m_rhs->evaluate(m_ytmp, m_k.range(j * m_n, (j + 1) * m_n));
    }
    m_ylow = y;
    m_ytmp = y;
    for (int j = 0; j < m_stages; j++) {
      auto kj = m_k.range(j * m_n, (j + 1) * m_n);
      m_ylow += tau * m_bhat(j) * kj;
      y += tau * m_b(j) * kj;
    }
    return ErrEst(m_ylow, y, m_ytmp);
  }
};

inline void
SolveODE_Adaptive(ErrorEstimatingStepper &stepper, double tend, double tau,
                  double tol, VectorView<double> y,
                  std::function<void(double, VectorView<double>)> callback) {

  const double safety = 0.9, facmin = 0.2, facmax = 5.0;
  const int p = stepper.order();

  Vector<> yold(y.size());
  double t = 0.0;
  size_t naccept = 0, ndecline = 0;

  if (callback)
    callback(t, y);

  while (t < tend) {
    bool last = false;
    if (t + tau >= tend) { // don't step past tend
      tau = tend - t;
      last = true;
    }

    yold = y; // keep a copy so a rejected step can be undone
    double err;

    try {
      err = stepper.doStepWithError(tau, y);
    } catch (const std::exception &) {
      y = yold;
      tau *= 0.5;
      ndecline++;
      continue;
    }

    double fac = safety * std::pow(tol / std::max(err, 1e-16), 1.0 / (p + 1));
    fac = std::clamp(fac, facmin, facmax);

    if (err <= tol) {            // accept
      t = last ? tend : t + tau; // avoids rounding leaving t just below tend
      naccept++;
      if (callback)
        callback(t, y);
    } else { // reject: restore and retry with smaller tau
      y = yold;
      ndecline++;
    }
    tau *= fac;
  }

  std::cout << "accepted: " << naccept << ", declined: " << ndecline
            << std::endl;
}
} // namespace ASC_ode

#endif
