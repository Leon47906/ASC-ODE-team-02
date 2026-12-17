#ifndef AUTODIFF_HPP
#define AUTODIFF_HPP

#include "vector.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>

namespace ASC_ode {

// the N-th independent variable with value v, its gradient is the N-th unit
// vector
template <size_t N, typename T = double> class Variable {
private:
  T m_val;

public:
  Variable(T v) : m_val(v) {}
  T value() const { return m_val; }
};

// the derivative of a plain number is zero
template <typename T = double> auto derivative(T v, size_t /*index*/) {
  return T(0);
}

// value and gradient with respect to N independent variables.
// T can be an AutoDiff again, then we get second derivatives.
template <size_t N, typename T = double> class AutoDiff {
private:
  T m_val;
  std::array<T, N> m_deriv;

public:
  AutoDiff() : m_val(0), m_deriv{} {}

  // If v is an AutoDiff itself (nested AutoDiff), its derivatives become
  // also the outer derivatives, see demo_autodiff.cpp
  AutoDiff(T v) : m_val(v), m_deriv{} {
    for (size_t i = 0; i < N; i++)
      m_deriv[i] = derivative(v, i);
  }

  template <size_t I>
  AutoDiff(Variable<I, T> var) : m_val(var.value()), m_deriv{} {
    m_deriv[I] = 1.0;
  }

  T value() const { return m_val; }
  std::array<T, N> &deriv() { return m_deriv; }
  const std::array<T, N> &deriv() const { return m_deriv; }

  AutoDiff &operator+=(const AutoDiff<N, T> &b) {
    m_val += b.m_val;
    for (size_t i = 0; i < N; i++)
      m_deriv[i] += b.m_deriv[i];
    return *this;
  }

  AutoDiff &operator-=(const AutoDiff<N, T> &b) {
    m_val -= b.m_val;
    for (size_t i = 0; i < N; i++)
      m_deriv[i] -= b.m_deriv[i];
    return *this;
  }

  AutoDiff &operator*=(const AutoDiff<N, T> &b) {
    const T old_val = m_val;
    const auto old_deriv = m_deriv;

    m_val = old_val * b.m_val;

    for (size_t i = 0; i < N; i++)
      m_deriv[i] = old_deriv[i] * b.m_val + old_val * b.m_deriv[i];

    return *this;
  }
};

template <size_t N, typename T = double>
auto derivative(AutoDiff<N, T> v, size_t index) {
  return v.deriv()[index];
}

template <size_t N, typename T>
std::ostream &operator<<(std::ostream &os, const AutoDiff<N, T> &ad) {
  os << "Value: " << ad.value() << ", Deriv: [";
  for (size_t i = 0; i < N; i++) {
    os << ad.deriv()[i];
    if (i < N - 1)
      os << ", ";
  }
  os << "]";
  return os;
}

// every operation computes the value, and the gradient by the rules of calculus

template <size_t N, typename T = double>
AutoDiff<N, T> operator+(const AutoDiff<N, T> &a, const AutoDiff<N, T> &b) {
  AutoDiff<N, T> result(a.value() + b.value());
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = a.deriv()[i] + b.deriv()[i];
  return result;
}

template <size_t N, typename T = double>
auto operator+(T a, const AutoDiff<N, T> &b) {
  return AutoDiff<N, T>(a) + b;
}

template <size_t N, typename T = double>
auto operator+(const AutoDiff<N, T> &a, T b) {
  return a + AutoDiff<N, T>(b);
}

template <size_t N, typename T = double>
AutoDiff<N, T> operator-(const AutoDiff<N, T> &a, const AutoDiff<N, T> &b) {
  AutoDiff<N, T> result(a.value() - b.value());
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = a.deriv()[i] - b.deriv()[i];
  return result;
}

template <size_t N, typename T = double>
auto operator-(T a, const AutoDiff<N, T> &b) {
  return AutoDiff<N, T>(a) - b;
}

template <size_t N, typename T = double>
auto operator-(const AutoDiff<N, T> &a, T b) {
  return a - AutoDiff<N, T>(b);
}

// unary minus
template <size_t N, typename T = double>
AutoDiff<N, T> operator-(const AutoDiff<N, T> &a) {
  return AutoDiff<N, T>(T(0)) - a;
}

// product rule
template <size_t N, typename T = double>
AutoDiff<N, T> operator*(const AutoDiff<N, T> &a, const AutoDiff<N, T> &b) {
  AutoDiff<N, T> result(a.value() * b.value());
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = a.deriv()[i] * b.value() + a.value() * b.deriv()[i];
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> operator*(const double &a, const AutoDiff<N, T> &b) {
  AutoDiff<N, T> result(a * b.value());
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = a * b.deriv()[i];
  }
  return result;
}

using nanoblas::Vec;

template <size_t S, size_t N, typename T = double>
Vec<S, AutoDiff<N, T>> operator*(const Vec<S, AutoDiff<N, T>> &a_vec,
                                 const AutoDiff<N, T> &b) {
  Vec<S, AutoDiff<N, T>> result;
  for (size_t j = 0; j < S; j++) {
    result(j) = a_vec(j) * b;
  }
  return result;
}

template <size_t S, size_t N, typename T = double>
Vec<S, AutoDiff<N, T>> operator*(const AutoDiff<N, T> &a,
                                 const Vec<S, AutoDiff<N, T>> &b_vec) {
  return b_vec * a;
}

// innermost scalar: just return it
template <typename T> constexpr T base_value(const T &x) { return x; }

// AutoDiff: unwrap one level and recurse
template <size_t N, typename T>
constexpr auto base_value(const AutoDiff<N, T> &x) {
  return base_value(x.value());
}

// quotient rule
template <typename T> inline T checked_inverse(const T &x) {
  if (!std::isfinite(base_value(x)) || base_value(x) == 0)
    throw std::domain_error("AutoDiff: division by zero or invalid value");
  return T(1) / x;
}

template <size_t N, typename T = double>
AutoDiff<N, T> operator/(const AutoDiff<N, T> &a, const AutoDiff<N, T> &b) {
  const T a_val = a.value();
  const T b_val = b.value();
  const T b_inv = checked_inverse(b_val);
  const T q = a_val * b_inv;
  AutoDiff<N, T> result(q);
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = (a.deriv()[i] - q * b.deriv()[i]) * b_inv;
  }
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> operator/(const AutoDiff<N, T> &a, const T &b) {
  const T a_val = a.value();
  const T b_inv = checked_inverse(b);
  AutoDiff<N, T> result(a_val * b_inv);
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = a.deriv()[i] * b_inv;
  }
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> operator/(const T &a, const AutoDiff<N, T> &b) {
  const T b_val = b.value();
  const T b_inv = checked_inverse(b_val);
  AutoDiff<N, T> result(a * b_inv);
  const T coeff = -a * b_inv * b_inv;
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = b.deriv()[i] * coeff;
  }
  return result;
}

// sin and cos of doubles must still be found next to the AutoDiff versions
using std::cos;
using std::exp;
using std::log;
using std::sin;

// chain rule
template <size_t N, typename T = double>
AutoDiff<N, T> sin(const AutoDiff<N, T> &a) {
  AutoDiff<N, T> result(sin(a.value()));
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = cos(a.value()) * a.deriv()[i];
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> cos(const AutoDiff<N, T> &a) {
  AutoDiff<N, T> result(cos(a.value()));
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = -sin(a.value()) * a.deriv()[i];
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> exp(const AutoDiff<N, T> &a) {
  AutoDiff<N, T> result(exp(a.value()));
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = exp(a.value()) * a.deriv()[i];
  }
  return result;
}

template <size_t N, typename T = double>
AutoDiff<N, T> log(const AutoDiff<N, T> &a) {
  AutoDiff<N, T> result(log(a.value()));
  for (size_t i = 0; i < N; i++) {
    result.deriv()[i] = a.deriv()[i] / a.value();
  }
  return result;
}

inline double sqrt_ad(double x) { return std::sqrt(x); }

template <size_t N, typename T = double>
AutoDiff<N, T> sqrt_ad(const AutoDiff<N, T> &a) {
  const T s = sqrt_ad(a.value());
  const T inv = checked_inverse(T(2) * s); // 1 / (2 sqrt(a))
  AutoDiff<N, T> result(s);
  for (size_t i = 0; i < N; i++)
    result.deriv()[i] = a.deriv()[i] * inv;
  return result;
}

} // namespace ASC_ode

#endif
