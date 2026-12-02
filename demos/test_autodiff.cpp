#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <autodiff.hpp>

using namespace ASC_ode;

namespace
{
  bool near(double a, double b, double tol = 1e-9)
  {
    return std::abs(a - b) <= tol;
  }
}

void test_constructors_and_variables()
{
  AutoDiff<2> zero;
  assert(near(zero.value(), 0.0));
  assert(near(zero.deriv()[0], 0.0));
  assert(near(zero.deriv()[1], 0.0));

  AutoDiff<2> c(5.0);
  assert(near(c.value(), 5.0));
  assert(near(c.deriv()[0], 0.0));
  assert(near(c.deriv()[1], 0.0));

  AutoDiff<2> x = Variable<0>(2.0);
  AutoDiff<2> y = Variable<1>(3.0);
  assert(near(x.value(), 2.0));
  assert(near(x.deriv()[0], 1.0));
  assert(near(x.deriv()[1], 0.0));

  assert(near(y.value(), 3.0));
  assert(near(y.deriv()[0], 0.0));
  assert(near(y.deriv()[1], 1.0));
}

void test_arithmetic_and_division_by_zero()
{
  AutoDiff<2> x = Variable<0>(2.0);
  AutoDiff<2> y = Variable<1>(4.0);

  // f(x, y) = x * y + (x + 2.0) / y
  // df/dx = y + 1/y = 4.25
  // df/dy = x - (x + 2)/y^2 = 1.75
  auto f = x * y + (x + AutoDiff<2>(2.0)) / y;
  assert(near(f.value(), 9.0));
  assert(near(f.deriv()[0], 4.25));
  assert(near(f.deriv()[1], 1.75));

  // Scalar over AutoDiff: g(x) = 6.0 / x => g'(2) = -1.5
  AutoDiff<1> x1 = Variable<0>(2.0);
  auto g = 6.0 / x1;
  assert(near(g.value(), 3.0));
  assert(near(g.deriv()[0], -1.5));

  // Division by zero throws std::domain_error
  bool threw = false;
  try
  {
    AutoDiff<1> denom = Variable<0>(0.0);
    auto bad = 1.0 / denom;
    (void)bad;
  }
  catch (const std::domain_error&)
  {
    threw = true;
  }
  assert(threw);
}

void test_elementary_functions_chain_rule()
{
  // h(x) = sin(x^2) + exp(2.0 * x) + log(1.0 + x * x) at x = 1.5
  const double xv = 1.5;
  AutoDiff<1> x = Variable<0>(xv);
  auto h = sin(x * x) + exp(AutoDiff<1>(2.0) * x) + log(AutoDiff<1>(1.0) + x * x);

  const double expected_val =
      std::sin(xv * xv) + std::exp(2.0 * xv) + std::log(1.0 + xv * xv);

  const double expected_deriv =
      2.0 * xv * std::cos(xv * xv) +
      2.0 * std::exp(2.0 * xv) +
      (2.0 * xv) / (1.0 + xv * xv);

  assert(near(h.value(), expected_val, 1e-10));
  assert(near(h.deriv()[0], expected_deriv, 1e-10));
}

void test_nested_autodiff_second_derivative()
{
  // p(x) = x * x at x = 2.0 => p(2) = 4, p'(2) = 4, p''(2) = 2
  AutoDiff<1, AutoDiff<1>> addx{Variable<0>(2.0)};
  auto p = addx * addx;

  assert(near(p.value().value(), 4.0, 1e-10));
  assert(near(p.value().deriv()[0], 4.0, 1e-10));
  assert(near(p.deriv()[0].deriv()[0], 2.0, 1e-10));

  // s(x) = sin(x) at x = 1.0 => s(1) = sin(1), s'(1) = cos(1), s''(1) = -sin(1)
  AutoDiff<1, AutoDiff<1>> addx_sin{Variable<0>(1.0)};
  auto s = sin(addx_sin);

  assert(near(s.value().value(), std::sin(1.0), 1e-10));
  assert(near(s.value().deriv()[0], std::cos(1.0), 1e-10));
  assert(near(s.deriv()[0].deriv()[0], -std::sin(1.0), 1e-10));
}

int main()
{
  test_constructors_and_variables();
  test_arithmetic_and_division_by_zero();
  test_elementary_functions_chain_rule();
  test_nested_autodiff_second_derivative();

  std::cout << "All AutoDiff tests passed!\n";
  return 0;
}