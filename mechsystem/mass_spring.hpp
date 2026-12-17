#ifndef MASS_SPRING_HPP
#define MASS_SPRING_HPP

#include "autodiff.hpp"
#include "matrix.hpp"
#include "vecexpr.hpp"
#include <cstddef>
#include <nonlinfunc.hpp>
#include <timestepper.hpp>
#include <vector>

using namespace ASC_ode;

#include <vector.hpp>
using namespace nanoblas;

template <int D> class Mass {
public:
  double mass;
  Vec<D> pos;
  Vec<D> vel = 0.0;
  Vec<D> acc = 0.0;
};

template <int D> class Fix {
public:
  Vec<D> pos;
};

// refers to a fix or a mass, by its type and index
class Connector {
public:
  enum CONTYPE { FIX = 1, MASS = 2 };
  CONTYPE type;
  size_t nr;
};

inline std::ostream &operator<<(std::ostream &ost, const Connector &con) {
  ost << "type = " << int(con.type) << ", nr = " << con.nr;
  return ost;
}

class Spring {
public:
  double length;
  double stiffness;
  std::array<Connector, 2> connectors;
};

class DistanceConstraint {
public:
  double length;
  std::array<Connector, 2> connectors;
};

template <int D> class MassSpringSystem {
  std::vector<Fix<D>> m_fixes;
  std::vector<Mass<D>> m_masses;
  std::vector<Spring> m_springs;
  std::vector<DistanceConstraint> m_constraint;
  Vec<D> m_gravity = 0.0;

public:
  void setGravity(Vec<D> gravity) { m_gravity = gravity; }
  Vec<D> getGravity() const { return m_gravity; }

  Connector addFix(Fix<D> p) {
    m_fixes.push_back(p);
    return {Connector::FIX, m_fixes.size() - 1};
  }

  Connector addMass(Mass<D> m) {
    m_masses.push_back(m);
    return {Connector::MASS, m_masses.size() - 1};
  }

  size_t addSpring(Spring s) {
    m_springs.push_back(s);
    return m_springs.size() - 1;
  }

  size_t addConstraint(DistanceConstraint dc) {
    m_constraint.push_back(dc);
    return m_constraint.size() - 1;
  }

  auto &fixes() { return m_fixes; }
  auto &masses() { return m_masses; }
  auto &springs() { return m_springs; }
  auto &constraints() { return m_constraint; }

  void getState(VectorView<> values, VectorView<> dvalues,
                VectorView<> ddvalues) {
    auto valmat = values.asMatrix(m_masses.size(), D);
    auto dvalmat = dvalues.asMatrix(m_masses.size(), D);
    auto ddvalmat = ddvalues.asMatrix(m_masses.size(), D);

    for (size_t i = 0; i < m_masses.size(); i++) {
      valmat.row(i) = m_masses[i].pos;
      dvalmat.row(i) = m_masses[i].vel;
      ddvalmat.row(i) = m_masses[i].acc;
    }
  }

  void setState(VectorView<> values, VectorView<> dvalues,
                VectorView<> ddvalues) {
    auto valmat = values.asMatrix(m_masses.size(), D);
    auto dvalmat = dvalues.asMatrix(m_masses.size(), D);
    auto ddvalmat = ddvalues.asMatrix(m_masses.size(), D);

    for (size_t i = 0; i < m_masses.size(); i++) {
      m_masses[i].pos = valmat.row(i);
      m_masses[i].vel = dvalmat.row(i);
      m_masses[i].acc = ddvalmat.row(i);
    }
  }
};

template <int D>
std::ostream &operator<<(std::ostream &ost, MassSpringSystem<D> &mss) {
  ost << "fixes:" << std::endl;
  for (auto f : mss.fixes())
    ost << f.pos << std::endl;

  ost << "masses: " << std::endl;
  for (auto m : mss.masses())
    ost << "m = " << m.mass << ", pos = " << m.pos << std::endl;

  ost << "springs: " << std::endl;
  for (auto sp : mss.springs())
    ost << "length = " << sp.length << ", stiffness = " << sp.stiffness
        << ", C1 = " << sp.connectors[0] << ", C2 = " << sp.connectors[1]
        << std::endl;

  ost << "distance constraints: " << std::endl;
  for (auto dc : mss.constraints())
    ost << "length = " << dc.length << ", C1 = " << dc.connectors[0]
        << ", C2 = " << dc.connectors[1] << std::endl;

  return ost;
}

// right-hand side for the Newmark solvers: the accelerations M^{-1} F(x) of all
// masses
template <int D> class MSS_Function : public NonlinearFunction {
  MassSpringSystem<D> &mss;

public:
  MSS_Function(MassSpringSystem<D> &_mss) : mss(_mss) {}

  virtual size_t dimX() const override {
    return D * mss.masses().size() + mss.constraints().size();
  }
  virtual size_t dimF() const override {
    return D * mss.masses().size() + mss.constraints().size();
  }

  virtual void evaluate(VectorView<double> x,
                        VectorView<double> f) const override {
    evaluateT<double>(x, f);
  }

  virtual void evaluateDeriv(VectorView<double> x,
                             MatrixView<double> df) const override {
    using AD = AutoDiff<1>;
    size_t n = dimX();
    Vector<AD> x_ad(n), f_ad(n);

    for (size_t i = 0; i < n; i++) {
      for (size_t j = 0; j < n; j++)
        x_ad(j) = AD(x(j)); // all inputs are constants (zero derivative) ...
      x_ad(i) = Variable<0>(x(i)); // ... except entry i, the seed

      evaluateT<AD>(x_ad, f_ad); // once per column, outside the j loop

      for (size_t r = 0; r < n; r++)
        df(r, i) = f_ad(r).deriv()[0];
    }
  }
  template <typename T> void evaluateT(VectorView<T> x, VectorView<T> f) const {
    f = 0.0;

    size_t nm = mss.masses().size();
    size_t nc = mss.constraints().size();

    auto xpos = x.range(0, D * nm);
    auto lam = x.range(D * nm, D * nm + nc);
    auto fpos = f.range(0, D * nm);
    auto fcon = f.range(D * nm, D * nm + nc);

    auto xmat = xpos.asMatrix(nm, D);
    auto fmat = fpos.asMatrix(nm, D);

    for (size_t i = 0; i < mss.masses().size(); i++)
      fmat.row(i) = mss.masses()[i].mass * mss.getGravity();

    for (auto spring : mss.springs()) {
      auto [c1, c2] = spring.connectors;
      Vec<D, T> p1, p2;
      if (c1.type == Connector::FIX)
        p1 = mss.fixes()[c1.nr].pos;
      else
        p1 = xmat.row(c1.nr);
      if (c2.type == Connector::FIX)
        p2 = mss.fixes()[c2.nr].pos;
      else
        p2 = xmat.row(c2.nr);

      Vec<D, T> d = p2 - p1;
      T len = sqrt_ad(dot(d, d));
      T force = spring.stiffness * (len - spring.length);
      Vec<D, T> dir12 = 1.0 / len * d;
      if (c1.type == Connector::MASS)
        fmat.row(c1.nr) += force * dir12;
      if (c2.type == Connector::MASS)
        fmat.row(c2.nr) -= force * dir12;
    }

    for (size_t k = 0; k < nc; k++) {
      DistanceConstraint dc = mss.constraints()[k];
      auto [c1, c2] = dc.connectors;
      Vec<D, T> p1, p2;
      if (c1.type == Connector::FIX)
        p1 = mss.fixes()[c1.nr].pos;
      else
        p1 = xmat.row(c1.nr);
      if (c2.type == Connector::FIX)
        p2 = mss.fixes()[c2.nr].pos;
      else
        p2 = xmat.row(c2.nr);

      Vec<D, T> dir12 = p2 - p1;
      // c = 1/2 (dir12^2-L^2)
      // grad_p1 g = -dir12, grad_p2 g = dir12
      if (c1.type == Connector::MASS)
        fmat.row(c1.nr) -= lam(k) * dir12;
      if (c2.type == Connector::MASS)
        fmat.row(c2.nr) += lam(k) * dir12;

      fcon(k) = 0.5 * (dot(dir12, dir12) - dc.length * dc.length);
    }

    for (size_t i = 0; i < nm; i++)
      fmat.row(i) *= 1.0 / mss.masses()[i].mass;
  }
  void evaluateDerivNumerical(VectorView<double> x,
                              MatrixView<double> df) const {

    // numerical differentiation, the exact derivative is an exercise
    double eps = 1e-8;
    Vector<> xl(dimX()), xr(dimX()), fl(dimF()), fr(dimF());
    for (size_t i = 0; i < dimX(); i++) {
      xl = x;
      xl(i) -= eps;
      xr = x;
      xr(i) += eps;
      evaluate(xl, fl);
      evaluate(xr, fr);
      df.col(i) = 1 / (2 * eps) * (fr - fl);
    }
  }
};

#endif
