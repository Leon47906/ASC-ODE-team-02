# Time-stepping methods

ASC-ODE provides several time-steppers for ODEs of the form

$$
y^\prime = f(y),
$$

where the right hand side $f$ is given by a function object of type `NonlinearFunction`.
All time-steppers are defined in `timestepper.hpp` in the namespace `ASC_ode`.


## The base class `TimeStepper`

All time-stepping methods are derived from the base class `TimeStepper`.
It stores the right hand side function and provides the common interface:

```cpp
class TimeStepper {
protected:
  std::shared_ptr<NonlinearFunction> m_rhs;

public:
  TimeStepper(std::shared_ptr<NonlinearFunction> rhs) : m_rhs(rhs) {}
  virtual ~TimeStepper() = default;
  // advances y by one time-step tau
  virtual void doStep(double tau, VectorView<double> y) = 0;
};
```

The function `doStep(tau, y)` advances the solution `y` by one time-step of size `tau`.
The vector `y` is overwritten with the new solution.

A time-stepper is constructed from the right hand side, and then called once per step:

```cpp
std::shared_ptr<NonlinearFunction> rhs = std::make_shared<MassSpring>(mass, stiffness);
Vector<> y = { 1, 0 };  // initial conditions

ExplicitEuler stepper(rhs);   // or ImplicitEuler, ImprovedEuler, CrankNicolson

for (int i = 0; i < steps; i++)
  stepper.doStep(tau, y);
```

Since all methods share the same interface, the method can be exchanged by changing a single line.


## Available time-stepping methods

| Class           | Method                    | Type     | Order |
|-----------------|---------------------------|----------|-------|
| `ExplicitEuler` | explicit Euler            | explicit | 1     |
| `ImplicitEuler` | implicit Euler            | implicit | 1     |
| `ImprovedEuler` | improved Euler (midpoint) | explicit | 2     |
| `CrankNicolson` | Crank-Nicolson            | implicit | 2     |


### ExplicitEuler

The explicit Euler method computes

$$
y_{n+1} = y_n + \tau f(y_n).
$$

The vector for the evaluation of $f$ is allocated once in the constructor, not in every step.

```cpp
ExplicitEuler stepper(rhs);
```


### ImplicitEuler

The implicit Euler method computes $y_{n+1}$ as the solution of the nonlinear equation

$$
y_{n+1} - y_n - \tau f(y_{n+1}) = 0.
$$

This equation is solved with Newton's method.
The equation is built once in the constructor by the function algebra, using

* an `IdentityFunction` for the unknown $y_{n+1}$,
* a `ConstantFunction` for $y_n$,
* a `Parameter` for the step size $\tau$.

In every step only $y_n$ and $\tau$ are updated, and the current `y` is used as starting value for the Newton solver.

```cpp
ImplicitEuler stepper(rhs);
```


### ImprovedEuler

The improved Euler method uses an explicit Euler half-step to predict the midpoint, and then evaluates the right hand side there:

$$
\begin{aligned}
\tilde{y} & = y_n + \frac{\tau}{2} f(y_n), \\
y_{n+1} & = y_n + \tau f(\tilde{y}).
\end{aligned}
$$

It needs two evaluations of $f$ per step, and is of second order.
The vectors for $f$ and $\tilde{y}$ are allocated once in the constructor.

```cpp
ImprovedEuler stepper(rhs);
```


### CrankNicolson

The Crank-Nicolson method (trapezoidal rule) computes $y_{n+1}$ as the solution of

$$
y_{n+1} - y_n - \frac{\tau}{2} f(y_{n+1}) - \frac{\tau}{2} f(y_n) = 0.
$$

As for the implicit Euler method, the equation is built once by the function algebra and solved with Newton's method.
Since $f(y_n)$ does not depend on the unknown, it is evaluated at the beginning of each step and stored in a `ConstantFunction`.
In every step the values of $y_n$, $f(y_n)$ and $\tau/2$ are updated.

```cpp
CrankNicolson stepper(rhs);
```


## Explicit versus implicit methods

Explicit methods (`ExplicitEuler`, `ImprovedEuler`) only need evaluations of $f$ and are cheap per step.
Implicit methods (`ImplicitEuler`, `CrankNicolson`) have to solve a potentially nonlinear equation in every step with Newton's method, which also needs the derivative of $f$.
In return, they are more stable, which is important for stiff problems.
