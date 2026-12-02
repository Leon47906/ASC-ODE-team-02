#include <array>
#include <iomanip>
#include <iostream>
#include <autodiff.hpp>

using namespace ASC_ode;

int main()
{
    constexpr int max_degree = 5;
    constexpr int intervals = 200;

    std::cout << std::setprecision(17);
    std::cout << "x";
    for (int n = 0; n <= max_degree; ++n) {
        std::cout << ",P" << n << ",dP" << n;
    }
    std::cout << '\n';

    for (int i = 0; i <= intervals; ++i) {
        const double x_value = -1.0 + 2.0 * i / intervals;
        AutoDiff<1> x = Variable<0>(x_value);

        std::array<AutoDiff<1>, max_degree + 1> p;
        p[0] = AutoDiff<1>(1.0);
        p[1] = x;

        for (int n = 2; n <= max_degree; ++n) {
            const AutoDiff<1> x_coefficient(2.0 * n - 1.0);
            const AutoDiff<1> previous_coefficient(n - 1.0);

            p[n] = (x_coefficient * x * p[n - 1]
                    - previous_coefficient * p[n - 2]) / static_cast<double>(n);
        }

        std::cout << x_value;
        for (const auto& polynomial : p) {
            std::cout << ',' << polynomial.value()
                      << ',' << polynomial.deriv()[0];
        }
        std::cout << '\n';
    }
}
