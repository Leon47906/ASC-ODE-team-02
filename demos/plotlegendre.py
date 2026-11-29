import matplotlib.pyplot as plt
import numpy as np


def suffix(i):
    if i == 1:
        return "st"
    elif i == 2:
        return "nd"
    elif i == 3:
        return "rd"
    else:
        return "th"


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif"  # e.g., 'serif', 'sans-serif'
})
data = np.loadtxt('output_demo_legendre.txt', skiprows=1)

xs = data[:, 0]

for i in range(6):
    idx = 1 + 3*i
    p = data[:, idx]
    pprime = data[:, idx+1]
    pdprime = data[:, idx+2]
    plt.plot(xs, p, label=rf"$L_{i}$")
    plt.plot(xs, pprime, label=rf"$L_{i}'$")
    plt.plot(xs, pdprime, label=rf"$L_{i}''$")
    plt.plot(xs, (1-xs**2)*pdprime-2*xs*pprime+i*(i+1)
             * p, label=rf"$(1-x)L_{i}''-2xL_{i}'+{i}\cdot({i}+1)L$")
    plt.xlabel(r'$x$')
    plt.ylabel(r'value')
    plt.title(fr"${i}'$" + suffix(i) +
              " Legendre polynomial and its derivative")
    plt.legend()
    plt.grid()
    plt.show()
