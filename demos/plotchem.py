import numpy as np
import matplotlib.pyplot as plt

# columns: t, c1, ..., c5, accepted step size
imp = np.loadtxt("../build/output_oregonator_implicit.txt")
exp = np.loadtxt("../build/output_oregonator_explicit.txt")  # thinned out by the stride

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# concentrations in logarithmic scale (implicit run)
for i in range(5):
    ax[0].semilogy(imp[:, 0], np.abs(imp[:, i + 1]), label=f"c{i + 1}")
ax[0].set(xlabel="t", ylabel="concentration",
          title="Oregonator, implicit Euler + Radau IIA")
ax[0].legend()

# accepted step sizes of both methods
# (the explicit file is thinned, so use the step counts printed by the C++ demo)
ax[1].semilogy(imp[1:, 0], imp[1:, 6], label="implicit Euler + Radau IIA")
ax[1].semilogy(exp[1:, 0], exp[1:, 6], label="Bogacki-Shampine")
ax[1].set(xlabel="t", ylabel="accepted step size", title="Step sizes")
ax[1].legend()

plt.tight_layout()
plt.savefig("oregonator.png", dpi=150)
plt.show()