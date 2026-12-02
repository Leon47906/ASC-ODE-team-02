import csv

import matplotlib.pyplot as plt

with open("legendre.csv", newline="") as file:
    rows = list(csv.DictReader(file))

x = [float(row["x"]) for row in rows]
fig, (values_ax, slopes_ax) = plt.subplots(1, 2, figsize=(11, 4))

for n in range(6):
    values = [float(row[f"P{n}"]) for row in rows]
    slopes = [float(row[f"dP{n}"]) for row in rows]

    values_ax.plot(x, values, label=f"$P_{n}$")
    slopes_ax.plot(x, slopes, label=f"$P'_{n}$")

values_ax.set_title("Legendre polynomials")
slopes_ax.set_title("First derivatives")

for ax in (values_ax, slopes_ax):
    ax.set_xlabel("x")
    ax.legend()

fig.tight_layout()
fig.savefig("legendre.png", dpi=160)
