import matplotlib.pyplot as plt
import numpy as np
data = np.loadtxt(
    '../build/output_demo_arenstorf_adaptive.txt', usecols=(0, 1, 3))


plt.plot(data[:, 1], data[:, 2], label='phase plot')
plt.xlabel('position_x')
plt.ylabel('position_y')
plt.title('Arenstorf orbit System Phase Plot')
plt.legend()
plt.grid()
plt.show()
