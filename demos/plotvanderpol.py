import matplotlib.pyplot as plt
import numpy as np
data = np.loadtxt(
    '../build/output_demo_vanderpol_adaptive.txt', usecols=(0, 1, 2))


plt.plot(data[:, 0], data[:, 1], label='position')
plt.plot(data[:, 0], data[:, 2], label='velocity')
plt.xlabel('time')
plt.ylabel('value')
plt.title('Van der Pol Oscillator System Time Evolution')
plt.legend()
plt.grid()
plt.show()


plt.plot(data[:, 1], data[:, 2], label='phase plot')
plt.xlabel('position')
plt.ylabel('velocity')
plt.title('Van der Pol Oscillator System Phase Plot')
plt.legend()
plt.grid()
plt.show()
