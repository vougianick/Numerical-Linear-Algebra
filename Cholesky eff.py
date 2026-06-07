import numpy as np
import time

start = time.time()

N = 5000
b = np.ones(N)
b[0] = 2
b[-1] = 2

d = 1
B = np.zeros((N, 2))
B[:, 0] = -1 * np.ones(N)
B[0, 0] = 0
B[:, 1] = 3 * np.ones(N)

for i in range(N):
    B[i, d] = B[i, d]
    for k in range(max(0, i - 1), i):
        B[i, d - (i - i)] -= B[i, d - (i - k)] * B[i, d - (i - k)]
    B[i, d] = np.sqrt(B[i, d])
    z = min(N, i + d + 1)
    for j in range(i + 1, z):
        z = max(0, j-d+1)
        B[j, d - j + i] = B[j, d - j + i] / B[i, d]
        for l in range(z, i):
            B[j, d - j + i] -= B[j, d-j+l] * B[i, d-j+l] / B[i, d]

print(B)

x = np.zeros(N)
y = np.zeros(N)

y[0] = b[0] / B[0, 1]
for i in range(1, N):
    z = max(0, i - d)
    y[i] = b[i] / B[i, 1]
    for j in range(z, i):
        y[i] -= (B[i, d - i + j] * y[j]) / B[i, 1]

print(y)

x[-1] = y[-1] / B[-1, 1]
for i in range(2, N + 1):
    z = min(N + 1, N - i + d + 1)
    x[N - i] = y[N - i] / B[N - i, 1]
    for j in range(N - i + 1, z):
        x[N - i] -= B[j, d - j + N - i] * x[j] / B[N - i, 1]

print(x)
end = time.time()
print(end - start)
