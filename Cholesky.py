import numpy as np
import time

start = time.time()

N = 2
b = np.ones(N)
b[0] = 2
b[-1] = 2

L = np.zeros((N, N))
A = np.diag(-1 * np.ones(N - 1), -1) + np.diag(-1 * np.ones(N - 1), 1) + np.diag(2 * np.ones(N))

for i in range(N):
    L[i, i] = np.sqrt(A[i, i] - np.dot(L[i, :i], L[i, :i]))
    for j in range(i + 1, N):
        L[j, i] = (A[j, i] - np.dot(L[j, :i], L[i, :i])) / L[i, i]

print(L)

x = np.zeros(N)
y = np.zeros(N)

y[0] = b[0] / L[0, 0]
for i in range(1, N):
    y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

x[-1] = y[-1] / L[-1, -1]
for i in range(2, N + 1):
    x[N - i] = (y[N - i] - np.dot(L[N - i + 1:, N - i], x[N - i + 1:])) / L[N - i, N - i]

print(x)
end = time.time()
print(end - start)
