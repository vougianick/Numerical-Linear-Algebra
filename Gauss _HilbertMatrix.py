import numpy as np
from numpy import linalg as la

N = 5000
A = np.zeros((N, N))
for i in range(1, N + 1):
    for j in range(1, N + 1):
        A[i - 1, j - 1] = 1.0 / (float(i) + float(j) - 1.0)

x_1 = np.zeros(N)
for i in range(1, N + 1):
    x_1[i - 1] = (-1) ** i

b = np.dot(A, x_1)

pvt = [i for i in range(N - 1)]


for l in range(1, N):
    ic = l
    xc = abs(A[l - 1, l - 1])
    for kc in range(l + 1, N + 1):
        cc = abs(A[kc - 1, l - 1])
        if cc > xc:
            ic = kc
            xc = cc
    pvt[l - 1] = ic

    if l - 1 != pvt[l - 1] - 1:
        for j in range(l, N + 1):
            y = A[l - 1, j - 1]
            A[l - 1, j - 1] = A[pvt[l - 1] - 1, j - 1]
            A[pvt[l - 1] - 1, j - 1] = y

    for k in range(l + 1, N + 1):
        A[k - 1, l - 1] = A[k - 1, l - 1] / A[l - 1, l - 1]
        for j in range(l + 1, N + 1):
            A[k - 1, j - 1] = A[k - 1, j - 1] - A[k - 1, l - 1] * A[l - 1, j - 1]

x = np.zeros(N)

for l in range(1, N):

    if pvt[l - 1] != l:
        y = b[l - 1]
        b[l - 1] = b[pvt[l - 1] - 1]
        b[pvt[l - 1] - 1] = y

    for k in range(l + 1, N + 1):
        b[k - 1] = b[k - 1] - A[k - 1, l - 1] * b[l - 1]
    for j in range(N):
        k = N - j
        x[k - 1] = (b[k - 1] - np.dot(A[k - 1, k:], x[k:])) / A[k - 1, k - 1]

print("-------------------------")
print(x_1)
print("-------------------------")
print(x)
print("-------------------------")
print("Relative error")
print(la.norm(x_1 - x, np.inf) / la.norm(x_1, np.inf))
