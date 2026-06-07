import numpy as np
#from numpy import linalg as la

N = 500
A = np.diag(4 * np.ones(N)) + np.diag(-1 * np.ones(N - 1), 1) + np.diag(-1 * np.ones(N - 1), -1) + np.diag(
    0.5 * np.ones(N - 2), -2)

b = 2.5 * np.ones(N)
b[0] = 3
b[1] = 2
b[-1] = 3.5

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
print(A)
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

print(x)
