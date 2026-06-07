import numpy as np
from numpy import linalg as la

N = 3
L = np.array([[1, 0, 0], [4, 6, 0], [1, 9, 1]])

print(L)
print(la.inv(L))

M = np.zeros((N, N))
I = np.eye(N)

for j in range(N):
    for i in range(j+1):
        M[j, i] = (I[j, i]-np.dot(L[j, :j], M[:j, i])) / L[j, j]

print("-----------------")
print(M)
