import numpy as np
from numpy import linalg as la

A = np.array([[4.0, -1.0, -1.0], [0.0, -1.0, 0.0], [-1.0, -1.0, 4.0]])
b = np.array([4.0, 1.0, 4.0])
N = 3

for i in range(N):
    q = A[i, i]
    b[i] /= q
    for j in range(N):
        A[i, j] /= q

X = np.array([1.0, 0.0, 0.0])
Y = np.ones(N)
TOL = 1e-5
iepan = 0

while True:
    for i in range(N):
       Y[i] = -np.dot(A[i, :i], X[:i]) - np.dot(A[i, i+1:], X[i+1:]) + b[i]
    iepan += 1
    rerror = la.norm(X-Y, np.inf)/la.norm(Y, np.inf)
    if rerror <= TOL:
        break
    else:
       for i in range(N):
           X[i] = Y[i]

print(rerror)
print(Y)
print(iepan)