import numpy as np
from numpy import linalg as la

N = 2
TOL = 1e-8
A = np.array([[1.0, -3.0], [-3.0, 1.0]])

y_old = np.zeros(N)
y_old[0] = 1.0
y_new = np.zeros(N)

while True:
    x = np.dot(la.inv(A), y_old)
    g_old = la.norm(x, np.inf)
    y_new = x / g_old
    y_old = y_new
    x = np.dot(la.inv(A), y_old)
    g_new = la.norm(x, np.inf)
    y_new = x / g_new
    if abs(g_old - g_new)/abs(g_old) < TOL:
        break
    else:
        y_old = y_new
        g_old = g_new

print("(Α^-1 u)_1/u_1 = {}".format(np.dot(la.inv(A), y_new)[0]/y_new[0]))  # this ratio gives the eigenvalue
print("max|λ_i| = {} ".format(la.norm(x, np.inf)))
print("The corresponding eigenvector u_i: {}".format(y_new))
