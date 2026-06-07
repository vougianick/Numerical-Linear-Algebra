import numpy as np

def sgn(z):   # the sign function
    if z < 0:
        return -1
    else:
        return 1

N = 5     # Dimension of the matrix
A = np.diag(4 * np.ones(N)) + np.diag(-1 * np.ones(N - 1), -1) + np.diag(-1 * np.ones(N - 1), 1)
A = np.vstack((A, np.zeros(N)))

b = 2 * np.ones(N)                                    #The matrix A and the vector b of the system Ax=b.
b[0] = 3
b[-1] = 3

# We perform orthogonal triangularization with Householder transformations to solve an equivalent triangular system.
for l in range(1, N):
    a = 0
    for k0 in range(l + 1, N + 1):  # Check if there is a non-zero element on the l-column
        if A[k0 - 1, l - 1] != 0:
            a = 1
    if a == 1:  # if there is one then...
        xx = np.dot(A[l: N, l - 1], A[l: N, l - 1])
        xnorm = (xx + A[l - 1, l - 1] ** 2) ** 0.5  # compute the vector u
        uu = A[l - 1, l - 1] + sgn(A[l - 1, l - 1]) * xnorm
        unorm = (xx + uu ** 2) ** 0.5

        for kk in range(N - l):
            p = N - kk
            A[p, l - 1] = A[p - 1, l - 1] / unorm      # store the vector u on the l column under the diagonal element
        A[l, l - 1] = uu / unorm
        A[l - 1, l - 1] = -sgn(A[l - 1, l - 1]) * xnorm

        for ll in range(l + 1, N + 1):                # we multiply the next columns with Q=I-2uuT
            g = np.dot(A[l - 1: N, ll - 1], A[l: N + 1, l - 1])
            for j in range(l, N + 1):
               A[j - 1, ll - 1] -= 2 * g * A[j, l - 1]

        s = np.dot(b[l - 1:N], A[l:N + 1, l - 1])    # we multiply b with Q=I-2uuT
        for t in range(l, N + 1):
            b[t - 1] = b[t - 1] - 2 * s * A[t, l - 1]
print(A)
x = np.zeros(N)  # Initialize an empty array to store the solution

for j in range(N):  # we solve the triangular system with back-substitution.
    k = N - j
    x[k - 1] = (b[k - 1] - np.dot(A[k - 1, k:], x[k:])) / A[k - 1, k - 1]


print("-------------------------")
print("The solution of Q_1Q_2...Q_NAx=Q_1Q_2...Q_Nb which is equivalent to Ax=b")
print(x)
