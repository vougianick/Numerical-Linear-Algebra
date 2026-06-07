import numpy as np

def dot_product(u, v, n):  # Custom inner-product
    d = u[0] * v[0]
    for k in range(1, n):
        d += (1 / n) * (u[k] - u[k - 1]) * (v[k] - v[k - 1])
    return d

def norm(u, n):  # The norm produced by the custom inner product
    return np.sqrt(dot_product(u, u, n))

N = 5  # Dimension of the vectors (rows)
M = 3  # Number of vectors (columns)
# Save the vector in the form of a matrix U = [u1|u2|u3]
U = np.column_stack((np.array([1.0, 2.0, 3.0, 4.0, 0.0]), np.array([2.0, 3.0, 4.0, 1.0, 1.0]),
                     np.array([0.0, 2.0, 0.0, 4.0, 2.0])))
# Modified G-S algorithm
w = U[:, 0] / norm(U[:, 0], N)
U[:, 0] = w
for i in range(1, M):
    w = U[:, i] - dot_product(U[:, i], U[:, 0], N) * U[:, 0]
    for j in range(1, i):
        w -= dot_product(w, U[:, j], N) * U[:, j]
    U[:, i] = w / norm(w, N)

# Best approximation
x = np.ones(N)
x_s = np.zeros(N)
for i in range(M):
    x_s += dot_product(x, U[:, i], N) * U[:, i]

dis = norm(x_s - x, N)

print("************************************************")
print("The vectors u1, u2, u3 after the G-S process")
print(U)
print("------------------------------------------------")
print("Check the orthogonality")
print("(u1,u2) = {0}, (u1,u3) = {1}, (u2,u3) = {2}".format(dot_product(U[:, 0], U[:, 1], N)
                                                           , dot_product(U[:, 0], U[:, 2], N),
                                                           dot_product(U[:, 1], U[:, 2], N)))
print("------------------------------------------------")
print("Check if the norm of each vector is equal to 1.0")
print("||u1|| = {0}, ||u2|| = {1}, ||u3|| = {2}".format(norm(U[:, 0], N), norm(U[:, 1], N), norm(U[:, 2], N)))
print("------------------------------------------------")
print("Calculate the best approximation of x=(1, 1, 1, 1, 1)^T from the subspace span(u1,u2,u3)")
print("x^ = {}".format(x_s))
print("------------------------------------------------")
print("Calculate the distance of x^ and x with respect to the custom norm")
print("||x^-x|| = {}".format(dis))
print("************************************************")
