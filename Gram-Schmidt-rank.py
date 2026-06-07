import numpy as np
from numpy import linalg as la

N = 3  # Dimension of the vectors (rows)
M = 8  # Number of vectors (columns)

G = np.array([[1.0, 2.0, 3.0, 3.0, 6.0, 4.0, -3.0, 5.0], [3.0, 1.0, -1.0, 4.0, 3.0, 2.0, -4.0, 5.0],
              [1.0, 1.0, 1.0, 2.0, 3.0, 2.0, -2.0, 3.0]])

U = np.zeros((N, N))  #an empty NxN matrix to save the vectors from G-S at most they should be N.

rankG = 1  # The rank of G should at least be 1

# Modified G-S
w = G[:, 0] / la.norm(G[:, 0])
U[:, 0] = w
i = 1
k = 1
while i < M:
    w = G[:, i] - np.inner(G[:, i], U[:, 0]) * U[:, 0]
    for j in range(1, k):
        w -= np.inner(w, U[:, j]) * U[:, j]
    if 1.000001 >= la.norm(w - G[:, i], np.inf) / la.norm(G[:, i], np.inf) >= 0.999999:  # check if uk = 0
        i += 1          # if it is then repeat the process with the next one
        continue
    elif rankG == 3:  # if we find 3 independent vectors stop, that is the maximum rank
        break
    else:              # if the previous 2 are not satisfied then we save the new independent vector and continue
        U[:, k] = w / la.norm(w)
        rankG += 1
        k += 1
        i += 1

rank_G = la.matrix_rank(G)  # verify the rank
A = U[:, :rankG]   #If rank(G)<N then the u vectors are exactly rank(G), the remaining N-rank(G) are zero vectors

print("rank(G) = {}".format(rankG))
# print("---------------------------------------")
# print("The resulting matrix A  \n {}".format(A))
