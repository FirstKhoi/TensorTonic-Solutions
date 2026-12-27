# Cholesky Decomposition

A covariance matrix records how measurements vary together. When every nonzero linear combination has positive variance, the matrix is positive definite. Cholesky decomposition expresses this structure using one triangular factor and its transpose.

## Why the diagonal matters

A real symmetric matrix $A$ is **positive definite** when $x^{\mathsf T}Ax>0$ for every nonzero $x$. If $A=LL^{\mathsf T}$, the same quantity is a squared length.

$$
x^{\mathsf T}Ax=\lVert L^{\mathsf T}x\rVert_2^2
$$

A triangular factor with nonzero diagonal is invertible, so this length can vanish only for the zero vector. Choosing the positive sign for each diagonal entry makes the lower triangular factor unique.

## Reading the entries as dot products

Each entry of $A$ is a dot product between two rows of $L$. Consider

$$
A=\begin{pmatrix}9&6\\6&8\end{pmatrix}.
$$

The first row of the lower triangular factor has the form $(a,0)$. Its squared length is 9, so $a=3$. To give a dot product of 6 with that row, the second row must begin with 2.

The second row needs squared length 8. Its first coordinate accounts for 4, leaving a **diagonal residual** of 4. The remaining coordinate is therefore 2. The factor is

$$
L=\begin{pmatrix}3&0\\2&2\end{pmatrix}.
$$

## When the factorization fails

If the bottom-right entry of $A$ were 4, the residual would be zero. The two rows of the factor would be dependent. A smaller entry would require a negative squared length. Neither case permits a factor with strictly positive diagonal entries.

## A zero that looks positive

Two identical rows describe the same direction. Once the first row is accounted for, the second should have no squared length left. In floating-point arithmetic, squaring a rounded square root can leave a tiny positive remainder. Comparing it with the original diagonal entry distinguishes roundoff from a genuinely small measurement on a different scale.

## Common mistakes to avoid

- **Checking only the original diagonal.** Positive diagonal entries can still leave a nonpositive residual.
- **Reversing the factors.** Changing their order replaces row dot products with column dot products.