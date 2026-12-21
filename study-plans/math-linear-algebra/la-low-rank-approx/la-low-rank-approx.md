# Low-Rank Approximation

A matrix can contain many entries yet have only a few independent patterns. A low-rank approximation asks how much of that matrix can be represented with a limited number of patterns, and how much accuracy that limit costs.

## One component at a time

In a singular value decomposition, one pair of unit directions contributes the matrix

$$
s_i u_i v_i^{\mathsf T}.
$$

Every column of this contribution is a multiple of $u_i$. Its rank is one when $s_i$ is positive, regardless of how many rows or columns the original matrix has. Combining $r$ such contributions can produce at most $r$ independent column directions.

## Measuring the loss

The **Frobenius norm** measures the size of a matrix by taking the square root of the sum of its squared entries. The singular components are perpendicular when treated as long lists of entries, so their squared sizes add without cross terms.

For the approximation $A_r$ that keeps the largest $r$ singular values, the squared error is

$$
\lVert A-A_r\rVert_F^2=\sum_{i>r}s_i^2.
$$

The Eckart-Young theorem says no matrix of rank at most $r$ has smaller Frobenius error. If the cutoff splits a group of equal singular values, several approximations can be equally good.

## What a rank budget buys

Suppose a diagonal matrix has entries 5, 3 and 1. Its total squared size is 35. A rank-one approximation along the first axis captures 25 of those units, leaving a Frobenius error of $\sqrt{10}$. Keeping the second axis too captures 34 of 35, leaving an error of 1.

The approximation still acts on three input coordinates and produces three output coordinates. The budget limits how many independent patterns survive.

## Common mistakes to avoid

- **Comparing sums of singular values.** Squared error depends on their squares.
- **Discarding original rows or columns.** Each singular component spans the original matrix shape.