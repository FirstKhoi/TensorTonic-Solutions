# SVD Components

A matrix can stretch different directions by different amounts. The singular value decomposition (SVD) identifies perpendicular input directions whose images are also perpendicular whenever they are nonzero. This description works even when the input and output spaces have different dimensions.

## Following one direction

For a matrix $A$ with $m$ rows and $n$ columns, a right singular vector $v_i$ is a unit vector in the input space. Its image points along the left singular vector $u_i$ when its singular value $s_i$ is positive.

$$
Av_i=s_i u_i
$$

The singular value measures length, so it is nonnegative. The largest one gives the greatest stretch of any unit input. A zero singular value identifies an input direction that disappears.

## What reduced means

Consider a transformation from two coordinates to three.

$$
A=\begin{pmatrix}0&2\\4&0\\0&0\end{pmatrix}
$$

The first input axis maps to the second output axis with length 4. The second maps to the first output axis with length 2. No input can produce a third output coordinate different from zero.

Only two pairs of directions are needed here. In general the reduced factorization keeps $k=\min(m,n)$ pairs, including pairs with zero singular values.

$$
A=U\Sigma V^{\mathsf T}
$$

The $k$ columns of $U$ live in the output space. The $k$ rows of $V^{\mathsf T}$ describe directions in the input space. Each set is orthonormal. The diagonal of $\Sigma$ lists the stretches from largest to smallest.

## Why two answers may look different

Reversing both directions in a pair preserves the mapping. Equal stretches also leave room to choose different orthonormal axes within the tied group, provided the input and output directions stay paired.

## Common mistakes to avoid

- **Counting only positive values.** That count gives the rank, which can be smaller than the number of reduced components.
- **Reading columns of the transposed factor.** Each input direction occupies a row there.