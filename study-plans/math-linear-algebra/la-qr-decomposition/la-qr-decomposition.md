# QR Decomposition

When two features are correlated, part of the second feature points along the first. QR decomposition expresses the original columns in a new set of perpendicular unit directions. It records both the directions and the amount of each direction needed to rebuild every column.

## What the two factors represent

Let $A$ have $m$ rows and $n$ linearly independent columns, with $m\ge n$. In the **reduced QR decomposition**, $Q$ has shape $m\times n$ and $R$ has shape $n\times n$.

$$
A=QR,\qquad Q^{\mathsf T}Q=I_n
$$

The columns $q_1,\ldots,q_n$ of $Q$ are orthonormal. Their pairwise dot products form the identity matrix $I_n$. In this exercise the basis vectors are **columns**, whereas the earlier Gram-Schmidt exercise supplied vectors as rows.

Each column of $R$ contains the coordinates of the matching column of $A$ in this basis. The first input column needs only $q_1$. The second can use $q_1$ and $q_2$. In general, column $j$ uses only the first $j$ directions, so every entry below the diagonal of $R$ is zero.

## Separating the second column

Consider a matrix with two columns $a_1$ and $a_2$ in three-dimensional space.

$$
A=\begin{pmatrix}
1 & 1 \\
0 & 1 \\
1 & 0
\end{pmatrix}
$$

The first column has length $\sqrt{2}$. Its unit direction is $q_1=(1,0,1)^{\mathsf T}/\sqrt{2}$, and the first diagonal entry is $R_{11}=\sqrt{2}$.

The amount of $a_2$ along $q_1$ is $R_{12}=q_1^{\mathsf T}a_2=1/\sqrt{2}$. Removing that part from the **second column** leaves the residual $u_2$.

$$
u_2=a_2-R_{12}q_1
$$

$$
R_{12}q_1=\begin{pmatrix}1/2\\0\\1/2\end{pmatrix}
$$

Subtracting this projection from the second column gives

$$
u_2=\begin{pmatrix}1/2\\1\\-1/2\end{pmatrix}
$$

The first and third entries of the residual cancel in the dot product with $q_1$. The residual is therefore perpendicular to the first direction. Its length is $R_{22}=\sqrt{3/2}$, and its unit direction is $q_2=u_2/R_{22}$.

The second column of $R$ now tells us how the original feature splits between the two directions.

$$
a_2=R_{12}q_1+R_{22}q_2
$$

## Why the diagonal is positive

Flipping a column of $Q$ and the corresponding row of $R$ leaves their product unchanged. Requiring a positive diagonal fixes that sign choice. Each diagonal entry measures the length of the part of a column that earlier directions could not explain. Full column rank guarantees that this length is positive in exact arithmetic.

For later columns, modified Gram-Schmidt measures each component against the current residual. In floating-point arithmetic this usually preserves orthogonality better than measuring every component against the untouched input column.

## Why QR helps with least squares

For a target vector $b$ of length $m$, the entries of $Q^{\mathsf T}b$ are the coordinates of its projection onto the column space of $A$. The part of $b$ perpendicular to that space cannot be fitted by any choice of the $n$ coefficients in $x$. The remaining problem is the triangular system

$$
Rx=Q^{\mathsf T}b.
$$

This is useful because the last equation contains only the last unknown, and each preceding equation introduces one more.

## When directions nearly coincide

If two directions are almost parallel, removing the shared part leaves a very short residual. Even a tiny rounding error along the first direction can become visible when that residual is scaled to unit length. Checking the overlap again before normalization helps preserve the right angle.

## Common mistakes to avoid

- **Starting a residual from an earlier column** removes information from the wrong feature.
- **Swapping coefficient indices** changes the reconstruction. Each column of $R$ holds the coefficients for the corresponding input column.
- **Checking only reconstruction** can miss a factorization whose columns in $Q$ still overlap.
- **Expecting a square basis** adds unnecessary columns when $m>n$.