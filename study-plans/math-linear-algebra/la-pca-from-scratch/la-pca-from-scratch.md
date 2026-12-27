# PCA from Scratch

Imagine two sensors that respond to the same underlying signal. Their readings may vary widely in each column while most of the variation follows a single line. Principal component analysis (PCA) finds perpendicular axes that capture as much of this variation as possible in a limited number of coordinates.

## Where the axes begin

Consider three observations $(2,4)$, $(3,5)$ and $(4,6)$. The mean observation is $(3,5)$. Relative to this point, the observations are $(-1,-1)$, $(0,0)$ and $(1,1)$. Both features move together, and the centered points lie on a line through the origin.

Centering each feature makes the directions independent of a constant offset in any sensor. Centering each row would erase the shared rise and fall in this example.

## What a principal component measures

For $n$ observations, the sample covariance $C$ collects the dot products of centered feature columns divided by $n-1$. The variance of the data along a unit direction $v$ is

$$
v^{\mathsf T}Cv.
$$

For the three observations the covariance is

$$
C=\begin{pmatrix}1&1\\1&1\end{pmatrix}.
$$

The direction $(1,1)/\sqrt{2}$ has variance 2, while the perpendicular direction has variance zero. The first direction alone gives scores $-\sqrt{2}$, 0 and $\sqrt{2}$. These three numbers describe every displacement along the line.

## Directions and scores

Covariance eigenvectors give the principal directions. Their eigenvalues measure the variance captured by each direction. With $k$ directions, each observation receives $k$ scores, one signed coordinate per axis.

Reversing an axis reverses its scores without changing what it captures. When several retained directions have equal variance, rotating their orthonormal basis within that eigenspace also preserves the variance. Rotating across distinct eigenvalues generally changes how much variance each axis captures.

## Common mistakes to avoid

- **Returning the axes.** An axis describes a feature combination. A score describes an observation.
- **Rescaling every feature automatically.** Standardizing features changes which directions have the greatest variance.