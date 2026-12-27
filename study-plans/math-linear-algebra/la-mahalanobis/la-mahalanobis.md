# Mahalanobis Distance

A deviation of ten units might be routine for one feature and extreme for another. Mahalanobis distance measures a point's displacement from the mean in units of the distribution's own variability. It also accounts for features that tend to move together.

## When features vary independently

Suppose two features have standard deviations 3 and 1 and zero covariance. A point displaced from the mean by $(3,2)$ is one standard deviation away on the first axis and two on the second. Its distance is

$$
d=\sqrt{1^2+2^2}=\sqrt{5}.
$$

The squared contributions are weighted by reciprocal variances. The first variance is 9, so the first squared displacement of 9 contributes just 1.

## What correlation changes

Imagine that two sensors usually rise and fall together. A displacement of $(2,2)$ follows that pattern. A displacement of $(2,-2)$ can be much more surprising even though both have the same Euclidean length.

The covariance matrix $\Sigma$ describes the directions and sizes of this variation. Along each of its orthonormal eigenvectors, the eigenvalue gives the variance. The inverse covariance gives more weight to directions with less variation. With identity covariance, every direction has variance one and the distance reduces to Euclidean distance.

## Interpreting the quadratic form

Write $r=x-\mu$ for the displacement. The vector $y$ satisfying $\Sigma y=r$ represents the displacement weighted by inverse covariance. The squared distance is

$$
d^2=r^{\mathsf T}y.
$$

Positive definiteness guarantees a unique $y$ and a positive squared distance for every nonzero displacement. A direct solve gives the needed weighting without constructing an inverse.

## Common mistakes to avoid

- **Measuring from the origin.** A point at the mean has distance zero regardless of the coordinates of the mean.
- **Reporting the quadratic form directly.** In the example above, the quadratic form gives 5 and the distance is $\sqrt{5}$. Both are dimensionless because the covariance accounts for the units of the features.