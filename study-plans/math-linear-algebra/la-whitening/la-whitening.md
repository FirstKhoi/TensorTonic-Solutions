# Whitening Transform

Principal components separate a cloud of observations into uncorrelated coordinates. One coordinate might still have a spread a hundred times larger than another. Whitening puts the varying coordinates on a common scale so that a large natural spread no longer dominates distances.

## Variance and length

Suppose the first two principal coordinates have sample variances 9 and 4. Their standard deviations are 3 and 2. An observation with scores $(6,-2)$ is two standard deviations above the mean in the first direction and one below it in the second. Its whitened coordinates are $(2,-1)$.

Scaling a coordinate by $a$ multiplies its variance by $a^2$. This is why a direction with positive variance $\lambda$ needs the scale

$$
a=\frac{1}{\sqrt{\lambda}}.
$$

## What the covariance should look like

The sample covariance uses feature means and a divisor of $n-1$ for $n$ observations. Its orthonormal eigenvectors give the axes and their eigenvalues give the variances. In these coordinates the covariance is diagonal. Scaling each varying axis to unit variance makes the covariance the identity when all directions survive.

A constant coordinate has no variation to amplify. Directions with eigenvalues at or below $10^{-10}$ are treated as having zero variance here. Their output columns stay zero, so the corresponding diagonal entries of the output covariance are also zero.

## Why the axes need a convention

Reversing an axis preserves variance but reverses all the scores along it. The exercise orders axes by decreasing variance and uses the sign of a largest absolute entry in each eigenvector to orient it. For the direction proportional to $(1,-1)$, either entry can anchor the sign because their magnitudes tie.

The result stays in these eigenvector coordinates. Rotating back can preserve identity covariance while changing the individual values reported for an observation.

## Common mistakes to avoid

- **Scaling the original features separately.** Correlated features can remain correlated after standardization.
- **Assuming uncorrelated means independent.** Whitening removes linear correlations. Nonlinear relationships can remain.