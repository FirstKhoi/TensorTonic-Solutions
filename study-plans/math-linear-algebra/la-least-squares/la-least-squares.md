# Least Squares Solution

Suppose one instrument reports the values 2, 5 and 8 for the same constant quantity. No single estimate matches all three readings. Least squares chooses an estimate by minimizing the total squared discrepancy across observations.

## Why a residual can be unavoidable

For this example the model matrix $A$ has one column of three ones. Every possible prediction $Ax$ lies on the line of vectors $(x,x,x)$. The closest point on that line to $b=(2,5,8)$ is $(5,5,5)$. Its residual is $(-3,0,3)$.

The residual has zero dot product with the column of ones. Moving the prediction along that column cannot reduce the error. More generally, at the best fit the residual is perpendicular to the whole column space.

$$
A^{\mathsf T}(b-Ax)=0
$$

These are the **normal equations**. Independent columns guarantee a unique minimizer even when the residual is nonzero.

## How QR separates the error

In a reduced factorization $A=QR$, the columns of $Q$ form an orthonormal basis for the prediction space. The coordinates of the observation in that basis are $Q^{\mathsf T}b$. The model's coordinates in the same basis are $Rx$.

The part of $b$ perpendicular to the prediction space cannot be fitted by any choice of $x$. Matching the coordinates inside the space therefore gives the smallest possible error. Since $R$ is square and upper triangular with nonzero diagonal, those coordinates determine one set of coefficients.

## Why this matters numerically

When columns are nearly dependent, small rounding errors can change the fitted coefficients substantially. Forming $A^{\mathsf T}A$ squares the condition number in the Euclidean norm. QR avoids that extra sensitivity.

## Common mistakes to avoid

- **Returning fitted observations.** The number of coefficients equals the number of model columns.
- **Demanding a zero residual.** A minimum can have positive error when the observations lie outside the prediction space.