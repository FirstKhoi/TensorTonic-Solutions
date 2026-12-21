# Moore-Penrose Pseudoinverse

A rectangular matrix may discard information or map into only part of its output space. The Moore-Penrose pseudoinverse gives a consistent meaning to reversing such a transformation, even when an ordinary inverse cannot exist.

## Choosing among many inputs

Suppose a measurement adds two coordinates, so $A$ is the single row $(1,1)$. The inputs $(6,0)$, $(3,3)$ and $(1,5)$ all produce 6. Every exact solution is of the form $(3+t,3-t)$, with squared length

$$
(3+t)^2+(3-t)^2=18+2t^2.
$$

The shortest solution is $(3,3)$. The pseudoinverse splits any measured total equally between the two coordinates. If an observation cannot be matched exactly, the pseudoinverse selects the shortest input among all those with minimum squared residual.

## Which stretches can be reversed

A singular value $s$ measures how much the matrix stretches a particular input direction. A stretch by 4 can be undone by a stretch of one quarter. A zero stretch erases that coordinate entirely. Choosing zero for an erased coordinate avoids adding length without improving the fit.

Tiny singular values can amplify measurement noise enormously. Here values at or below $10^{-10}$ are treated as zero. This numerical convention gives the pseudoinverse of the matrix with those tiny stretches removed.

## Why the two products differ

For the exact pseudoinverse $A^+$, the product $AA^+$ projects onto the column space and $A^+A$ projects onto the row space. Both projectors are symmetric. They also satisfy

$$
AA^+A=A,\qquad A^+AA^+=A^+.
$$

Together with symmetry these are the four Moore-Penrose conditions. For a rectangular matrix the two projectors even have different sizes.

## Common mistakes to avoid

- **Expecting both products to be identities.** A projection removes directions outside its target space.
- **Keeping the input shape.** A map from $n$ coordinates to $m$ needs a reverse map from $m$ to $n$.