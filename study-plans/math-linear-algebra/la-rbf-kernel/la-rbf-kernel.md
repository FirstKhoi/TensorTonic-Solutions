# RBF Kernel Matrix

Two observations can be close without being identical. The radial basis function (RBF) kernel turns their distance into a similarity score. A score near one means that the points are close at the scale chosen for the comparison.

## How distance changes similarity

For points separated by Euclidean distance $d$, the similarity is

$$
k=\exp(-\gamma d^2).
$$

Take two points separated by 2 units and choose $\gamma=1/4$. Their similarity is $e^{-1}$, about 0.368. Doubling the distance to 4 makes the squared distance four times larger, so the similarity falls to $e^{-4}$, about 0.018.

Increasing $\gamma$ narrows the neighborhood of points considered similar. The feature units matter too. If one feature is recorded in metres and another in millimetres, their numerical scales can dominate the comparison.

## Reading the matrix

With $n$ observations, each row of the kernel matrix compares one observation with all $n$ observations, including itself. Every diagonal entry is one. Swapping the two points leaves their distance unchanged, so the matrix is symmetric. Duplicate observations give a similarity of one even away from the diagonal.

## A numerical pitfall

The identity

$$
\lVert x-y\rVert^2 =
\lVert x\rVert^2+\lVert y\rVert^2-2x^{\mathsf T}y
$$

relates squared distances to dot products. For nearby points with large coordinates, the terms on the right can be nearly equal in size. Subtraction can lose precision and even produce a tiny negative result. A true squared distance has a lower bound of zero, and a similarity above one signals a numerical problem.

## Common mistakes to avoid

- **Comparing columns.** The matrix indexes observations, regardless of the number of features.
- **Squaring twice.** A sum of squared coordinate differences already represents $d^2$.