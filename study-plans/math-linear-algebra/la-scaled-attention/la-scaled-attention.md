# Scaled Dot-Product Attention

A query describes what information is needed. A key describes what a particular position can offer, and its value holds the information to be combined. Attention lets each query choose its own weighted average of the available values.

## Why the width matters

A dot product adds one contribution per coordinate. If those contributions are independent with mean zero and variance one, the variance of their sum is the key width $d_k$. Its standard deviation is $\sqrt{d_k}$.

Scaling by that standard deviation keeps typical scores comparable as the width grows. Very large score differences can otherwise concentrate nearly all the weight on one key, even early in training.

## From scores to a weighted average

Suppose one query has scaled scores $\log 3$ and 0 for two keys. Their exponential weights are 3 and 1. Dividing by their total gives probabilities $3/4$ and $1/4$. If the corresponding values are $(4,0)$ and $(0,8)$, the output is

$$
\tfrac34(4,0)+\tfrac14(0,8)=(3,2).
$$

A second query may give the same keys completely different weights. Each query needs its own distribution, so each row sums to one.

## Why shifting scores is safe

Adding 1000 to both scores leaves their relative preference unchanged. Computing the exponentials directly could overflow. Subtracting a common number $c$ from all scores in one row multiplies every exponential by the same factor $e^{-c}$, which cancels during normalization.

Choosing the row maximum makes the largest exponential exactly one and all others at most one. Even if some small terms round to zero, the denominator stays positive for finite scores.

## Following the shapes

With $n$ queries and $m$ keys there are $nm$ scores. Each key must have a corresponding value, but the value width $d_v$ can differ from the key width. Each query produces one vector of length $d_v$.

## Common mistakes to avoid

- **Normalizing across queries.** This makes different queries compete for a key.
- **Scaling by the number of keys.** The number of terms in each dot product is the shared query and key width.