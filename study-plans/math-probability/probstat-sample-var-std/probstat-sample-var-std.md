# Sample Variance & Standard Deviation

Two samples can have the same average while their values differ greatly in spread. **Variance** measures squared distances from the center. **Standard deviation** brings that spread back into the units of the observations.

## Why the center matters

If the observations form the entire population, the population mean $\mu$ is known. The variance of those $N$ values is

$$
\sigma^2=\frac{1}{N}\sum_{i=1}^N(x_i-\mu)^2.
$$

With a sample of $n$ observations, the sample mean $\bar{x}$ estimates the unknown center. It minimizes the sum of squared deviations for that particular sample. Measuring distances from this fitted center tends to underestimate the population spread.

## Why one degree of freedom is lost

For $3,5,10$, the mean is $6$. The deviations are $-3,-1,4$. Once you know the first two, the last one has to be $4$ because the deviations sum to zero. This constraint leaves $n-1$ degrees of freedom.

For independent observations drawn from the same distribution with finite variance, **Bessel's correction** makes the sample variance unbiased. Across repeated samples its expected value is the population variance.

$$
s^2=\frac{1}{n-1}\sum_{i=1}^n (x_i-\bar{x})^2
$$

The squared deviations here add to $9+1+16=26$, so $s^2=26/2=13$. Treating those three values as the entire population would instead give $26/3$.

## Returning to the original units

The sample standard deviation is $s=\sqrt{s^2}$, about $3.61$ here. If the measurements were in seconds, variance would be in seconds squared and standard deviation in seconds. Equal observations give zero spread. A single observation leaves no degree of freedom for estimating sample variance.

## Common mistakes to avoid

- **Averaging signed deviations.** Their sum vanishes even when the observations are widely separated.
- **Squaring the observations directly.** Moving the whole sample away from zero would then change the apparent spread.
- **Dividing by the sample size.** For two observations this gives only half the corrected sample variance.
- **Rounding the mean early.** Even a small shift in the center can inflate the estimated variance of closely spaced values.