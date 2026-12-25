# Mean, Median, Mode

A single value can describe the balance point of a dataset, the middle of its sorted values or the most frequent observation. These three ideas of **center** can give different answers even for a handful of numbers.

## How one large value changes the center

Consider the sorted values $2,2,4,6,16$. Their **mean** shares the total equally among all five observations. For $n$ observations $x_1,\ldots,x_n$, that balance point is

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^n x_i.
$$

Here the sum is $30$, so the mean is $6$. Replacing $16$ with $66$ raises the total by $50$ and the mean by $10$. Every value contributes to the mean, even one far outside the main cluster.

The **median** is $4$ in both cases. Moving the largest value farther away leaves the middle position unchanged. For an even number of observations the center lies between two positions. For example, removing the largest observation leaves $2,2,4,6$, whose median is $(2+4)/2=3$.

## When several values are equally common

The **mode** is a value with the highest frequency. In the original five observations, $2$ occurs twice and every other value occurs once. This makes $2$ the unique mode. Counting occurrences also works for unordered categories such as colors, where an average would have no meaning.

For $2,2,5,5$ both $2$ and $5$ are modes. The exercise selects the smaller one, $2$. If every value occurs once, every value ties under this rule.

Negating the data gives $-2,-2,-5,-5$. The frequencies stay the same, but the order reverses, so the selected mode becomes $-5$. The mean and median change sign directly. For a tied mode the selection depends on the order **after** the transformation.

## Choosing a summary

For a budget, the mean lets you recover the total by multiplying by the count. For a typical wait time, the median can be more informative when a few waits last hours. For the most common response to a survey, frequencies matter. Two equally frequent groups can even put the mean and median between groups, where few observations lie.

## Common mistakes to avoid

- **Discarding repeated values.** Each occurrence contributes to the mean and can shift the median.
- **Taking the middle of the original list.** The median depends on numerical order, so rearranging the input must leave it unchanged.
- **Choosing one middle observation.** For an even count, the median can fall between two distinct values.
- **Choosing the first value to reach the highest count.** A smaller value can reach that same count later.