# Markdown math quick reference

VS Code's built-in Markdown preview uses KaTeX. GitHub uses MathJax. Both support the LaTeX-style notation below without extensions.

**Preview on macOS:** Press `⌘⇧V` to open the preview or `⌘K` then `V` to open it alongside the editor. If equations don't render, check that `markdown.math.enabled` is enabled.

## Inline and display math

Use single dollar signs for math in a sentence. Keep the delimiters next to the expression, without spaces inside them.

```markdown
The model width is $d_{\text{model}}$ and the feed-forward width is $d_{ff} = \frac{8}{3}d_{\text{model}}$.
```

The model width is $d_{\text{model}}$ and the feed-forward width is $d_{ff} = \frac{8}{3}d_{\text{model}}$.

Use double dollar signs on separate lines for a standalone equation. Copy the contents of the example, not the code fences: backticks display the source literally.

```markdown
$$
\alpha_t = \alpha \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}
$$
```

$$
\alpha_t = \alpha \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}
$$

## Notation cheat sheet

Wrap each source snippet in `$...$` or `$$...$$`. Use braces to group multiple characters: `x_t+1` gives $x_t+1$, while `x_{t+1}` gives $x_{t+1}$.

| Meaning | Source | Preview |
| --- | --- | --- |
| Subscript | `x_i` | $x_i$ |
| Superscript | `x^2` | $x^2$ |
| Fraction | `\frac{a}{b}` | $\frac{a}{b}$ |
| Square root | `\sqrt{x}` | $\sqrt{x}$ |
| Summation | `\sum_{i=1}^{n} x_i` | $\sum_{i=1}^{n} x_i$ |
| Product | `\prod_{i=1}^{n} x_i` | $\prod_{i=1}^{n} x_i$ |
| Greek letters | `\alpha \beta \theta \epsilon \lambda \pi` | $\alpha \beta \theta \epsilon \lambda \pi$ |
| Multiplication | `a \times b` | $a \times b$ |
| Dot product | `a \cdot b` | $a \cdot b$ |
| Element-wise product | `A \odot B` | $A \odot B$ |
| Logarithms | `\log_2(x), \ln(x)` | $\log_2(x), \ln(x)$ |
| Cosine | `\cos(\pi t)` | $\cos(\pi t)$ |
| Expectation | `\mathbb{E}[X]` | $\mathbb{E}[X]$ |
| Gradient | `\nabla_\theta L` | $\nabla_\theta L$ |
| Partial derivative | `\frac{\partial L}{\partial x}` | $\frac{\partial L}{\partial x}$ |
| Transpose | `W^\top` | $W^\top$ |
| Estimate | `\hat{m}_t` | $\hat{m}_t$ |
| Norm | `\lVert x \rVert_2` | $\lVert x \rVert_2$ |
| Approximately equal | `\approx` | $\approx$ |
| Infinity | `\infty` | $\infty$ |
| Real-valued matrix | `W \in \mathbb{R}^{m \times n}` | $W \in \mathbb{R}^{m \times n}$ |
| Plain text | `\text{batch size}` | $\text{batch size}$ |
| Scalable parentheses | `\left(\frac{a}{b}\right)` | $\left(\frac{a}{b}\right)$ |

## Multi-line derivations

Inside `aligned`, put `&` before the symbol to align and `\\` at the end of each row except the last.

```markdown
$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^t}
\end{aligned}
$$
```

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^t}
\end{aligned}
$$

## Matrices

Separate columns with `&` and rows with `\\`. Use `bmatrix` for square brackets or `pmatrix` for parentheses.

```markdown
$$
W = \begin{bmatrix}
w_{11} & w_{12} & w_{13} \\
w_{21} & w_{22} & w_{23}
\end{bmatrix}
$$
```

$$
W = \begin{bmatrix}
w_{11} & w_{12} & w_{13} \\
w_{21} & w_{22} & w_{23}
\end{bmatrix}
$$

## Example: resource accounting

```markdown
$$
\begin{aligned}
P &= M + 2VM + 2LM + 12LM^2 \\
A &= BN\left(2V + M + \frac{56}{3}LM + 2LHN\right) \\
\text{Memory (bytes)} &= 16P + 4A
\end{aligned}
$$
```

$$
\begin{aligned}
P &= M + 2VM + 2LM + 12LM^2 \\
A &= BN\left(2V + M + \frac{56}{3}LM + 2LHN\right) \\
\text{Memory (bytes)} &= 16P + 4A
\end{aligned}
$$

## References

- [KaTeX supported functions and visual examples](https://katex.org/docs/supported.html)
- [GitHub: Writing mathematical expressions](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)
- [VS Code: Math formula rendering](https://code.visualstudio.com/docs/languages/markdown#_math-formula-rendering)