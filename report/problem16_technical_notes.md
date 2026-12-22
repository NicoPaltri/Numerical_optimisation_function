# Problem 16 — Technical notes for Assignment 1.1

**Numerical Optimization for Large Scale Problems · Politecnico di Torino · A.Y. 2026/2027**

Working material for the joint report and oral examination. The study covers the tailored parametrization of Problem 16, with two optimization methods, three derivative settings and two starting points at each dimension. Both methods met the prescribed tolerance in all selected runs from the suggested start. The random start exposed two different limitations at $n=10^5$, where all six rows reached their iteration limits.

**Reading guide.** Sections 1–6 derive the formulas and explain the implementation choices. Section 7 reproduces the four definitive CSV files. Sections 8–12 interpret the histories and the figure. Sections 13–14 provide reproduction instructions and short oral answers. Numerical statements below refer to the saved experiments. The earlier parameter trials and the definitive runs have separate timing records.

## 1. Problem definition

The [assignment](../NO4LSP_Assignment_2627-2.pdf), Appendix A.2, equations (1)–(2), specifies the unconstrained problem $\min_{x\in\mathbb R^n}f(x)$ with

$$
f(x)=\sum_{i=1}^{n} i\left[
1-\cos x_i+\gamma_{i-1}(p)\sin x_{i-1}
-\gamma_{i+1}(p)\sin x_{i+1}\right],
$$

$$
\gamma_i(p)=1+\frac{0.5p}{9+i^2}\left(1+0.2(-1)^{p+i}\right),
\qquad i=1,\ldots,n.
$$

For student IDs 370609 and 375239, the penultimate digit of the larger ID gives $p=3$. The smaller ID gives the random seed 370609. The boundary conventions are $x_0=x_{n+1}=0$ and $\gamma_0=\gamma_{n+1}=1$. They supply constants outside the vector of unknowns. In particular, both external sine terms vanish. The suggested initial vector is $\bar x=\mathbf 1_n$ for $n\in\{2,10^3,10^5\}$. In the MATLAB interface, `x0` denotes this initial vector. In the mathematical sum, $x_0$ denotes the left boundary value.

## 2. Mathematical analysis

### 2.1 Collecting the shifted terms

For a fixed $j$, the positive occurrence of $\gamma_j\sin x_j$ comes from $i=j+1$, with weight $j+1$, provided $j<n$. Its negative occurrence comes from $i=j-1$, with weight $-(j-1)$, provided $j>1$. Thus

$$
b_j=\gamma_j\big[(j+1)\mathbf 1_{\{j<n\}}-(j-1)\mathbf 1_{\{j>1\}}\big]
=\begin{cases}
2\gamma_j,&1\le j<n,\\
-(n-1)\gamma_n,&j=n.
\end{cases}
$$

The first coefficient is $2\gamma_1$ because only $i=2$ contributes. At $n=2$ there is no interior index. Direct expansion gives $b_1=2(1.18)=2.36$ and $b_2=-(1+1.2/13)$. This checks the sign and the missing factor of two at the right boundary. For $p=3$, the numerator of $\gamma_j-1$ is $1.8$ for odd $j$ and $1.2$ for even $j$, over the denominator $9+j^2$.

The collected objective is separable,

$$
f(x)=\sum_{j=1}^n\phi_j(x_j),\qquad
\phi_j(t)=j(1-\cos t)+b_j\sin t.
$$

No product couples distinct coordinates. Differentiating each term gives

$$
g_j(x)=j\sin x_j+b_j\cos x_j,\qquad
d_j(x)=j\cos x_j-b_j\sin x_j,\qquad
H(x)=\operatorname{diag}(d_1,\ldots,d_n).
$$

All mixed partial derivatives vanish. Individual diagonal entries can be positive, zero or negative, so diagonality alone does not ensure a descent direction.

### 2.2 Minima, periodicity and conditioning

Let $R_j=\operatorname{hypot}(j,b_j)=\sqrt{j^2+b_j^2}$ and $\theta_j=\operatorname{atan2}(b_j,j)$. Then

$$
\phi_j(t)=j-R_j\cos(t+\theta_j),\qquad
x_j^\star=-\theta_j+2\pi m_j,\quad m_j\in\mathbb Z.
$$

Every combination of these coordinates is a global minimizer. At a stationary point, an odd multiple of $\pi$ in any phase gives a negative curvature in that coordinate. A small gradient therefore merits a curvature check. The minimum value has two equivalent expressions,

$$
f_{\min}=\sum_j(j-R_j)=-\sum_j\frac{b_j^2}{j+R_j}.
$$

The second avoids cancellation when $R_j$ is close to $j$. For any chosen representative, the gap equals $\sum_j 2R_j\sin^2((x_j-x_j^\star)/2)$. It is nonnegative in exact arithmetic. Tiny negative gaps in the trial CSVs arise when separately rounded objective values are subtracted. Coordinate errors are compared modulo $2\pi$ using $\operatorname{atan2}(\sin e_j,\cos e_j)$ for $e_j=x_j-x_j^\star$.

At a minimum $H^\star=\operatorname{diag}(R_j)$ and $\kappa_2(H^\star)=\max_j R_j/\min_j R_j$. The minimum curvature remains of order one. With $b_n=-(n-1)\gamma_n$, the last curvature grows as $\sqrt{2}\,n$. The local condition number therefore grows linearly with dimension. The formula gives approximately 1.12, 551 and 55,175 for the three dimensions. These are local curvature ratios. Elsewhere the Hessian may be indefinite or singular.

## 3. Implementation

The main interface is `[f,g,H,x0,d,change] = assignment_function2(n)`. The first four outputs provide the scalar objective, gradient handle, sparse Hessian handle and suggested starting point. The fifth returns the diagonal as a vector. The sixth evaluates $f(y)-f(x)$ directly. The shared function `problem16_coefficients` creates $j$ and $b$ once per handle construction. Vector inputs are treated as columns. The implementation uses $2\sin^2(t/2)$ for $1-\cos t$ to preserve small objective contributions near zero.

| Operation | Representation | Time | Working memory |
|---|---|---:|---:|
| Build coefficients, evaluate objective or gradient | Elementwise operations and a scalar reduction where needed | $O(n)$ | $O(n)$ |
| Evaluate the Hessian diagonal or apply it to a vector | One vector or an elementwise product | $O(n)$ | $O(n)$ |
| Form the optional Hessian matrix | `spdiags` with at most $n$ nonzeros | $O(n)$ | $O(n)$ |
| Form either search direction | Vector arithmetic, norms and inner products | $O(n)$ | $O(n)$ |
| Evaluate a structured FD stencil | A fixed number of vector operations | $O(n)$ | $O(n)$ |

For $K$ accepted iterations and $B$ total backtracking reductions, the principal work is $O(n(1+K+B))$, with a possible final failed search. Each trial evaluates the objective. A borderline stable Armijo check adds another linear pass. Preallocated scalar histories require $O(k_{\max})$ storage. The normal total memory requirement is $O(n+k_{\max})$. Retaining a full trajectory adds $O(nK)$ storage and is reserved for the two-dimensional paths.

### Shared solver conventions

Both solvers return `x`, `fval`, `gradnorm`, `iterations`, `maxIterations`, `exitflag`, `terminationReason` and `history`. State histories include the initial value and norm. Step histories contain the actual displacement norm, accepted step length and number of reductions for each accepted step. Newton also records `tau`. Fletcher–Reeves (FR) records the proposed `beta` and the logical `restart`. The optional `xseq` contains the full path.

| Flag | Interpretation |
|---:|---|
| 1 | The Euclidean norm of the gradient supplied to the solver met the tolerance. |
| 0 | The outer iteration budget was exhausted. |
| −1 | Invalid derivative data or a nonfinite objective or gradient prevented progress. |
| −2 | The solver could not obtain a finite descent direction. |
| −3 | The line search exhausted the permitted trials. |

The gradient test precedes the iteration-limit test. A successful last step is therefore recognized. Nonfinite trial values are rejected during backtracking. The current iterate is updated only after the new gradient norm is finite. A failed trial leaves the last accepted state available for diagnosis.

### Validation already performed

The tests compare the separable objective with the original indexed sum, including $n=2$ and $n=7$. The small-dimensional reference uses complex-step first derivatives and centered differences of those references for Hessian columns. A separate check extracts sine amplitudes by probing the original objective at $\pm(\pi/2)e_j$. The solver tests use simple quadratics, a negative-curvature example for Newton, a restart example for FR, and checks of Armijo acceptance, stopping and failure handling. The dedicated FD test covers three points at $n=2,7,1000,100000$. These checks are distinct from the timed solver runs in Section 7.

## 4. Modified Newton

### 4.1 Direction and curvature correction

The quadratic model has linear term $g_k^Tp$ and quadratic term $\tfrac12 p^TB_kp$. For a positive definite $B_k$, its minimizer satisfies $B_kp_k=-g_k$. Here the diagonal entries $d_{k,j}$ are available explicitly, including in the FD cases. For a prescribed margin $\delta>0$ the implementation uses

$$
m_k=\min_j d_{k,j},\qquad \tau_k=\max(0,\delta-m_k),\qquad
p_{k,j}=-\frac{g_{k,j}}{d_{k,j}+\tau_k}.
$$

This is the smallest nonnegative uniform shift satisfying $\lambda_{\min}(B_k)\ge\delta$. When $m_k\ge\delta$, the original curvature is retained. Otherwise the implementation evaluates $(d_{k,j}-m_k)+\delta$ so that the smallest corrected entry is represented directly by $\delta$. No factorization is required. In exact arithmetic,

$$
g_k^Tp_k=-\sum_j\frac{g_{k,j}^2}{d_{k,j}+\tau_k}<0\quad\text{for }g_k\ne0.
$$

The code checks this inequality numerically. A uniform shift changes every coordinate, so a single strongly negative entry may damp steps even in directions of positive curvature.

### 4.2 Backtracking and choice of parameters

Both methods start each search at $\alpha_0=1$, then try $\alpha=\rho^\ell$ for $\ell=0,\ldots,30$. A finite trial that changes the stored point must satisfy

$$
f(x_k+\alpha p_k)\le f(x_k)+c_1\alpha g_k^Tp_k.
$$

The last allowed reduction is tested. For Newton, a full step permits fast local convergence when the shift vanishes. The common choices $c_1=10^{-4}$ and $\rho=0.5$ require a modest fraction of the predicted decrease and halve the step after rejection. The tolerance $10^{-8}$ is absolute and uses the Euclidean norm. Newton kept a budget of 300 iterations.

The [Newton trials](../results/problem16_newton_diag.csv) used the suggested start and exact derivatives. Each cell below gives accepted steps and the final gradient norm.

| $n$ | $\delta=10^{-6}$ | $\delta=1$ |
|---:|---:|---:|
| 2 | 5 / 1.01e−13 | 4 / 1.11e−16 |
| 1000 | 6 / 2.20e−9 | 4 / 4.50e−9 |
| 100000 | 6 / 2.20e−9 | 5 / 5.36e−14 |

Both choices succeeded. With the smaller margin, a large direction can move through many periods and reach a distant equivalent minimizer. The two-dimensional preliminary run exhibited this behavior. The unit margin kept the plotted trajectory local, reduced the iteration count in all three trials, and lies below the minimum curvature at the analytical solution. At $n=1000$ the smaller margin actually gave the smaller final norm. The selection of $\delta=1$ was based on step control and convergence within tolerance. The study made no claim of optimal tuning.

## 5. Fletcher–Reeves

### 5.1 Recurrence and safeguards

With $g_k$ equal to the gradient supplied to the solver, set $p_0=-g_0$. After an accepted step $x_{k+1}=x_k+\alpha_kp_k$, evaluate $g_{k+1}$ and check termination. If another direction is required, form

$$
\beta_{k+1}^{FR}=\left(\frac{\|g_{k+1}\|_2}{\|g_k\|_2}\right)^2,\qquad
p_{k+1}=-g_{k+1}+\beta_{k+1}^{FR}p_k.
$$

Taking the ratio before squaring avoids separately squaring two potentially extreme norms. The previous norm was above tolerance. If the proposed slope is nonfinite or nonnegative, the solver resets $p_{k+1}=-g_{k+1}$ and checks descent again. The initial coefficient is stored as zero. Restart counts refer to accepted steps. No Hessian enters the recurrence.

Armijo controls function decrease. It does not impose a Wolfe curvature condition on the next directional derivative. For this reason the implementation checks the direction after every update. The restart protects individual searches and gives no general guarantee that the iteration budget suffices.

### 5.2 Parameter trials and the direct Armijo failures

The [FR trial log](../results/problem16_fletcher_reeves.csv) records the following runs at fixed $c_1=10^{-4}$, tolerance $10^{-8}$ and 30 allowed reductions. All trials started at $\bar x$. The definitive times in Section 7 come from the checkpointed study.

| $n$ | Budget | $\rho$ | Armijo evaluation | Steps | Restarts | Final gradient norm | Outcome |
|---:|---:|---:|---|---:|---:|---:|---|
| 2 | 300 | 0.5 | Direct | 39 | 0 | 9.42e−9 | Tolerance |
| 1000 | 300 | 0.5 | Direct | 300 | 0 | 3.13e−1 | Limit |
| 1000 | 12000 | 0.5 | Direct | 1071 | 13 | 3.12e−6 | Search failed |
| 1000 | 12000 | 0.2 | Direct | 1743 | 36 | 1.47e−6 | Search failed |
| 1000 | 30000 | 0.5 | Stable | 1707 | 0 | 9.98e−9 | Tolerance |
| 100000 | 300 | 0.5 | Direct | 300 | 0 | 7.43e2 | Limit |
| 100000 | 12000 | 0.5 | Direct | 7695 | 0 | 1.14e−2 | Search failed |
| 100000 | 12000 | 0.2 | Direct | 5000 | 306 | 1.18e−3 | Search failed |
| 100000 | 30000 | 0.5 | Stable | 19879 | 0 | 9.99e−9 | Tolerance |

The direct runs with a budget of 12000 stopped before the limit. At $n=1000$, the final reported gap was about $-1.14\cdot10^{-13}$ in both failed searches, while the gradient norms remained above $10^{-6}$. The objective alone could no longer distinguish the required accuracy reliably. Reducing $\rho$ to 0.2 did not resolve this difficulty.

### 5.3 Stable objective difference

Let $y=x+\alpha p$, $m_j=(x_j+y_j)/2$ and $s_j=(y_j-x_j)/2$. The sine and cosine subtraction identities give

$$
f(y)-f(x)=\sum_j 2\sin(s_j)\big[j\sin(m_j)+b_j\cos(m_j)\big].
$$

When the direct Armijo residual is within 16 floating-point spacings at $\max(|f(x)|,|f(y)|)$, the stable option compares this sum to $c_1\alpha g^Tp$. It avoids subtracting two rounded totals. The threshold selects the evaluation formula and gives no extra allowance in the acceptance inequality. The identity still involves rounding of the trial coordinates and a sum of signed contributions.

The final FR configuration uses the direct comparison at $n=2$ and the stable option at the two larger dimensions. The successful large runs changed both the budget and the evaluation of borderline comparisons. The earlier failures and the dedicated rounded-objective test support cancellation as a relevant mechanism. They do not isolate every source of error along a long trajectory.

## 6. Finite differences

### 6.1 Structured centered stencils

The laboratory notes introduce centered gradients in equation (37), diagonal second differences in (38), the Jacobian of the gradient in Exercise 6.4 and structure-aware implementations in Exercise 6.6. The supplied `findiff_grad.m` and `findiff_Hess.m` illustrate the scalar formulas. A coordinatewise implementation that evaluates the entire sum for each perturbation would cost $O(n^2)$ even for the gradient alone. The separable structure makes every required stencil local.

Let $h_g$ and $h_H$ denote independent gradient and Hessian steps, each selected from $\{10^{-12},10^{-8},10^{-4}\}$. At $t=x_j$ the literal centered gradient is

$$
G_j(t;h_g)=\frac{\phi_j(t+h_g)-\phi_j(t-h_g)}{2h_g}.
$$

**Case A** supplies the exact gradient. Newton differentiates it with a centered stencil,

$$
D_j^A(t;h_H)=\frac{g_j(t+h_H)-g_j(t-h_H)}{2h_H}.
$$

Since $g_j$ depends only on $x_j$, two evaluations of the gradient vector at $x\pm h_H\mathbf1$ recover all diagonal entries. The actual code evaluates this difference directly. FR has no Hessian input and therefore follows the exact-gradient path in this case.

**Case B** supplies $G$ and, for Newton, the objective-based second difference

$$
D_j^B(t;h_H)=
\frac{\phi_j(t+h_H)-2\phi_j(t)+\phi_j(t-h_H)}{h_H^2}.
$$

This choice lets the two steps vary independently. FR requests only the first output. Both the literal and the stable implementations are vectorized and linear in time and memory. No dense matrix or per-coordinate sum over all variables is required.

### 6.2 Stable evaluation and its pedagogical limitation

Expanding the two shifted values through the addition formulas yields

$$
\phi_j(t+h)-\phi_j(t-h)=2\sin h\,[j\sin t+b_j\cos t],
$$

$$
\phi_j(t+h)-2\phi_j(t)+\phi_j(t-h)
=4\sin^2(h/2)\,[j\cos t-b_j\sin t].
$$

Consequently the centered weights relative to the exact derivatives are

$$
w_1(h)=\frac{\sin h}{h}=1-\frac{h^2}{6}+O(h^4),\qquad
w_2(h)=\left(\frac{\sin(h/2)}{h/2}\right)^2
=1-\frac{h^2}{12}+O(h^4).
$$

In exact arithmetic $G_j=w_1(h_g)g_j$ and $D_j^B=w_2(h_H)d_j$. The direct gradient difference in case A also satisfies $D_j^A=w_1(h_H)d_j$ in exact arithmetic. The implementation uses the weights explicitly only for the objective-based formulas in case B. It multiplies the coefficients $j,b_j$ by each weight before evaluating the trigonometric terms. This ordering can give a slightly different floating-point result from scaling an already evaluated gradient.

**Issue to discuss with the examiner.** For this particular objective, algebraic simplification makes the stable formulas look like analytical derivatives multiplied by scalars. The assignment requires structured finite differences. A reader expecting literal evaluations at perturbed coordinates may question whether a precomputed trigonometric weight meets that pedagogical goal. The justification is the derivation from the two objective stencils above, including the finite-$h$ factors. The exact derivative handles are unnecessary in case B. The validation suite checks this by supplying an exact-gradient callback that would raise an error if evaluated. It also checks the sign and size of the leading truncation terms at $10^{-4}$. The literal option remains available via `stable=false`. The stable option exploits knowledge of the trigonometric basis and cannot be transferred unchanged to an arbitrary objective. Acceptance of this interpretation is a teaching judgment that the numerical tests cannot settle.

The stable Armijo difference and the FD reformulation both subtract trigonometric values algebraically before summation. Armijo compares two actual iterates at an arbitrary displacement. The stencils use prescribed symmetric offsets and include division by $2h$ or $h^2$.

### 6.3 Evidence for the step choice

Centered truncation is second order for these smooth terms. For literal evaluations, rounded values are subtracted before division. With unit roundoff $u$ and a local evaluation scale $M$, typical absolute error contributions are of order $uM/h$ and $uM/h^2$. The scale varies by coordinate. For case A the first-difference estimate uses the scale of the gradient values. The bounds explain why a smaller $h$ can degrade the approximation.

The [validation CSV](../results/problem16_fd_validation.csv) contains 180 measurements. The points are $\mathbf1$, $(\sin j)_{j=1}^n$ and $\mathbf0$. The following entries are the largest relative infinity-norm errors across those three points at $n=100000$, computed separately for each quantity. Each error is $\|v-v_{\mathrm{ref}}\|_\infty/\|v_{\mathrm{ref}}\|_\infty$. The diagonal is compared as a vector.

| $h$ | Literal $G$ | Stable $G$ | Direct $D^A$ | Literal $D^B$ | Stable $D^B$ |
|---:|---:|---:|---:|---:|---:|
| $10^{-4}$ | 1.668e−9 | 1.667e−9 | 1.667e−9 | 3.751e−8 | 8.333e−10 |
| $10^{-8}$ | 1.511e−8 | 0 | 1.919e−8 | 3.699 | 0 |
| $10^{-12}$ | 1.219e−4 | 0 | 1.606e−4 | 3.515e8 | 0 |

At the two smaller steps both stable weights round to one in the tested double-precision implementation. Zero records agreement with the floating-point reference. It does not imply zero mathematical truncation error. At $10^{-4}$ the relative biases are resolvable and agree with the expansions. This step gave successful suggested-start runs, avoids the most severe cancellation in the literal comparison and makes the FD nature of the discretization observable. It was retained for every active FD column in Tables 3 and 4.

The [suggested-start log](../results/problem16_fd_attempts.csv) has 54 rows, including 6 exact references and 48 FD configurations. The 27 distinct checkpoints reflect repeated FR cases and stencil weights that coincide in double precision. A reused row inherits the source run's elapsed time. The literal comparison is derivative-validation evidence. The reported optimizer trajectories use the selected structured formulation.

## 7. Experimental results

The four tables below reproduce the definitive CSV headers, row order and cell values. Times are elapsed solver seconds. A period in a header belongs to the original CSV. `true` denotes an exact derivative, `FD` a finite difference, `-` an unused step for an exact quantity and `N/A` an inapplicable field or an unavailable order. The `NaN` values of `delta` in Table 2 indicate that FR has no shift. The column `grad.norm` contains the norm used by the stopping test. The separate diagnostic files record the exact norm evaluated after termination.

### 7.1 Table 1 — Exact derivatives, suggested start

[Definitive Table 1](../results/problem16_table1.csv)

| method | n | grad.norm | iters | max.iters | result (brief.desc.) | rate of conv. (exp.) | time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Modified Newton | 2 | 1.11022302462516e-16 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.014254875 |
| Fletcher-Reeves | 2 | 9.42282843010999e-09 | 39 | 300 | Gradient tolerance satisfied | N/A | 0.0136498333333333 |
| Modified Newton | 1000 | 4.504730791138e-09 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.0124739583333333 |
| Fletcher-Reeves | 1000 | 9.98066695276666e-09 | 1707 | 30000 | Gradient tolerance satisfied | N/A | 0.333983458333333 |
| Modified Newton | 100000 | 5.36384811017783e-14 | 5 | 300 | Gradient tolerance satisfied | 2.91158 | 0.0101172083333333 |
| Fletcher-Reeves | 100000 | 9.99009989285719e-09 | 19879 | 30000 | Gradient tolerance satisfied | N/A | 228.806269666667 |

All six runs satisfied the absolute tolerance. Newton required four, four and five steps. FR required 39, 1707 and 19879. At $n=2$ the two recorded times are close, with FR marginally faster in this sample despite taking more steps. At $n=100000$ the larger FR iteration count and repeated objective evaluations dominate the measured time. The estimate 2.91158 comes from only five Newton displacements and needs the qualification in Section 8.

### 7.2 Table 2 — Fixed optimizer configurations

[Definitive Table 2](../results/problem16_table2.csv)

| method | n | kmax | tolgrad | c1 | rho | btmax | delta | armijo | restart | alpha0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Modified Newton | 2 | 300 | 1e-08 | 0.0001 | 0.5 | 30 | 1 | direct | N/A | 1 |
| Fletcher-Reeves | 2 | 300 | 1e-08 | 0.0001 | 0.5 | 30 | NaN | direct | non-descent or nonfinite slope | 1 |
| Modified Newton | 1000 | 300 | 1e-08 | 0.0001 | 0.5 | 30 | 1 | direct | N/A | 1 |
| Fletcher-Reeves | 1000 | 30000 | 1e-08 | 0.0001 | 0.5 | 30 | NaN | stable | non-descent or nonfinite slope | 1 |
| Modified Newton | 100000 | 300 | 1e-08 | 0.0001 | 0.5 | 30 | 1 | direct | N/A | 1 |
| Fletcher-Reeves | 100000 | 30000 | 1e-08 | 0.0001 | 0.5 | 30 | NaN | stable | non-descent or nonfinite slope | 1 |

Both methods use the same gradient tolerance and Armijo constants. The Newton margin is fixed across all dimensions. The larger FR budget and the stable comparison were chosen during the exact-derivative trials. The selected values were then held fixed across derivative cases and starts. The code counts reductions from zero, so a budget of 30 permits up to 31 candidate evaluations including the full step.

### 7.3 Table 3 — Finite differences, suggested start

[Definitive Table 3](../results/problem16_table3.csv)

| method | n | ∇f | h∇ | Hf | hH | grad.norm | iters | max.iters | result (brief.desc.) | rate of conv. (exp.) | time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Modified Newton | 2 | true | - | FD | 1e-04 | 2.48253415324727e-16 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.00228904166666667 |
| Fletcher-Reeves | 2 | true | - | N/A | N/A | 9.42282843010999e-09 | 39 | 300 | Gradient tolerance satisfied | N/A | 0.0136498333333333 |
| Modified Newton | 2 | FD | 1e-04 | FD | 1e-04 | 1.11022302462516e-16 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.007105875 |
| Fletcher-Reeves | 2 | FD | 1e-04 | N/A | N/A | 8.88333710464252e-09 | 39 | 300 | Gradient tolerance satisfied | N/A | 0.008501 |
| Modified Newton | 1000 | true | - | FD | 1e-04 | 7.25049427189635e-09 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.00387954166666667 |
| Fletcher-Reeves | 1000 | true | - | N/A | N/A | 9.98066695276666e-09 | 1707 | 30000 | Gradient tolerance satisfied | N/A | 0.333983458333333 |
| Modified Newton | 1000 | FD | 1e-04 | FD | 1e-04 | 3.13306778215145e-09 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.00372566666666667 |
| Fletcher-Reeves | 1000 | FD | 1e-04 | N/A | N/A | 9.77860692228013e-09 | 1646 | 30000 | Gradient tolerance satisfied | N/A | 0.299886458333333 |
| Modified Newton | 100000 | true | - | FD | 1e-04 | 5.82922067808775e-14 | 5 | 300 | Gradient tolerance satisfied | 2.91158 | 0.015312 |
| Fletcher-Reeves | 100000 | true | - | N/A | N/A | 9.99009989285719e-09 | 19879 | 30000 | Gradient tolerance satisfied | N/A | 228.806269666667 |
| Modified Newton | 100000 | FD | 1e-04 | FD | 1e-04 | 5.16668977722968e-14 | 5 | 300 | Gradient tolerance satisfied | 2.91158 | 0.0197875416666667 |
| Fletcher-Reeves | 100000 | FD | 1e-04 | N/A | N/A | 9.98929247506666e-09 | 18708 | 30000 | Gradient tolerance satisfied | N/A | 220.488256708333 |

For each dimension, the first pair is case A and the second pair is case B. All 12 rows passed both the solver test and the subsequent exact-gradient check. At $10^5$, Newton B reports $5.17\cdot10^{-14}$ internally while the exact norm is $1.46\cdot10^{-11}$. The separate evaluation matters even with accurate stencils because the weighted terms nearly cancel at a minimizer. FR B used 18708 steps compared with 19879 in A. Perturbations in the recurrence and the discrete backtracking decisions can change a long path. A single such difference is insufficient to conclude that approximate gradients systematically accelerate FR.

### 7.4 Table 4 — Random start, all derivative configurations

[Definitive Table 4](../results/problem16_table4.csv)

| method | n | ∇f | h∇ | Hf | hH | grad.norm | iters | max.iters | result (brief.desc.) | rate of conv. (exp.) | time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Modified Newton | 2 | true | - | true | - | 4.97492907041199e-13 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.0195846666666667 |
| Fletcher-Reeves | 2 | true | - | N/A | N/A | 6.09167219050564e-09 | 77 | 300 | Gradient tolerance satisfied | N/A | 0.028204 |
| Modified Newton | 2 | true | - | FD | 1e-04 | 8.6565395658058e-13 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.00668995833333333 |
| Fletcher-Reeves | 2 | true | - | N/A | N/A | 6.09167219050564e-09 | 77 | 300 | Gradient tolerance satisfied | N/A | 0.028204 |
| Modified Newton | 2 | FD | 1e-04 | FD | 1e-04 | 3.20780802149853e-13 | 4 | 300 | Gradient tolerance satisfied | N/A | 0.00361895833333333 |
| Fletcher-Reeves | 2 | FD | 1e-04 | N/A | N/A | 9.07384723408387e-09 | 74 | 300 | Gradient tolerance satisfied | N/A | 0.0105315416666667 |
| Modified Newton | 1000 | true | - | true | - | 3.40394213052764e-10 | 18 | 300 | Gradient tolerance satisfied | N/A | 0.00875154166666667 |
| Fletcher-Reeves | 1000 | true | - | N/A | N/A | 9.92436153026867e-09 | 2127 | 30000 | Gradient tolerance satisfied | N/A | 1.07335791666667 |
| Modified Newton | 1000 | true | - | FD | 1e-04 | 3.50826918215532e-10 | 18 | 300 | Gradient tolerance satisfied | N/A | 0.0151584583333333 |
| Fletcher-Reeves | 1000 | true | - | N/A | N/A | 9.92436153026867e-09 | 2127 | 30000 | Gradient tolerance satisfied | N/A | 1.07335791666667 |
| Modified Newton | 1000 | FD | 1e-04 | FD | 1e-04 | 3.35780332604108e-10 | 18 | 300 | Gradient tolerance satisfied | N/A | 0.00829866666666667 |
| Fletcher-Reeves | 1000 | FD | 1e-04 | N/A | N/A | 9.95889691443637e-09 | 2121 | 30000 | Gradient tolerance satisfied | N/A | 1.01641258333333 |
| Modified Newton | 100000 | true | - | true | - | 3.40188769768494e-07 | 300 | 300 | Maximum iterations reached | N/A | 0.751894041666667 |
| Fletcher-Reeves | 100000 | true | - | N/A | N/A | 8.86320174175223 | 30000 | 30000 | Maximum iterations reached | N/A | 1403.81264483333 |
| Modified Newton | 100000 | true | - | FD | 1e-04 | 2.15294060052281e-07 | 300 | 300 | Maximum iterations reached | N/A | 1.267517125 |
| Fletcher-Reeves | 100000 | true | - | N/A | N/A | 8.86320174175223 | 30000 | 30000 | Maximum iterations reached | N/A | 1403.81264483333 |
| Modified Newton | 100000 | FD | 1e-04 | FD | 1e-04 | 2.17533175621571e-07 | 300 | 300 | Maximum iterations reached | N/A | 0.948578208333333 |
| Fletcher-Reeves | 100000 | FD | 1e-04 | N/A | N/A | 9.51951515465949 | 30000 | 30000 | Maximum iterations reached | N/A | 1299.94271370833 |

Within each dimension, the three pairs are exact, A and B. FR uses the same exact-gradient trajectory in the first two pairs. The 18 rows correspond to 15 distinct numerical runs. All 12 rows at $n=2$ and $1000$ converged. The six remaining rows represent five distinct runs that exhausted their budgets. The two large FR runs overlapped in wall-clock time, so their elapsed seconds include competition for computing resources. They should not be added to estimate the wall time of the batch or used as a controlled speed comparison.

## 8. Experimental convergence order

The [common estimator](../matlab_file/experimental_order.m) follows equation (53) of the Laboratory Notes. Set $s_k=\|x_k-x_{k-1}\|_2$. When the solution is unknown, successive displacements provide a proxy for errors in a sufficiently regular asymptotic regime. The local estimate is

$$
q_k=\frac{\log(s_{k+1}/s_k)}{\log(s_k/s_{k-1})}.
$$

The implementation differences the logarithms to avoid forming extreme ratios. It examines the last five displacements and computes three local estimates. The following safeguards are implementation choices.

1. At least five steps are required. Nonfinite steps and steps at or below $32\,\mathrm{eps}(\max(1,\|x_{\mathrm{final}}\|_\infty))$ invalidate the window.
2. All four successive log differences must be smaller than $-\sqrt{\mathrm{eps}}$. This excludes flat or increasing segments and unstable denominators.
3. The largest deviation from the median must be at most 20% of that median. The reported estimate is the median. A failed optimizer run has no reported convergence order.

Four-step Newton histories at $n=2$ and $1000$ in Table 1 are too short. The exact Newton history at $n=100000$ yields approximately 2.45, 2.91 and 3.00, giving 2.91158 after export. Its first step used a shift, so even this short window contains a transition. FR often has nonmonotone displacements despite decreasing objective values. The random-start Newton runs at $n=1000$ have enough steps but inconsistent terminal estimates. A missing order is compatible with successful termination.

### Why local cubic convergence is possible

Choose a nearby representative $x_j^\star$ and let $e_j=x_j-x_j^\star$. The phase form gives $g_j=R_j\sin e_j$ and $d_j=R_j\cos e_j$. For an unshifted exact Newton step accepted with $\alpha=1$,

$$
e_j^+=e_j-\tan e_j=-\frac{e_j^3}{3}+O(e_j^5).
$$

The quadratic error term vanishes because the third derivative of each objective component is zero at its minimum. For fixed $n$, sufficiently close to a minimizer, all curvatures exceed the chosen margin and the full exact step has this cubic local behavior. This explains why an estimate near three is plausible. It does not establish a global rate.

With a fixed FD step, the idealized case A update replaces $\tan e_j$ by $\tan e_j/w_1(h_H)$. In B the factor is $w_1(h_g)/w_2(h_H)$. Writing the factor as $c$ gives $e_j^+=(1-c)e_j-ce_j^3/3+O(e_j^5)$. A small linear term can eventually dominate. The equal rounded estimates in Tables 1 and 3 therefore describe the observed window and cannot establish identical limiting orders.

## 9. Random starting point

Assignment 1.1, item 5, selects the successful exact-derivative minimizer with the lowest gradient norm for each dimension. In Table 1, Modified Newton wins this comparison three times. The chosen coordinates matter because the distance to the initial point changes if one adds multiples of $2\pi$. The reference must preserve the representative reached by the algorithm.

The original suggested-start checkpoints contained scalar histories and did not store all final vectors. The driver recovers the selected solution by applying the recorded accepted step lengths and shifts to the original recurrence. It checks the recovered objective and gradient norm against the checkpoint and verifies positive diagonal curvature. It recovers the two-dimensional paths in the same way, using saved coefficients and restart indicators for FR. This reconstruction requires no new line search. The analytical solution serves as a validation reference only.

For each selected $\hat x$ define $v_n=\|\bar x-\hat x\|_2/3$. The distribution and its vector implementation are

$$
\widetilde x\sim\mathcal N(\bar x,v_n I_n),\qquad
\widetilde x=\bar x+\sqrt{v_n}\,z,\quad z\sim\mathcal N(0,I_n).
$$

| $n$ | Selected method | Reference gradient norm | Variance per coordinate $v_n$ |
|---:|---|---:|---:|
| 2 | Modified Newton | 1.1102e−16 | 0.742295762397 |
| 1000 | Modified Newton | 4.5047e−9 | 10.7001600648 |
| 100000 | Modified Newton | 5.3638e−14 | 105.43500749 |

The driver initializes `rng(370609,'twister')` once, then calls `randn(n,1)` in order 2, 1000, 100000. Each draw is shared across all methods and derivative configurations at the same dimension. The prior random state is restored on exit. The saved `start_*.mat` files contain the seed, selected run ID, suggested start, recovered reference, variance and random vector. The assignment's fallback for a missing minimizer would use $\bar x$ plus a random unit vector. Every dimension had a valid reference, so the current driver assumes that one exists.

The expected squared displacement is $nv_n$. The larger variances increase the range of phases sampled before the first step, and negative curvature is possible over part of each period. At $n=2$ exact FR required 77 steps instead of 39, whereas Newton required four from both starts. At $n=1000$ exact Newton increased from 4 to 18 and exact FR from 1707 to 2127. Each dimension has a single prescribed draw. These observations describe that draw and do not estimate the probability of convergence.

## 10. Failure analysis

At $n=100000$ the solver flags in the [random-start diagnostics](../results/problem16_random_details.csv) are all zero. The six cases reached their outer limits. No row ended with a failed Armijo search. The table below uses the **exact gradient evaluated after termination** and the recorded accepted displacements. The FR A row reuses the exact run.

| Method | Case | Steps | Exact final norm | Last step norm | Final objective |
|---|---|---:|---:|---:|---:|
| Modified Newton | Exact | 300 | 3.40189e−7 | 2.10161e−17 | −41444.4993455874 |
| Modified Newton | A | 300 | 2.15294e−7 | 2.10164e−17 | −41444.4993455874 |
| Modified Newton | B | 300 | 2.17533e−7 | 3.24770e−17 | −41444.4993455874 |
| Fletcher–Reeves | Exact | 30000 | 8.86320 | 1.72005e−4 | −41444.474617056 |
| Fletcher–Reeves | A | 30000 | 8.86320 | 1.72005e−4 | −41444.474617056 |
| Fletcher–Reeves | B | 30000 | 9.51952 | 1.8575e−4 | −41444.4714623546 |

### 10.1 Newton stagnation

Over the last 20 saved states of each Newton run, the minimum and maximum gradient norms agree to the nine significant digits inspected. The last 20 step norms in each run also agree to that precision and are of order $10^{-17}$. All three final steps used $\alpha=1$, zero reductions and zero shift. The printed objective coincides with the reference minimum to the displayed precision. These measurements support numerical stagnation above the absolute tolerance. The solver permits a trial if at least one stored coordinate changes and Armijo holds at working precision. Tiny accepted movements can therefore continue even when the norm ceases to improve.

A plausible mechanism is that a correction is smaller than the spacing around some large periodic representatives. If a coordinate error is $\eta_j$ near a minimum, its gradient contribution is approximately $R_j\eta_j$. Large weights and accumulation across many coordinates can make small coordinate errors visible in the Euclidean gradient norm. The histories do not isolate the separate effects of coordinate rounding, trigonometric evaluation and the direct Armijo comparison. The exact-derivative failure also shows that the phenomenon can occur without FD approximations. The runs retain flag 0.

### 10.2 FR iteration limit

The final 20 recorded FR gradient norms range from approximately 8.744 to 8.889 in the exact run and from 9.357 to 9.520 in B. Over those steps, displacement norms range from about $8.40\cdot10^{-5}$ to $1.72\cdot10^{-4}$ and from $9.20\cdot10^{-5}$ to $1.87\cdot10^{-4}$, respectively. Both final steps used 21 reductions, giving $\alpha=2^{-21}$. The final gradients remain substantial and the iterations are still moving. The observed objective gaps are about 0.02473 and 0.02788. The exact Hessian diagonal was positive at all six endpoints, a local curvature observation that cannot replace stationarity.

The spread of curvature and short accepted steps are consistent with slow progress. The data do not establish whether an increased budget would achieve the tolerance. The protocol held all optimizer parameters fixed, so the recorded outcomes answer the assigned experiment without additional tuning.

## 11. Figures

![Problem 16 contour plots with both methods, suggested and random starting points, exact derivatives and both finite-difference cases](../results/problem16_topview.png)

**Figure 1. Optimization trajectories at $n=2$.** Rows correspond to the suggested and random starting points. Columns show exact derivatives, case A and case B. Blue circles and lines denote Modified Newton. Orange points and lines denote FR. A black square marks the common starting point, an open blue circle the Newton endpoint and an orange plus the FR endpoint. Light contours show the original objective. Each row uses common bounds across its three panels.

Newton moves toward the displayed minimum in a few steps. FR makes more turns, particularly from the random start. Many late steps lie within the plotted endpoint markers. The FR paths in the first two columns of either row are identical by construction. The paths in the third column appear close at this scale even where iteration counts differ. The figure illustrates the paths, while the tables resolve the differences in stopping accuracy and work.

## 12. Conclusions

The separable structure makes both methods linear in dimension per objective or direction evaluation. It also makes second-order information particularly inexpensive. For the suggested start, Newton used at most five iterations in every selected setting. FR reached the same tolerance but required many more evaluations as dimension increased. These results favor diagonal Newton for the tested structure when its curvature information is available at linear cost.

At the selected FD step, the stable objective stencils introduced small, measurable biases. All selected suggested-start cases met the exact-gradient check. FR used fewer iterations with the FD gradient in several runs, although the study provides no general ordering of exact and approximate gradients. The strongest change in outcome occurred with the random start at $n=10^5$. An objective value close to the printed minimum, a positive diagonal and a small step each describe only part of the terminal state. The gradient criterion and the displacement history together distinguish Newton stagnation from the FR budget limit.

When preparing the joint report, retain the finite-step derivation, explain the repeated FR entries, identify the unavailable order estimates and state the time-measurement conditions. The most useful evidence for the large random-start failures is the final-window data in Section 10.

## 13. Reproducibility

### 13.1 Project map

All links are relative to this document. The study used MATLAB R2026a. The [assignment PDF](../NO4LSP_Assignment_2627-2.pdf) supplies the protocol on pp. 4–6, the report guidance on p. 15, the selection rule on p. 17 and the objective on p. 19. The course *Laboratory Notes and Exercises* by Francesco Della Santa, A.Y. 2026/2027, provide the Armijo convention in Section 5, FD guidance in Section 6, Newton with backtracking in Section 7 and experimental orders in Section 8, especially equation (53) and Exercise 8.3.

| File or directory | Responsibility |
|---|---|
| [main_problem16.m](../main_problem16.m) | Sets paths and runs the four stages in order. |
| [problem16_coefficients.m](../matlab_file/problem16_coefficients.m) | Defines the weights and endpoint convention for $p=3$. |
| [assignment_function2.m](../matlab_file/assignment_function2.m) | Generates the objective, exact derivatives, initial vector and stable objective difference. |
| [problem16_fd.m](../matlab_file/problem16_fd.m) | Generates the centered FD gradient and two diagonal approximations. The stable option defaults to true. |
| [modified_newton_diag_bcktrck.m](../matlab_file/modified_newton_diag_bcktrck.m) | Implements the shifted diagonal Newton step and Armijo search. |
| [fletcher_reeves_bcktrck.m](../matlab_file/fletcher_reeves_bcktrck.m) | Implements the FR recurrence, restart and optional stable comparison. |
| [experimental_order.m](../matlab_file/experimental_order.m) | Returns a terminal estimate and status from recorded step norms. |
| [problem16_fd_study.m](../experiments/problem16_fd_study.m) | Enumerates the exact and FD cases, checks for reusable configurations and writes the suggested-start log. |
| [problem16_random.m](../experiments/problem16_random.m) | Selects references, reconstructs the missing vectors, generates the draws and records 15 distinct random-start runs. |
| [problem16_tables.m](../experiments/problem16_tables.m) | Checks configuration consistency and exports the final PDF-compatible columns for Tables 1, 3 and 4. Table 2 comes from the suggested-start study. |
| [problem16_topview.m](../experiments/problem16_topview.m) | Produces the six-panel PNG from the stored paths. |
| [problem16_fletcher_reeves.m](../experiments/problem16_fletcher_reeves.m) | Preserves the earlier exact-gradient FR configuration study. It is separate from the final entry point. |
| [Tests](../tests/) | `test_problem16`, `test_problem16_fd`, `test_modified_newton_diag` and `test_fletcher_reeves` cover the objective, FD formulas and solver behavior. The Newton test also reproduces preliminary parameter trials. |
| [Suggested checkpoints](../results/problem16_fd_checkpoints/) | Distinct solver histories, configurations and summary statistics for the suggested start. |
| [Random checkpoints](../results/problem16_random_checkpoints/) | Start vectors, reference vectors, accepted trajectories at $n=2$, final solver structures, timings and configurations. |

### 13.2 Commands and interpretation

From the repository root, the main entry point is

```matlab
main_problem16
```

The entry point uses completed checkpoints and computes missing runs. It rewrites the derived tables and figure. Running only `problem16_fd_study` leaves intermediate column layouts for Tables 1 and 3. The complete entry point applies the final export conventions. The detailed CSVs retain additional metadata such as `orderStatus`, `exactGradnorm`, `exitflag`, `runID` and `reused`.

To inspect the saved outputs without running the optimization methods, use

```matlab
for k = 1:4
    file = fullfile('results',sprintf('problem16_table%d.csv',k));
    disp(readtable(file,'VariableNamingRule','preserve','TextType','string'))
end
R = readtable(fullfile('results','problem16_random_details.csv'),'TextType','string');
disp(R(R.exitflag~=1,{'method','n','kind','iterations','gradnorm','exactGradnorm'}))
```

For optional validation in a separate session, the commands are

```matlab
addpath('matlab_file','tests','experiments')
test_problem16
test_problem16_fd();
test_fletcher_reeves
test_modified_newton_diag();
```

The tests include numerical evaluations and preliminary runs. Some regenerate diagnostic files. The main entry point is sufficient to reproduce the definitive study. Preserve the checkpoint folders with their corresponding code and data. Configuration checks do not detect arbitrary changes to a function body. For an independent study of changed algorithms, use a separate results directory or a separate project copy. Fresh timings depend on execution conditions.

## 14. Oral exam preparation

| Question | Short answer |
|---|---|
| Why is an apparently coupled objective separable? | Each shifted sine term contains only one coordinate. Reindexing collects its two possible weights into a single coefficient. |
| What is special about the last entry? | Only $i=n-1$ contributes, with weight $-(n-1)$. At $n=2$ the coefficients are $2\gamma_1$ and $-\gamma_2$. |
| Does a zero gradient certify a minimum? | Check the phase or the diagonal signs. A stationary coordinate at an odd multiple of $\pi$ in phase has negative curvature. |
| Why can two distant vectors represent equally good solutions? | Each coordinate has period $2\pi$. Integer periods leave the objective and derivatives unchanged. |
| How can you check the objective minimum accurately? | Use $-\sum_j b_j^2/(j+R_j)$ and compare wrapped angular errors as well as the exact gradient norm. |
| Why is Newton inexpensive here? | Its system reduces to $n$ independent divisions. A minimum reduction gives the smallest diagonal curvature. |
| Why shift all entries uniformly? | A scalar shift implements $H+\tau I$ and guarantees a chosen minimum eigenvalue. It can damp well-curved coordinates too. |
| Why choose $\delta=1$? | It controlled the initial displacement and reduced the observed iteration counts while leaving the exact curvature at a minimum above the threshold. |
| How does FR use the previous step? | It adds the previous direction multiplied by the squared ratio of consecutive gradient norms to the new negative gradient. |
| When is the FR update discarded? | A nonfinite or nonnegative directional derivative triggers a restart. Descent is checked again after the restart. |
| What happens on the last allowed Armijo trial? | The candidate after the thirtieth reduction is tested. Acceptance is governed by sufficient decrease. |
| What does stable Armijo change? | It evaluates the objective difference term by term near a rounding-sensitive comparison and keeps the original sufficient-decrease bound. |
| Why do FR exact and A occupy identical rows? | They supply the same gradient and line search. The Hessian is unused. Each pair shares one run. |
| Why do simultaneous coordinate perturbations work? | Each component of the gradient depends only on the matching coordinate. Off-diagonal Jacobian entries are zero. |
| Why can the stable FD expressions be defended as stencils? | Derive the shifted sums first and retain the finite-step weights. Show the literal alternative and its measured cancellation errors. |
| Why do the two smaller steps sometimes show zero error? | Their stable weights round to one in double precision. This is floating-point coincidence. |
| Why use $10^{-4}$? | The truncation is measurable and small, the literal comparison is informative and every selected suggested-start row passes the exact-gradient check. |
| Why can Newton appear cubic? | Near a minimum the exact full-step phase error follows $e^+=e-\tan e$. Its leading term is $-e^3/3$. |
| Why is an order sometimes unavailable after convergence? | The last five steps may be absent, too close to roundoff or unsuitable for three consistent logarithmic ratios. |
| Why take the square root in the random draw? | The second distribution parameter is a covariance. Scaling a standard normal vector by $\sqrt{v_n}$ gives covariance $v_nI$. |
| Why retain the numerical representative for the draw? | Adding a period preserves the minimum but changes the distance used to define the variance. |
| Why did the large random-start cases fail? | Newton made negligible displacements above tolerance. FR still made measurable steps at its iteration limit. The saved evidence supports different diagnoses, with no claim about eventual convergence. |
| What should be said about timing? | Identify reused runs and concurrent measurements. Compare iteration counts and work per iteration alongside the recorded times. |

