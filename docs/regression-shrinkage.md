---
output: html_document
editor_options: 
  chunk_output_type: console
---

# Shrinkage and Regularized Regression

## Prerequisites {-}


``` r
library("rstan")
#> Warning: package 'rstan' was built under R version 4.6.2
#> Warning: package 'StanHeaders' was built under R version 4.6.2
library("rstanarm")
# rstanarm automatically sets the theme
ggplot2::theme_set(ggplot2::theme_gray())
library("bayz")
library("tidyverse")
library("broom")
library("glmnet")
library("recipes")
```

## Introduction

In this chapter, we will discuss shrinkage and regularization in regression problems.
These methods are useful for improving prediction, estimating regression models
with many variables, and as an alternative to model selection methods.

Shrinkage estimation deliberately increases the bias of the model in order 
to reduce variance and improve overall model performance, often at the cost of individual estimates [@EfronHastie2016a, p. 91].
Maximum likelihood estimation will produce asymptotically unbiased (consistent) estimates,
given certain regularity conditions.
However, the bias-variance tradeoff implies that generalization error can be decreased with a non-zero amount of bias. 
By adding bias to the model, shrinkage estimators provide a means to adjust the bias-variance in the model in order to achieve lower generalization error.

In Bayesian estimation, shrinkage occurs as a result of hierarchical models.
When parameters are modeled as exchangeable and given a proper prior, it induces some amount of shrinkage.
Likewise, Bayesian models with non- or weakly-informative priors will produce estimates similar to the MLE. 
But stronger priors can produce much different estimates than MLE.

Regularization describes any method that reduces variability in high dimensional
estimation or prediction problems to allow estimation of unidentified or ill-posed 
questions or decrease overfitting or generalization error [@EfronHastie2016a].
Regularization can be thought of as the why and what of these methods, and shrinkage can be 
thought of as the how.

A particularly important case of shrinkage is sparse shrinkage.
Sparse shrinkage estimators produce solutions that can be sparse, containing zeros.
The most well known of these is the lasso.

For all of these examples we will be considering a linear regression with normal errors,
$$
y_i \sim \dnorm(\alpha + \vec{x}_i\T \vec{\beta}, \sigma)
$$
where there are $i = 1, \dots, n$ observations, $\vec{x}_i$ is a $p \times 1$ vector
of predictors, $\alpha$ and $\sigma$ are scalars, and $\vec{\beta}$ is a $p \times 1$
vector of coefficients.

## Shrinkage Estimators

### Penalized Maximum Likelihood Regression

OLS finds the $\vec{\beta}$ that minimize the in-sample sum of squared errors,
$$
\hat{\vec{\beta}}_{\mathrm{OLS}} = \argmin_{\vec{\beta}} \sum_{i = 1}^n (\vec{x}_i\T \vec{\beta} - y_i)^2
$$

Penalized regressions add a penalty term increasing in the magnitude of $\vec{\beta}$ to the minimization function.
$$
\hat{\vec{\beta}}_{\mathrm{penalized}} = \argmin_{\vec{\beta}} \sum_{i = 1}^n (\vec{x}_i\T \vec{\beta} - y_i)^2 + \underbrace{f(\vec{\beta})}_{\text{shrinkage penalty}},
$$
where $f$ is some sort of penalty function on $\vec{\beta}$ that penalizes larger (in magnitude) values of $\vec{\beta}$.

Penalized regression purposefully introduces bias into the regression in order 
to reduce variance and improve out-of-sample prediction.
The penalty term, when chosen by cross-validation or an approximation thereof, allows for trading off bias and variance.

Different penalized regression methods use different choices of $f(\vec{\beta})$. 
The two most common penalty functions are Ridge and Lasso.

Ridge regression uses the following penalty [@HoerlKennard1970a]:
$$
\hat{\vec{\beta}}_{\mathrm{ridge}} = \argmin_{\vec{\beta}} \underbrace{\sum_{i = 1}^n (\vec{x}_i\T \vec{\beta} - y_i)^2}_{\text{RSS}} + \underbrace{\lambda}_{\text{tuning parameter}} \underbrace{\sum_{j} \beta_j^2}_{\ell_2 \text{ norm}^2}
$$
The $\ell_2$ norm of $\vec{\beta}$ is,
$$
||\vec{\beta}||_{2} = \sqrt{\sum_{j = 1}^{p} \beta_j^2} .
$$

The ridge regression coefficients are smaller in magnitude than the OLS coefficients, $|\hat{\vec{\beta}}_{\mathrm{ridge}}| < |\hat{\vec{\beta}}_{\mathrm{OLS}}|$.
However, this bias in the coefficients can be offset by a lower variance, better MSE, and better out-of-sample performance than the OLS estimates.

Unlike many other penalized regression estimators, ridge regression has a 
closed-form solution.
The expected value and variance-covariance matrix of the ridge regression 
coefficients is,
$$
\begin{aligned}[t]
\E[\hat{\vec{\beta}}_{\mathrm{ridge}}] &= \mat{W} \mat{X}\T \mat{X} \vec{\beta} \\
\var[\hat{\vec{\beta}}_{\mathrm{ridge}}] &=  \sigma^2 \mat{W}\T \mat{X}\T \mat{X} \mat{W} , \\
\mat{W} &= (\mat{X}\T \mat{X} + \lambda \mat{I})^{-1} .
\end{aligned}
$$
The solution is similar to the least squares solution, with the addition of the $\lambda \mat{I}$ term to $\mat{X}\T \mat{X}$.

As $\lambda \to 0$, $\hat{\vec{\beta}}_{\mathrm{ridge}} \to \hat{\vec{\beta}}_{\mathrm{OLS}}$.

As $\lambda \to \infty$, $\hat{\vec{\beta}}_{\mathrm{ridge}} \to 0$.

The bias of ridge regression is,
$$
\Bias[\hat{\vec{\beta}}_{\mathrm{ridge}}] = -\lambda \mat{W} \vec{\beta}
$$
Thus, $\Bias[\hat{\vec{\beta}}_{\mathrm{ridge}}]$ is increasing in magnitude with the shrinkage factor $\lambda$.
The bias of ridge regression is non-zero,  $\Bias[\hat{\vec{\beta}}_{\mathrm{ridge}}] \neq 0$ when $\lambda > 0$.
When $\lambda \to 0$, then $\Bias[\hat{\vec{\beta}}_{\mathrm{ridge}}] \to 0$.

Additionally, 
$$
\var[\hat{\vec{\beta}}_{\mathrm{ridge}}] < \var[\hat{\vec{\beta}}_{\mathrm{OLS}}]
$$
and $\var[\hat{\vec{\beta}}_{\mathrm{ridge}}]$ is decreasing as $\lambda \to \infty$.

The most important result with respect to ridge regression is that there always exists a $\lambda$ such that,
$$
\MSE[\hat{\vec{\beta}}_{\mathrm{ridge}}(\lambda)] < \MSE[\hat{\vec{\beta}}_{\mathrm{OLS}}] .
$$

The complexity of the model is the degrees of freedom.
In OLS, the degrees of freedom is the trace of the hat matrix,
$$
\tr(\mat{H}_{\mathrm{OLS}}) = p
$$
where
$$
\mat{H}_{\mathrm{OLS}} = \mat{X} (\mat{X}\T \mat{X})^{-1} \mat{X}\T .
$$

In ridge regression, the degrees of freedom is the trace of the analogous hat matrix,
$$
\mathrm{df}_{\mathrm{ridge}} = \tr(\mat{H}_{\mathrm{ridge}}) = \sum_{j} \frac{\lambda_j}{\lambda_j + \lambda}
$$
where
$$
\mat{H}_{\mathrm{ridge}} = \mat{X} \mat{W} \mat{X}\T ,
$$
and $\lambda_j$ are the eigenvalues of $\mat{X}\T \mat{X}$.
When $\lambda \to 0$, then $\mathrm{df} = p$, and
when $\lambda \to \infty$, then $\mathrm{df} = 0$.
As expected, as the penalty factor increases the model complexity decreases.

Some other implications:

-   $\hat{\vec{\beta}}$ exists even if $\hat{\vec{\beta}}_{\mathrm{OLS}}$
    ($(\mat{X}\T\mat{X})^{-1}$), i.e. cases of $n < p$ and collinearity, does
    not exist.

-   If $\mat{X}$ is orthogonal (mean 0, unit variance, zero correlation),
    $\mat{X}\T \mat{X} = n \mat{I}_p$ then
    $$
    \hat{\vec{\beta}}_{\mathrm{ridge}} = \frac{n}{n + \lambda}
    \hat{\vec{\beta}}_{\mathrm{OLS}}
    $$
    meaning,
    $$
    |\hat{\vec{\beta}}_{\mathrm{OLS}}| >
    |\hat{\vec{\beta}}_{\mathrm{ridge}}| \geq 0
    $$

-   Ridge does not produce sparse estimates, since
    $(n / (n + \lambda)) \hat{\vec{\beta}}_{\mathrm{OLS}} = 0$ iff $\hat{\vec{\beta}}_{\mathrm{OLS}} = 0$

-   If $\lambda = 0$, then the ridge coefficients are the same as the OLS 
    coefficients, 
    $\lambda \to 0 \Rightarrow \hat{\vec{\beta}}_{\mathrm{ridge}} \to \hat{\vec{\beta}}_{\mathrm{OLS}}$ 

-   As $\lambda$ increases the coefficients are shrunk to 0, 
    $\lambda \to \infty \Rightarrow \hat{\vec{\beta}}_{\mathrm{ridge}} = 0$.

### Bayesian Shrinkage

As shown in the hierarchical chapter, modeling parameters hierarchically can shrink them.
Consider the regression model,
$$
y_i \sim \dnorm(\alpha + \vec{x}_i\T \vec{\beta}, \sigma) .
$$
In the case of shrinkage in regularization, a hierarchical prior is applied to the regression coefficients $\vec{\beta}$.

The intercept, $\alpha$, is generally not shrunk.
In all these cases, it can be given a weakly-informative prior such as,
$$
\alpha \sim \dnorm(0, 10) .
$$

#### Normal Priors

Unlike the weakly informative priors, the prior distributions all share a scale parameter $\tau$.
$$
\beta_j | \tau \sim \dnorm(0, \tau)
$$

We need to assign a prior to $\tau$.
Often this is assigned an "uninformative" gamma or inverse-gamma prior because it has conjugacy properties.
Analogous to later priors and current advice about scale parameter choices in Stan, a Student-t distribution with location 0, and a user-specified degrees of freedom $d_\tau$ and scale $s_\tau$ is reasonable,
$$
\tau \sim \dt(d_\tau, 0, s_\tau) .
$$

##### Relationship to Ridge Regression

For a given $\lambda$, the ridge regression estimator is a MAP estimator of the model,
$$
\begin{aligned}[t]
y_i &\sim \dnorm(\alpha + \vec{x}_i\T \vec{\beta}, \sigma) \\
\beta_j &\sim \dnorm(0, (2 \lambda)^{-1/2} ) .
\end{aligned}
$$

Recall that although OLS does not require normal errors, the OLS coefficients are equivalent to the MLE of a probability model with normal errors,
$$
\begin{aligned}
\hat{\vec{\beta}}_{\mathrm{MLE}} &= \argmax_{\vec{\beta}} \dnorm(\vec{y} | \mat{X} \vec{\beta}, \sigma) \\
& = \argmax_{\vec{\beta}} {(2 \pi \sigma^2)}^{-n / 2} \prod_{i = 1}^{n} \exp\left(-\frac{(y_i - \vec{x}_i\T \vec{\beta})^2}{2 \sigma^2}\right) \\
&= \argmax_{\vec{\beta}} -\frac{n}{2} (\log 2 + \log \pi) - n \log \sigma + \sum_{i = 1}^{n} \left( -\frac{(y_i - \vec{x}_i\T \vec{\beta})^2}{2 \sigma^2} \right) \\
& = \argmax_{\vec{\beta}} \sum_{i = 1}^{n} - (y_i - \vec{x}_i\T \vec{\beta})^2 \\
&= \argmin_{\vec{\beta}} \sum_{i = 1}^{n} (y_i - \vec{x}_i\T \vec{\beta})^2 \\
&= \hat{\vec{\beta}}_{\mathrm{OLS}}
\end{aligned}
$$
Likewise the shrinkage prior can be represented as a normal distribution with mean 0 and scale $\tau = (2 \lambda)^{-1/2}$,
since the $\vec{\beta}$ that maximize the probability of that,
minimize the $\ell_2$ norm of $\vec{\beta}$,
$$
\begin{aligned}
\argmax_{\vec{\beta}} \dnorm(\vec{\beta} | 0,  \tau) &= \argmax_{\vec{\beta}} {(2 \pi \tau^2)}^{-p / 2} \prod_{j = 1}^{p} \exp\left(- \frac{(0 - \beta_j)^2}{2 \tau^2} \right)
\\
&= \argmax_{\vec{\beta}} \sum_{j = 1}^{p} \left(-\frac{\beta_j^2}{2 \tau^2}\right) \\
&= \argmin_{\vec{\beta}} \frac{1}{2 \tau^2} \sum_{j = 1}^{p} \beta_j^2 ,
\end{aligned}
$$
where $\tau^2 = 1 / (2 \lambda)$.

#### Student-t Distribution

We can generalize the previous case and use Student-t distributions as a prior for the coefficients.
The Cauchy distribution is a special case of the Student t distribution where the degrees of freedom is one.

The prior distribution for each coefficient $\beta_j$ is a Student-t distribution with degrees of freedom $\nu$, location 0, and scale $\tau$,
$$
\beta_j | \tau \sim \dt(\nu, 0, \tau) .
$$
Like many priors that have been proposed and used for coefficient shrinkage, this can be represented as a local-global scale-mixture of normal distributions.
$$
\begin{aligned}
\beta_j | \tau, \lambda &\sim \dnorm(0, \tau \lambda_j) \\
\lambda_j^{-2} &\sim \dgamma(\nu/2, \nu/2)
\end{aligned}
$$

The degrees of freedom parameter $\nu$ can be fixed to a particular value or estimated.
If fixed, then common values are 1 for a Cauchy distribution, 2 to ensure that there is a finite mean, 3 to ensure that there is a finite variance, and 5 to ensure that there is a finite kurtosis.

If the degrees of freedom is not specified, then use the prior,
$$
\nu \sim \dgamma(2, 0.1)
$$
Additionally, it may be useful to truncate the values of $\nu$ to be greater
than 2 to ensure a finite variance of the Student t distribution.

The following figure plots the probability density functions for normal, Cauchy, and Student-t ($df = 4$) distributions.
Relative to a normal distribution, Student-t distributions will place more prior probability mass closer to zero.

``` r
tibble(x = seq(-5, 5, length.out = 100),
       `Normal` = dnorm(x),
       `Cauchy` = dcauchy(x),
       `Student-t (df = 4)` = dt(x, 4)) %>%
  gather(Distribution, Density, -x) %>%
  ggplot(aes(x = x, y = Density, colour = Distribution)) +
  geom_line() +
  xlab(expression(beta)) +
  ylab(expression(paste("p", "(", beta, ")")))

```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-2-1.png" alt="" width="70%" style="display: block; margin: auto;" />

Note that, the use of a Student $t$ distribution in the regression here is different than the use of the Student-t distribution for robustness.
In the robustness case, $y_i$ is distributed Student-t,
$$
y_i \sim \dt(\nu_y, \alpha + \vec{x}_i\T \vec{\beta}, \sigma),
$$
or equivalently, the errors, $\epsilon_i$, are distributed Student-t,
$$
y_i = \alpha + \vec{x}_i\T \vec{\beta} + \epsilon_i \\
\epsilon_i \sim \dt(\nu_y, 0, \sigma)
$$

In regularized regression with Student-t priors, the $\vec{\beta}$ are distributed Student-t.
These models could be combined, with a $\epsilon_i$ distributed Student-t and $\vec{\beta}$ given Student-t priors, for a regularized robust regression.

## Sparse Shrinkage

A sparse shrinkage estimator is one that produces point estimates exactly equal to zero (in MAP), or posterior distributions where for some parameters, the probability density mass concentrates around zero (in full Bayes).

Ridge regression and the prior distributions covered thus far are not sparse shrinkage estimators.

Many of the proofs and results regarding the performance of these methods are for the case that the true parameters are sparse, usually defined as
$$
n \to \infty \Rightarrow k / n \to 0 ,
$$
where $k$ is the true number of *non-zero* parameters, and $n$ is the number of observations.

There are two main approaches to sparsity in Bayesian statistics [@CarvalhoPolsonScott2009a]:

-   discrete mixtures that place a point mass at $\beta_j = 0$ (Beauchamp 1988, George and McCulloch 1993). This is called a spike-and-slab prior.
-   shrinkage solution which uses an absolutely continuous prior that places a large mass of its density near zero. 
    The horseshoe prior is an example of this.
    Using Laplace (double exponential) priors,
    although analogous to the lasso, is not an example.

### Penalized Likelihood

The lasso (Least Absolute Shrinkage and Selection Operator) uses an $\ell_1$ norm of $\vec{\beta}$ as a penalty [@Tibshirani1996a],
$$
\hat{\vec{\beta}}_{\mathrm{lasso}} = \argmin_{\vec{\beta}} \frac{1}{2 \sigma^2} \sum_{i = 1}^n (\vec{x}_i\T \vec{\beta} - y_i)^2 + \lambda \sum_{j} |\beta_j|
$$
where $\lambda \geq 0$  is a tuning or shrinkage parameter chosen by cross-validation or a plug-in statistic.

The $\ell_1$ norm of $\vec{\beta}$ is the sum of the absolute values of its elements, 
$$
||\vec{\beta}||_{1} = \sum_{j = 1}^{p} |\beta_j| .
$$

Properties:

-   Unlike ridge regression, it sets some coefficients exactly to 0, producing
    sparse solutions.

-   If variables are perfectly correlated, there is no unique solution
    (unlike the ridge regression).

-   Used as the best convex approximation of the "best subset selection"
    regression problem, which finds the number of nonzero entries in a vector.

-   Unlike ridge regression, there is no closed-form solution.
    Since $|\beta_j|$ does not have a derivative, it was a more difficult 
    iterative problem than many other regression functions. However, now there
    are several algorithms to estimate it.

### Bayesian Sparse Shrinkage Models

#### Mixture Models

This is a "gold standard" for sparse Bayesian estimation.
It directly represents sparsity with a point mass on $\beta_j$.
The prior is a two-component mixture of normal distributions
$$
\begin{aligned}[t]
\beta_j | \lambda_j, c, \epsilon  &\sim \lambda_j \dnorm(0, c) + (1 - \lambda_j) \dnorm(0, \epsilon) \\
\lambda_j &\sim \dbernoulli(\pi), 
\end{aligned}
$$
for $j = 1, \dots, p$, and $\epsilon << c$.
The indicator variable $\lambda_{j} \in \{0, 1\}$ denotes whether $\beta_j$ is close to zero; $\lambda_j = 0$ means that the coefficient came from the spike, and $\lambda_j = 1$ means that the coefficient came from the slab.
The value of $\epsilon$ can be either 0, implying a delta spike at 0, or $\epsilon > 0$, but small. 
The values of $c$ and $\pi$ need to be chosen or assigned priors.

If $\epsilon = 0$, then
$$
\begin{aligned}
\beta_j | \lambda_j, c &\sim \dnorm(0, c \lambda_j), \\
\lambda_j &\sim \dbernoulli(\pi)
\end{aligned}
$$
The shrinkage parameter only takes two values,
$$
\kappa = \begin{cases} 
1 & \lambda_j = 0 \\
\frac{1}{1 + n \sigma^{-2} s^2_j c^2} & \lambda_j = 1
\end{cases}
$$
As $c \to \infty$, then $\kappa = \{0, 1\}$,
with shrinkage occurring either completely or not at all.

In the case of the linear regression, an alternative to BMA is to use a
spike-and-slab prior [@MitchellBeauchamp1988a, @GeorgeMcCulloch1993a, @IshwaranRao2005a],
which is a prior that is a discrete mixture of a point mass at 0 and a
non-informative distribution.

The posterior probability that $\lambda_j = 1$ is the probability that $\beta_j \neq 0$, and the conditional posterior distribution $p(\beta_j | \vec{y}, \lambda_j = 1)$ is the distribution of $\beta_j$ given that $\beta_j \neq 0$.

See the R package **[spikeslab](https://cran.r-project.org/package=spikeslab)** and the accompanying article [@IshwaranKogalurRao2010a] for an implementation and review of spike-and-slab regressions.

#### Bayesian Lasso



Similarly, the $\vec{\beta}$ that minimize the $\ell_1$ norm also maximize the probability of random variables iid from the Laplace distribution, $\dlaplace(\beta_j | 0, 1 / \lambda)$.
$$
\begin{aligned}
\argmax_{\vec{\beta}} \dlaplace(\vec{\beta} | 0, 1 / \lambda) &= \argmax_{\vec{\beta}} \left(\frac{\lambda}{2}\right)^{p} \prod_{j = 1}^{p} \exp\left(- \lambda |0 -
\beta_j| \right) \\
&= \argmax_{\vec{\beta}} \sum_{j = 1}^{p} - \lambda |\beta_j| \\
&= \argmin_{\vec{\beta}} \lambda \sum_{j = 1}^{p} |\beta_j| .
\end{aligned}
$$
Thus lasso regression can be thought of as a MAP estimator of the model,
$$
\begin{aligned}[t]
y_i &\sim \dnorm(\alpha + \vec{x}_i\T \vec{\beta}, \sigma) , \\
\beta_j &\sim \dlaplace(0, 1 / \lambda) .
\end{aligned}
$$
The only difference in the lasso is the penalty term, which uses an absolute value penalty for $\beta_j$.
That term corresponds to a sum of log densities of i.i.d. double exponential (Laplace) distributions.
The double exponential distribution density is similar to a normal distribution,
$$
\log p(y | \mu, \sigma) \propto - \frac{|y - \mu|}{\sigma}
$$
So the LASSO penalty is equivalent to the log density of a double exponential distribution with location $0$, and scale $1 / \lambda$.
$$
\beta_j \sim \dlaplace(0, 1 / \lambda)
$$

#### Horseshoe Prior

The Horseshoe prior is defined solely in terms of a global-local mixture.
$$
\begin{aligned}
\beta_j | \tau, \lambda &\sim \dnorm(0, \tau \lambda_j) \\
\lambda_j &\sim \dhalfcauchy(0, 1) \\
\tau &\sim \dhalfcauchy(0, \tau_0)
\end{aligned}
$$
The heavy-tailed Cauchy prior on $\lambda_j$ allows individual coefficients to offset the global shrinkage, $\tau$, and take large values with little shrinkage.
However, the horseshoe prior has computational issues.
The heavy-tails can produce a posterior which does not sufficiently identify large slope coefficients, making it hard to sample.
In HMC-NUTS, these issues will reveal themselves as divergences and often require increasing the value of `adapt` or increasing the value of the `treedepth`.

The hierarchical shrinkage prior replaces the half-Cauchy prior on $\lambda_j$ with a half-Student-t distribution with degrees of freedom $\nu$.
$$
\lambda_j \sim \dhalft(\nu, 0, 1)
$$
The $\nu$ parameter is generally not estimated and fixed to a low value, with $\nu = 4$ being suggested.
The problem with estimating the horseshoe prior is that the wide tails of the Cauchy prior produced a posterior distribution with problematic geometry that was hard to sample.
Increasing the degrees of freedom helped to regularize the posterior.
The downside of this method is that by increasing the degrees of freedom of the Student-t distribution it would also shrink large parameters, which the 
horseshoe prior was designed to avoid.

The regularized horseshoe prior (or Finnish horseshoe prior) is defined as
$$
\begin{aligned}
\beta_j | \tau, \lambda &\sim \dnorm(0, \tau \tilde{\lambda}_j) \\
\tilde{\lambda}_j &= \frac{c \lambda_j}{\sqrt{c^2 + \tau^2 \lambda_j^2}} \\
\lambda_j &\sim \dhalfcauchy(0, 1) \\
c^2 &\sim \dinvgamma(d_{\mathrm{slab}} / 2, d_{\mathrm{slab}} s_{\mathrm{slab}}^2 / 2) \\
\tau &\sim \dhalfcauchy(0, \tau_0)
\end{aligned}
$$
Where $d_{\mathrm{slab}}$ is the degrees of freedom for the slab, and $s_{\mathrm{slab}}$ is the scale of the slab.
For defaults `rstanarm` uses $d_{\mathrm{slab}} = 4$ and $s_{\mathrm{slab}} = 2.5$.
Like using a Student-t distribution, this regularizes the posterior distribution of a Horseshoe prior.
However, it is less problematic than using the Student-t distribution because it shrinks large coefficients less.

The value of $\tau$ and the choice of its hyper-parameter has a big influence on the sparsity of the coefficients.

@PiironenVehtari2017a treat the prior on $\tau$ as the implied prior on the number of effective parameters.
The shrinkage can be understood as its influence on the number of effective parameters, $m_{\mathrm{eff}}$,
$$
m_{\mathrm{eff}} = \sum_{j = 1}^p (1 - \kappa_j) .
$$
This is a measure of effective model size.

@PiironenVehtari2017a show that for a given $n$ (data standard deviation), $\tau$, $\lambda_j$, and $\sigma$, the mean and variance of $m_{\mathrm{eff}}$ 
$$
\begin{aligned}[t]
\E[m_{\mathrm{eff}} | \tau, \sigma] &= \frac{\sigma^{-1} \tau \sqrt{n}}{1 + \sigma^{-1} \tau \sqrt{n}} p , \\
\var[m_{\mathrm{eff}} | \tau, \sigma] &= \frac{\sigma^{-1} \tau \sqrt{n}}{2 (1 + \sigma^{-1} \tau \sqrt{n})^2} p .
\end{aligned}
$$

Given a prior guess about the sparsity $\vec{\beta}$, a prior should be chosen such that it places mass near that guess.
Let $k_0 \in [0, p]$ be the expected number of non-zero elements of $\vec{\beta}$, then choose $\tau_0$ such that
$$
\tau_0 = \frac{k_0}{p - k_0}\frac{\sigma}{\sqrt{n}}
$$

This prior depends on the expected sparsity of the solution, which depends on the problem. 
@PiironenVehtari2017a provide no guidance on how to select $k_0$.
Perhaps a simpler model, e.g. lasso could be used to estimate $k_0$.

-  @DattaGhosh2013a warn against empirical Bayes estimators of $\tau$ for the horseshoe prior as it can collapse to 0.
-  @ScottBerger2010a consider marginal maximum likelihood estimates of $\tau$.
-  @PasKleijnVaart2014a suggest an empirical Bayes estimator truncated below at $1 / n$.

### Shrinkage Factor


```
#> Warning: `invoke_df()` was deprecated in purrr 1.0.0.
#> ℹ Please use map() + exec() + list_rbind() instead.
#> This warning is displayed once per session.
#> Call `lifecycle::last_lifecycle_warnings()` to see where this warning was
#> generated.
#> Warning: `invoke()` was deprecated in purrr 1.0.0.
#> ℹ Please use `exec()` instead.
#> ℹ The deprecated feature was likely used in the purrr package.
#>   Please report the issue at <https://github.com/tidyverse/purrr/issues>.
#> This warning is displayed once per session.
#> Call `lifecycle::last_lifecycle_warnings()` to see where this warning was
#> generated.
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-3-1.png" alt="" width="70%" style="display: block; margin: auto;" />



Suppose that $\mat{X}$ is a $n \times p$ matrix of predictors,
and $\vec{y}$ is a $n \times 1$ vector of outcomes.
The conditional posterior for $\vec{\beta}$ given $(\mat{X}, \vec{y})$ is
$$
\begin{aligned}[t]
p(\vec{\beta} | \mat{\Lambda}, \tau, \sigma^2, \mat{X}, \vec{y}) &= \dmvnorm(\vec{\beta} | \bar{\vec{\beta}}, \mat{\Sigma}), \\
\bar{\vec{\beta}} &= \tau^2 \mat{\Lambda} (\tau^2 \mat{\Lambda} + \sigma^2 (\mat{X}\T \mat{X})^{-1})^{-1} \hat{\vec{\beta}}, \\
\mat{\Sigma} &= (\tau^{-2} \mat{\Lambda}^{-1} + \frac{1}{\sigma^{2}} \mat{X}\T \mat{X})^{-1}, \\
\mat{\Lambda} &= \diag(\lambda_1^{2}, \dots, \lambda^{2}_p), \\
\hat{\vec{\beta}} &= (\mat{X}\T \mat{X})^{-1} \mat{X}\T \vec{y} .
\end{aligned}
$$
If the predictors are uncorrelated with zero mean and variances $\var[x_j] = s_j^2$, then
$$
\mat{X}\T \mat{X} \approx n \diag(s_1^2, \dots, s^2_p) ,
$$
and we can use the approximations,
$$
\bar{\beta}_j = (1 - \kappa_j) \hat{\beta}_j,  \\
\kappa_j = \frac{1}{1 + n \sigma^{-2} \tau^2 s_j^2 \lambda_j^2} .
$$
The value $\kappa_j$ is called the *shrinkage factor* for coefficient $\beta_j$.
When $\kappa_j = 0$, then there is no shrinkage and the posterior coefficient is the same as the MLE solution, $\bar{\vec{\beta}} = \hat{\vec{\beta}}$.
When $\kappa_j = 1$, then there is complete shrinkage and the posterior coefficient is zero, $\bar{\vec{\beta}} = 0$.
It also follows that $\bar{\vec{\beta}} \to 0$ as $\tau \to 0$, and $\bar{\vec{\beta}} \to \hat{\vec{\beta}}$ as $\tau \to \infty$.


``` r
shrinkage_factor <- function(n, sigma = 1, tau = 1, sd_x = 1, lambda = 1) {
  1 / (1 + n * tau ^ 2 * sd_x ^ 2 * lambda ^ 2 / sigma ^ 2)
}
```

### Prior on the Global Scale

The value of $\tau$ and the choice of its hyper-parameter has a big influence on the sparsity of the coefficients.
However, there are varying suggestions for how to set this. [@CarvalhoPolsonScott2009a,  @PolsonScott2011a, @PasKleijnVaart2014a].

Shrinkage can be understood as its influence on the number of effective parameters, $m_{\mathrm{eff}}$ [@PiironenVehtari2016a],
$$
m_{\mathrm{eff}} = \sum_{j = 1}^p (1 - \kappa_j) .
$$

-  This is a measure of model complexity or model size

-  The values of $\kappa_j$ can be used for thresholding. Carvalho et al suggest
   a decision rule of selecting variables where $\kappa_j < 1 / 2$.

If the prior can be represented as a scale mixture of normal distributions,
then the mean and variance of $m_{\mathrm{eff}}$ are
$$
\begin{aligned}[t]
\E[m_{\mathrm{eff}} | \tau, \sigma] &= \sum_{j = 1}^{p} \frac{a_j}{1 + a_j} , \\
\var[m_{\mathrm{eff}} | \tau, \sigma] &= \sum_{j = 1}^{p} \frac{a_j}{2 \left(1 + a_j \right)^2} .
\end{aligned}
$$
where $a_j = \sigma^{-1} \tau \sqrt{n} s_j$ [@PiironenVehtari2017a].

The prior should be chosen so that the prior mass is located near 
$$
\tau_0 = \frac{k_0}{p - k_0}\frac{\sigma}{\sqrt{n}} .
$$
where $k_0$ is a guess as to the number of non-zero coefficients.
Note that the choice of $\tau$ must scale with the observation noise $\sigma$ and the number of observations $n$.

Calculate the shrinkage factor $\kappa_j$ given $n$, $\sigma$, $\tau$, 
$sd_x$, and $\lambda_j$.

``` r
shrinkage_factor <- function(n, lambda = 1, tau = 1, sigma = 1, sd_x = 1) {
  1 / (1 + n * tau ^ 2 * sd_x ^ 2 * lambda ^ 2 / sigma ^ 2)
}
```


``` r
optimal_tau <- function(k0, K, n, sigma = 1) {
  k0 / (K - k0) * sigma / sqrt(n)
}
```

## Differences between Bayesian and Penalized ML

There are several differences between Bayesian approaches to shrinkage and penalized ML approaches.

The point estimates:

-   ML: mode
-   Bayesian: posterior mean (or median)

In Lasso

-   ML: the mode produces exact zeros and sparsity
-   Bayesian: posterior mean is not sparse (zero)

Choosing the shrinkage penalty:

-   ML: cross-validation
-   Bayesian: a prior is placed on the shrinkage penalty, and it is estimated as part of the posterior.

## Examples

### Diabetes


``` r
data("diabetes", package = "lars")
```
The `diabetes` data has 442 observations (from Efron, Hastie, Johnston, Tibshirani 2003 LARS paper).
The data are provided as matrices, with `x` a matrix with 10 columns, `y` a 
numeric vector with the response, and `x2` a matrix with 64 columns (`x` plus interactions).
The matrix `x` has been standardized to have zero mean and unit variance.

#### Penalized Regression

Before turning to full Bayesian estimation, we can produce MAP estimates for the model for the following:

1.  Flat priors 
1.  Ridge regression/Normal priors/L2 penalty
1.  Lasso regression/Laplace (double exponential) priors/L1 penalty


``` r
diabetes_map_lm <- lm(y ~ x, data = diabetes)
diabetes_map_ridge <- glmnet(diabetes$x, diabetes$y, alpha = 0)
diabetes_map_lasso <- glmnet(diabetes$x, diabetes$y, alpha = 1)
```
Note that even though `x` was a matrix, we can use it on the right-hand-side of the formula, and the formula object knows to use the columns of it.

By default `glmnet` estimates the coefficients for the range of the shrinkage penalty $\lambda$.
The sequence of values of a coefficient for values of $\lambda$ from $\lambda = 0$ (no shrinkage) to $\lambda \approx \infty$ (large enough that all coefficients are zero) is called the coefficient path.

The `plot` method for the `glmnet` objects returned by `glmnet()` will plot coefficient paths.
Here I will extract the data using `broom::tidy()` and plot them with `ggplot()`.

``` r
diabetes_coefpaths <- bind_rows(
  mutate(tidy(diabetes_map_lasso), model = "Lasso (L1)"),
  mutate(tidy(diabetes_map_ridge), model = "Ridge (L2)")) %>%
  filter(term != "(Intercept)") 
```

``` r
diabetes_coefpaths %>%
  ggplot(aes(x = -log(lambda), y = estimate, group = term)) +
  geom_line() +
  facet_wrap(~ model, ncol = 1, scales = "free_x") +
  labs(x = expression(-log(lambda)), y = expression(beta))
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-10-1.png" alt="" width="70%" style="display: block; margin: auto;" />
Note that the $\lambda$ penalties are on different scales in the Lasso and ridge regression.
Nevertheless we see that the ridge regression coefficients smoothly converge towards zero as $\lambda \to \infty$, while the lasso coefficients eventually hit zero.

To put them on the same scale, instead of plotting the coefficient paths vs. $\lambda$ 
we could instead plot it against the percent of deviance explained.

``` r
diabetes_coefpaths %>%
  ggplot(aes(x = dev.ratio, y = estimate, group = term)) +
  geom_line() +
  facet_wrap(~ model, ncol = 1, scales = "free_x") +
  labs(x = expression("% Deviance"), y = expression(beta))
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-11-1.png" alt="" width="70%" style="display: block; margin: auto;" />

However, `glmnet` does not choose a value of `lambda`. 
To choose a particular value of `lambda` using K-fold cross-validation, use `cv.glmnet`.
I will use the default value of 10 folds.


``` r
diabetes_ridge_cv <- cv.glmnet(diabetes$x, diabetes$y, alpha = 0, 
                               nfolds = 10, parallel = TRUE)
#> Warning: executing %dopar% sequentially: no parallel backend registered
```
This plots the values of $\lambda$, the MSE (and its standard error) and the lines
indicate the $\lambda$ with the lowest MSE and the one chosen by the 1-standard deviation rule.

``` r
plot(diabetes_ridge_cv)
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-13-1.png" alt="" width="70%" style="display: block; margin: auto;" />

Similarly for lasso.

``` r
diabetes_lasso_cv <- cv.glmnet(diabetes$x, diabetes$y, alpha = 1, 
                               nfolds = 10, parallel = TRUE)
```

``` r
plot(diabetes_lasso_cv)
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-15-1.png" alt="" width="70%" style="display: block; margin: auto;" />

For the optimal $\lambda$, Lasso produces the following number of non-zero coefficients:

``` r
lasso_nonzeros <- function(x, se = TRUE) {
  lambdahat <- if (se) "lambda.1se" else "lambda.min"
  unname(x$nzero[which(x$lambda == x[[lambdahat]])])
}
lasso_nonzeros(diabetes_lasso_cv)
#> [1] 4
```


``` r
get_glmnet_coef <- function(x) {
  lambdahat <- "lambda.1se"
  coefpaths <- tidy(x[["glmnet.fit"]])
  filter(coefpaths, lambda == x[[lambdahat]])
}
```

OLS, lasso, and ridge point estimates.
Coefficients are ordered in descending value of $|\hat{\vec{\beta}}_{\mathrm{OLS}}|$.

``` r
bind_rows(
  mutate(tidy(diabetes_map_lm), model = "OLS"),
  mutate(get_glmnet_coef(diabetes_ridge_cv), model = "ridge"),
  mutate(get_glmnet_coef(diabetes_lasso_cv), model = "lasso")) %>%
  mutate(term = if_else(model %in% c("OLS"),
                        str_replace(term, "^x", ""), term)) %>%
  select(model, term, estimate) %>%
  complete(model, term, fill = list(estimate = 0)) %>%
  filter(!term %in% "(Intercept)") %>%
  mutate(term = fct_reorder(term, if_else(model == "OLS", 
                                          abs(estimate), NA_real_),
                            mean, na.rm = TRUE)) %>%
  ggplot(aes(x = term, y = estimate, colour = model)) +
  geom_hline(yintercept = 0, colour = "white", size = 2) +
  geom_point() +
  coord_flip() +
  labs(y = expression(hat(beta)), x = "")
#> Warning: There was 1 warning in `mutate()`.
#> ℹ In argument: `term = fct_reorder(...)`.
#> Caused by warning:
#> ! `fct_reorder()` removing 20 missing values.
#> ℹ Use `.na_rm = TRUE` to silence this message.
#> ℹ Use `.na_rm = FALSE` to preserve NAs.
#> Warning: Using `size` aesthetic for lines was deprecated in ggplot2 3.4.0.
#> ℹ Please use `linewidth` instead.
#> This warning is displayed once per session.
#> Call `lifecycle::last_lifecycle_warnings()` to see where this warning was
#> generated.
```

<img src="regression-shrinkage_files/figure-html/unnamed-chunk-18-1.png" alt="" width="70%" style="display: block; margin: auto;" />
Note that while `tc` has the largest OLS point estimate, both ridge and lasso 
estimate it to be approximately zero.
For the `hdl` coefficient, the lasso and ridge estimates have a different sign than OLS
and are larger in magnitude.

#### Full Bayes

We can estimate this with Stan models and rstanarm.
The rstanarm models are faster.
However, at the moment rstanarm does not provide ridge regression.
Additionally, the Stan models provided will also return the shrinkage parameters, 
effective number of parameters, and local scales.

##### Stan models

1.  Weakly informative priors
1.  Shrinkage with normal priors
1.  Shrinkage with Student t priors
1.  Shrinkage with Laplace priors
1.  Shrinkage with Horseshoe priors


``` r
model_names <- c("lm_normal_1",
                 "lm_shrinkage_normal_1",
                 "lm_shrinkage_student_t_1",
                 "lm_shrinkage_laplace_1",
                 "lm_shrinkage_hs")
models <- map(model_names, function(nm) {
  stan_model(file.path("stan", str_c(nm, ".stan")))
})
names(models) <- model_names
```

This preprocesses the data that will be used by all the models.

``` r
diabetes_standata <- lst(
  X = scale(diabetes$x),
  K = ncol(X),
  N = nrow(X),
  y = as.numeric(scale(diabetes$y)),
  scale_alpha = 10,
  rate_sigma = 1,
  use_log_lik = 1,
  use_y_rep = 1
)
```


``` r
diabetes_standata_winf <- within(diabetes_standata, {
  scale_beta <- rep(2.5, K)
})
fit_normal <- sampling(models[["lm_normal_1"]],
                       data = diabetes_standata_winf)
```


``` r
diabetes_standata_normal <- within(diabetes_standata, {
  df_tau <- 4
  scale_tau <- 2.5
})
fit_normal <- sampling(models[["lm_shrinkage_normal_1"]],
                       data = diabetes_standata_normal,
                       control = list(adapt_delta = 0.95))
#> Warning: There were 1 divergent transitions after warmup. See
#> https://mc-stan.org/misc/warnings.html#divergent-transitions-after-warmup
#> to find out why this is a problem and how to eliminate them.
#> Warning: Examine the pairs() plot to diagnose sampling problems
```


``` r
diabetes_standata_student_t <- within(diabetes_standata, {
  df_tau <- 4
  scale_tau <- 1
  df_lambda <- 2
})
fit_student <- sampling(models[["lm_shrinkage_student_t_1"]], 
                        data = diabetes_standata_student_t,
                        control = list(adapt_delta = 0.99, max_treedepth = 13))
```


``` r
diabetes_nonzero <- lasso_nonzeros(diabetes_lasso_cv)

diabetes_standata_hs <- within(diabetes_standata, {
  scale_tau <- diabetes_nonzero / (K - diabetes_nonzero) / sqrt(N)
  df_tau <- 1
  df_slab <- 25
  scale_slab <- 4
  df_lambda <- 1
})
fit_hs <- sampling(models[["lm_shrinkage_hs"]],
                   data = diabetes_standata_hs,
                   control = list(adapt_delta = 0.99))
#> Warning: There were 18 divergent transitions after warmup. See
#> https://mc-stan.org/misc/warnings.html#divergent-transitions-after-warmup
#> to find out why this is a problem and how to eliminate them.
#> Warning: There were 2 transitions after warmup that exceeded the maximum treedepth. Increase max_treedepth above 10. See
#> https://mc-stan.org/misc/warnings.html#maximum-treedepth-exceeded
#> Warning: Examine the pairs() plot to diagnose sampling problems
```

##### rstanarm

Estimate a model with a weakly informative prior.

``` r
fit_diabetes <- list()
fit_diabetes[["weak_inf"]] <- stan_glm(y ~ x,
         family = gaussian(), 
         prior = normal(location = 0, scale = 2.5, autoscale = TRUE),
         prior_intercept = normal(location = 0, scale = 10, autoscale = TRUE),
         prior_aux = exponential(rate = 1, autoscale = TRUE),
         data = diabetes, refresh = -1)
```

Estimate a model using the hierarchical shrinkage prior included in **rstanarm**.

``` r
tau0 <- 4 / (ncol(diabetes$x) - 4) / sqrt(nrow(diabetes$x))
fit_diabetes[["hs"]] <- 
  stan_glm(y ~ x,
           family = gaussian(), 
           prior = hs(df = 1, 
                      global_df = 1,
                      global_scale = tau0, 
                      slab_df = 25,
                      slab_scale = 2.5 * sd(diabetes$y)),
           data = diabetes)
```

`stan_glm` does not adjust for the scale of the outcome or covariates in the 
slab. 
However, if `slab_df` is set to a low value, such as the default `slab_df = 4`, the tails of the Student-t distribution are wide enough that the data can overcome the prior even if `slab_scale` is narrow.
If `slab_df` is set to a higher number, the narrow tails mean that `slab_scale` must be set to a reasonable value.

Estimate a model with Laplace priors.

``` r
fit_diabetes[["lasso"]] <- stan_glm(y ~ x,
                     family = gaussian(), 
                     prior = lasso(df = 1, location = 0, scale = 2.5,
                                   autoscale = TRUE),
                     prior_intercept = normal(location = 0, scale = 10),
                     prior_aux = exponential(rate = 1, autoscale = TRUE),
                     data = diabetes)
```

## Shrinkage with Correlated Variables

Up until now, the various approaches modeled regression coefficients hierarchically, 
but did not account for correlations between them.
In many cases, theoretical results for them rely upon assuming uncorrelated predictors.

In the MAP case:

-  ridge regression will shrink both correlated variables
-  lasso will arbitrarily shrink one coefficient

In full Bayes, highly correlated variables can produce posteriors that are harder
to sample from. For example, producing divergences.

Some alternative models for correlated variables.

-  Zellner's g-prior

## Variable Selection

Variable selection is closely related to sparse shrinkage methods.
Sparse shrinkage methods can be seen as offering an alternative.

Can sparse shrinkage estimators do variable selection? It depends on
what estimator is being used.

-   MAP - posterior mode. Yes, it can set some coefficients to zero.
-   Posterior mean. No, it only shrinks them.

Note that the shrinkage/not selection properties of the posterior mean also
apply to BMA and the mixture methods.
They will assign some probability to both zero and non-zero values of each coefficient values, so the posterior mean will (almost certainly) be non-zero, even if the posterior includes a point mass at zero.

However, we can calculate the posterior distribution and then use a second step to decide on the "sparse" model.

-   HPD: select the combination of coefficients with the highest posterior density (BMA, spike-and-slab).
-   MPD: select any variables where the median of the probability of inclusion is greater than 0.5 (BMA, spike-and-slab).
-   Ad hoc-rule for horseshoe prior: select if $\kappa_j < 0.5$ (Datta and Ghosh). This is the equivalent of the MPD rule.
-   Decision problem: e.g. projpred, and Hahn and Carvalho.

