---
output: html_document
editor_options:
  chunk_output_type: console
---

# Separation {#separtion}

## Prerequisites {-}


``` r
library("rstan")
#> Warning: package 'rstan' was built under R version 4.6.2
#> Warning: package 'StanHeaders' was built under R version 4.6.2
library("rstanarm")
library("tidyverse")
library("recipes")
library("jrnold.bayes.notes")
```

## Introduction

Separation is when a predictor perfectly predicts a binary response variable [@Rainey2016a, @Zorn2005a].

For classification problems, there are three cases.

-   *complete separation*: the predictor perfectly predicts both 0's and 1's.
-   *quasi-complete separation*: the predictor perfectly predicts either 0's or 1's.
-   *overlap*: the predictor does not perfectly predict either 0's or 1's.

Both **complete separation** and **quasi-complete** separation cause problems for binomial maximum likelihood estimators.

## Complete Separation

The following data is an example of data with complete separation.[^fake-separation]

``` r
CompleteSeparation
#> # A tibble: 8 × 3
#>       y    x1    x2
#>   <dbl> <dbl> <dbl>
#> 1     0     1     3
#> 2     0     2     2
#> 3     0     3    -1
#> 4     0     3    -1
#> 5     1     5     2
#> 6     1     6     4
#> # ℹ 2 more rows
```


``` r
count(CompleteSeparation, y, x1) %>%
  group_by(x1) %>%
  mutate(p = n / sum(n)) %>%
  select(-n) %>%
  spread(y, p, fill = 0)
#> # A tibble: 7 × 3
#> # Groups:   x1 [7]
#>      x1   `0`   `1`
#>   <dbl> <dbl> <dbl>
#> 1     1     1     0
#> 2     2     1     0
#> 3     3     1     0
#> 4     5     0     1
#> 5     6     0     1
#> 6    10     0     1
#> # ℹ 1 more row
```
The variable `x1` perfectly separates `y`, since when `x1 <= 3`, `y = 0`,
and when `x1 > 3`, `y = 1`.

The MLE of the binomial likelihood with a logistic link function for this data has a finite log-likelihood, but the optimal line is a step function. This pushes the coefficient for the separating variable to $\infty$.

``` r
ggplot(CompleteSeparation, aes(x = x1, y = y)) +
  geom_point() +
  geom_smooth(method = "glm", formula = y ~ x, se = FALSE,
              method.args = list(family = binomial()), colour = "gray")
#> Warning: glm.fit: fitted probabilities numerically 0 or 1 occurred
```

<img src="separation_files/figure-html/unnamed-chunk-4-1.png" alt="" width="70%" style="display: block; margin: auto;" />

If we estimate a binomial model with this data, it will warn that some observations have predicted probabilities close to zero or one.

``` r
fit_cs1 <- glm(y ~ x1 + x2, data = CompleteSeparation, family = binomial())
#> Warning: glm.fit: fitted probabilities numerically 0 or 1 occurred
summary(fit_cs1)
#> 
#> Call:
#> glm(formula = y ~ x1 + x2, family = binomial(), data = CompleteSeparation)
#> 
#> Coefficients:
#>              Estimate Std. Error z value Pr(>|z|)
#> (Intercept)    -66.10  183471.72       0        1
#> x1              15.29   27362.84       0        1
#> x2               6.24   81543.72       0        1
#> 
#> (Dispersion parameter for binomial family taken to be 1)
#> 
#>     Null deviance: 1.1090e+01  on 7  degrees of freedom
#> Residual deviance: 4.5454e-10  on 5  degrees of freedom
#> AIC: 6
#> 
#> Number of Fisher Scoring iterations: 24
```
Additionally, the standard errors are implausibly large.

## Quasi-Separation

The following generated data is an example of quasi-separation.[^quasi-separation]

``` r
knitr::kable(QuasiSeparation)
```



|  y| x1| x2|
|--:|--:|--:|
|  0|  1|  3|
|  0|  2|  0|
|  0|  3| -1|
|  0|  3|  4|
|  1|  3|  1|
|  1|  4|  0|
|  1|  5|  2|
|  1|  6|  7|
|  1| 10|  3|
|  1| 11|  4|



The variable `x1` *almost* separates `y`.
When `x1 < 3`, `y = 0`, and when `x1 > 3`, `y = 1`.
Only when `x1 = 3`, does `y` take values of both 0 and 1.

``` r
count(QuasiSeparation, y, x1) %>%
  group_by(x1) %>%
  mutate(p = n / sum(n)) %>%
  select(-n) %>%
  spread(y, p, fill = 0)
#> # A tibble: 8 × 3
#> # Groups:   x1 [8]
#>      x1   `0`   `1`
#>   <dbl> <dbl> <dbl>
#> 1     1 1     0    
#> 2     2 1     0    
#> 3     3 0.667 0.333
#> 4     4 0     1    
#> 5     5 0     1    
#> 6     6 0     1    
#> # ℹ 2 more rows
```

In the quasi-separation case, like the complete separation case, the best line is something close to a step function.
Unlike the **complete separation** case, the coefficient for the separating variable takes a finite, but very large value.

``` r
ggplot(QuasiSeparation, aes(x = x1, y = y)) +
  geom_point() +
  geom_smooth(method = "glm", formula = y ~ x, se = FALSE,
              method.args = list(family = binomial()), colour = "gray")
#> Warning: glm.fit: fitted probabilities numerically 0 or 1 occurred
```

<img src="separation_files/figure-html/unnamed-chunk-7-1.png" alt="" width="70%" style="display: block; margin: auto;" />


``` r
fit_qs1 <- glm(y ~ x1 + x2, data = QuasiSeparation, family = binomial())
#> Warning: glm.fit: fitted probabilities numerically 0 or 1 occurred
summary(fit_qs1)
#> 
#> Call:
#> glm(formula = y ~ x1 + x2, family = binomial(), data = QuasiSeparation)
#> 
#> Coefficients:
#>              Estimate Std. Error z value Pr(>|z|)
#> (Intercept)   -58.076  17511.903     0.0     1.00
#> x1             19.178   5837.301     0.0     1.00
#> x2             -0.121      0.610    -0.2     0.84
#> 
#> (Dispersion parameter for binomial family taken to be 1)
#> 
#>     Null deviance: 13.4602  on 9  degrees of freedom
#> Residual deviance:  3.7792  on 7  degrees of freedom
#> AIC: 9.779
#> 
#> Number of Fisher Scoring iterations: 21
```

## Weak Priors

While the likelihood is unidentified, weakly informative priors on the regression coefficients will deal with separation.
$$
\beta_j \sim \dnorm(0, 2.5)
$$
where all the columns of $\mathtt{x}$ are assumed to have unit variance (or be otherwise standardized).
The half-Cauchy prior, $\dhalfcauchy(0, 2.5)$, suggested in @GelmanJakulinPittauEtAl2008a is insufficiently informative to deal with separation [@GhoshLiMitra2015a], but finite-variance weakly informative Student-t or Normal distributions will work.

These are the priors suggested by [Stan](https://github.com/stan-dev/stan/wiki/Prior-Choice-Recommendations) and
used by default in **rstanarm** [stan_glm](https://www.rdocumentation.org/packages/rstanarm/topics/stan_glm).

When estimated with `stan_glm()`, the coefficients of both the complete separation and quasi-separated data are finite.

``` r
fit_cs2 <- stan_glm(y ~ x1 + x2, data = CompleteSeparation,
                    family = binomial())
summary(fit_cs2)
```

``` r
fit_qs2 <- stan_glm(y ~ x1 + x2, data = QuasiSeparation, family = binomial())
summary(fit_qs2)
```

## Example: Support of ACA Medicaid Expansion

This example is from @Rainey2016a from the original paper @BarrilleauxRainey2014a
with replication code [here](https://github.com/carlislerainey/separation).
Load the data included in the **jrnold.bayes.notes** package:

``` r
data("politics_and_need", package = "jrnold.bayes.notes")
```

The observations are the governors of the US states.
The outcome variable is their votes on the Affordable Care Act (ACA) Medicaid Expansion.
The dataset includes multiple predictors, including whether the governor is a Republican (`gop_governor`).
All Democratic governors supported the expansion (`gop_governor == 0`),
and only Republican governors (`gop_governor == 1`) opposed it (though not all).

``` r
# count(politics_and_need, gop_governor, oppose_expansion)
```
This is a case of quasi-separation.

What happens when this model is estimated with MLE by `glm()`?

``` r
aca_fmla <-
  oppose_expansion ~ gop_governor + percent_favorable_aca + gop_leg +
         percent_uninsured + bal2012 + multiplier + percent_nonwhite +
         percent_metro
fit_aca1 <- glm(aca_fmla, data = politics_and_need, family = binomial())
summary(fit_aca1)
#> 
#> Call:
#> glm(formula = aca_fmla, family = binomial(), data = politics_and_need)
#> 
#> Coefficients:
#>                        Estimate Std. Error z value Pr(>|z|)
#> (Intercept)           -1.94e+01   3.22e+03   -0.01     1.00
#> gop_governor           2.03e+01   3.22e+03    0.01     0.99
#> percent_favorable_aca  7.31e-03   8.88e-02    0.08     0.93
#> gop_leg                2.43e+00   1.48e+00    1.64     0.10
#> percent_uninsured      1.12e-01   2.72e-01    0.41     0.68
#> bal2012               -7.12e-04   1.14e-02   -0.06     0.95
#> multiplier            -3.22e-01   1.08e+00   -0.30     0.77
#> percent_nonwhite       4.52e-02   8.25e-02    0.55     0.58
#> percent_metro         -7.75e-02   4.74e-02   -1.64     0.10
#> 
#> (Dispersion parameter for binomial family taken to be 1)
#> 
#>     Null deviance: 62.687  on 49  degrees of freedom
#> Residual deviance: 31.710  on 41  degrees of freedom
#> AIC: 49.71
#> 
#> Number of Fisher Scoring iterations: 19
```

Now estimate with **rstanarm** using the default weakly informative priors.

``` r
fit_aca2 <- stan_glm(aca_fmla, data = politics_and_need,
                     family = "binomial",
                     show_messages = FALSE, refresh = -1,
                     verbose = FALSE)
```

``` r
summary(fit_aca2)
#> 
#> Model Info:
#>  function:     stan_glm
#>  family:       binomial [logit]
#>  formula:      oppose_expansion ~ gop_governor + percent_favorable_aca + gop_leg + 
#> 	   percent_uninsured + bal2012 + multiplier + percent_nonwhite + 
#> 	   percent_metro
#>  algorithm:    sampling
#>  sample:       4000 (posterior sample size)
#>  priors:       see help('prior_summary')
#>  observations: 50
#>  predictors:   9
#> 
#> Estimates:
#>                         mean   sd    10%   50%   90%
#> (Intercept)            -5.1    5.5 -12.2  -4.9   1.6
#> gop_governor            5.4    2.2   2.7   5.2   8.3
#> percent_favorable_aca   0.0    0.1  -0.1   0.0   0.1
#> gop_leg                 2.7    1.5   0.9   2.6   4.6
#> percent_uninsured       0.1    0.2  -0.1   0.1   0.4
#> bal2012                 0.0    0.0   0.0   0.0   0.0
#> multiplier             -0.3    1.1  -1.7  -0.3   1.1
#> percent_nonwhite        0.0    0.1   0.0   0.0   0.1
#> percent_metro          -0.1    0.0  -0.1  -0.1   0.0
#> 
#> Fit Diagnostics:
#>            mean   sd   10%   50%   90%
#> mean_PPD 0.3    0.1  0.2   0.3   0.4  
#> 
#> The mean_ppd is the sample average posterior predictive distribution of the outcome variable (for details see help('summary.stanreg')).
#> 
#> MCMC diagnostics
#>                       mcse Rhat n_eff
#> (Intercept)           0.1  1.0  2401 
#> gop_governor          0.0  1.0  2193 
#> percent_favorable_aca 0.0  1.0  2499 
#> gop_leg               0.0  1.0  3215 
#> percent_uninsured     0.0  1.0  2353 
#> bal2012               0.0  1.0  2479 
#> multiplier            0.0  1.0  3087 
#> percent_nonwhite      0.0  1.0  2236 
#> percent_metro         0.0  1.0  2906 
#> mean_PPD              0.0  1.0  4056 
#> log-posterior         0.1  1.0  1402 
#> 
#> For each parameter, mcse is Monte Carlo standard error, n_eff is a crude measure of effective sample size, and Rhat is the potential scale reduction factor on split chains (at convergence Rhat=1).
```

## Questions

-   Estimate the model using `stan_glm()` with a flat prior, and a Student-t
    distribution with `df = 3`. Compare the coefficient estimates and the
    efficiency ($\hat{R}$, ESS).

-   @GhoshLiMitra2015a suggest that a Half-Cauchy prior distribution is
    insufficient for dealing with separation. Try estimating this model with
    a Cauchy prior with a scale of 2.5. Compare the coefficient estimates
    and efficiency ($\hat{R}$, ESS).

-   See the other application in @Rainey2016a on nuclear proliferation and
    war. Replicate the analysis with the informative, skeptical, and
    enthusiastic priors.  The data can be found at [carlislerainey/priors-for-separation](https://github.com/carlislerainey/priors-for-separation/tree/master/bm-replication).

## References

See @AlbertAnderson1984a, @HeinzeSchemper2002a, and @Heinze2006a for discussion
about separation.

@Rainey2016a provides a mixed MLE/Bayesian simulation based approach to apply a prior to the variable with separation, while keeping the other coefficients at their MLE values.
Since the results are highly sensitive to the prior, multiple priors should be tried (informative, skeptical, and enthusiastic).

@Firth1993a suggests a data-driven Jeffreys invariant prior. This prior was also recommended in @Zorn2005a.

@GreenlandMansournia2015a suggest a log-F prior distribution which has an intuitive interpretation related to the number of observations.

[^fake-separation]: [FAQ: What is Complete or Quasi-Complete Separation in Logistic/Probit Regression and How do We Deal With Them?](https://stats.idre.ucla.edu/other/mult-pkg/faq/general/faqwhat-is-complete-or-quasi-complete-separation-in-logisticprobit-regression-and-how-do-we-deal-with-them/)
