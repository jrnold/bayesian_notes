---
knit: "bookdown::render_book"
title: "Updating: A Set of Bayesian Notes"
author: ["Jeffrey B. Arnold"]
url: 'http\://jrnold.github.io/bayesian_notes'
github-repo: jrnold/bayesian_notes
twitter-handle: jrnld
site: bookdown::bookdown_site
bibliography: "bayes.bib"
documentclass: book
---

# Preface {-}

[![No Maintenance Intended](http://unmaintained.tech/badge.svg)](http://unmaintained.tech/)

<div class="alert alert-danger">
These notes are unfinished and certainly full of typos and such.
However, I'm no longer working on these notes. 
</div>

Notes on Bayesian methods - written to supplement CS&SS/STAT 564: Bayesian Statistics for the Social Sciences.

These notes largely focus on the application and theory necessary for quantitative social scientists to successfully apply Bayesian statistical methods.

I also don't hesitate to link to those who have already explained things well, and focus my efforts on places where I haven't found good explanations (or explanations I understand), or places where I need to write notes to deepen my own understanding.

## Notation {-}

| Symbol | Meaning |
|--------|---------|
| $n$ | number of observations, indexed by $i$ |
| $p$ | number of predictors (columns of $\mat{X}$, excluding the intercept) |
| $\vec{x}$, $\mat{X}$ | bold lowercase is a column vector; bold uppercase is a matrix |
| $\mat{X}\T$ | transpose |
| $y \sim \dnorm(\mu, \sigma)$ | "is distributed as"; normal distributions are written with the standard deviation, as in Stan |
| $p(\theta \mid y)$ | densities: prior $p(\theta)$, likelihood $p(y \mid \theta)$, posterior $p(\theta \mid y)$ |
| $\E[\cdot]$, $\var[\cdot]$, $\cov[\cdot, \cdot]$, $\Pr[\cdot]$ | expectation, variance, covariance, probability |
| $\hat{\theta}$ | an estimate of $\theta$ |
| $y^{\rep}$, $y^{\new}$ | replicated data from the posterior predictive distribution; a new observation |
| $S$, $C$ | number of posterior draws and number of chains; draw $s$ of chain $c$ is $\theta_c^{(s)}$ |
| $\ind\{A\}$ | indicator function: 1 if $A$ is true, else 0 |

Parameters are written in lowercase and treated as random in a Bayesian model.
The Stan programs keep Stan's conventional data names, so `N` and `K` in Stan code are $n$ and $p$ in the text.
