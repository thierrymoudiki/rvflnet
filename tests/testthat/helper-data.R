make_data <- function(n = 80, p = 3) {
  set.seed(123)
  x <- matrix(rnorm(n * p), n, p)
  y <- x[, 1] - x[, 2]^2 + rnorm(n, 0, 0.1)
  list(x = x, y = y)
}

families_data <- function(x) {
  n <- nrow(x)
  set.seed(9)
  list(
    gaussian    = x[, 1] + rnorm(n),
    binomial    = factor(ifelse(x[, 1] + rnorm(n) > 0, "yes", "no")),
    poisson     = rpois(n, exp(0.3 * x[, 1])),
    multinomial = factor(cut(x[, 1] + rnorm(n, 0, 0.5), 3, labels = c("a", "b", "c"))),
    mgaussian   = cbind(a = x[, 1] + rnorm(n), b = x[, 2] + rnorm(n))
  )
}
