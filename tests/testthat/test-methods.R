test_that("fitted() equals predict() on training x when store_y = TRUE", {
  d <- make_data()
  m <- rvflnet(d$x, d$y, n_hidden = 10, store_y = TRUE)
  expect_equal(fitted(m, s = 0.05), predict(m, d$x, s = 0.05))
  cm <- cv.rvflnet(d$x, d$y, n_hidden = 10, store_y = TRUE, nfolds = 3)
  expect_equal(fitted(cm), predict(cm, d$x))
  expect_equal(residuals(cm), d$y - predict(cm, d$x))
})

test_that("residuals work for every non-cox family", {
  d <- make_data()
  ys <- families_data(d$x)
  for (fam in names(ys)) {
    cm <- suppressWarnings(cv.rvflnet(d$x, ys[[fam]], family = fam, n_hidden = 8, store_y = TRUE, nfolds = 3))
    r <- residuals(cm)
    expect_true(all(is.finite(r)), info = fam)
    expect_equal(NROW(r), nrow(d$x), info = fam)
  }
  # binomial: factor response, residual = 1{second level} - P(second level)
  cm <- suppressWarnings(cv.rvflnet(d$x, ys$binomial, family = "binomial", n_hidden = 8, store_y = TRUE, nfolds = 3))
  expect_equal(residuals(cm), (ys$binomial == "yes") - predict(cm, d$x))
  # multinomial: residual rows sum to 0
  cm <- suppressWarnings(cv.rvflnet(d$x, ys$multinomial, family = "multinomial", n_hidden = 8, store_y = TRUE, nfolds = 3))
  expect_equal(unname(rowSums(residuals(cm))), rep(0, nrow(d$x)), tolerance = 1e-8)
})

test_that("store_y = FALSE keeps the old errors", {
  d <- make_data()
  m <- rvflnet(d$x, d$y, n_hidden = 5)
  expect_null(m$x)
  expect_error(fitted(m), "store_y = TRUE")
  expect_error(residuals(m), "store_y = TRUE")
  expect_error(predict(m), "store_y = TRUE")
})

test_that("objects saved by 0.1.0 (y stored, no x/b) still predict", {
  d <- make_data()
  m <- rvflnet(d$x, d$y, n_hidden = 5, store_y = TRUE)
  m$x <- NULL; m$b <- NULL
  expect_equal(dim(predict(m, d$x[1:2, ], s = 0.1)), c(2L, 1L))
  expect_warning(expect_null(fitted(m)), "requires training data")
})

test_that("print and summary work for every family", {
  skip_if_not_installed("survival")
  d <- make_data()
  ys <- families_data(d$x)
  set.seed(3)
  ys$cox <- survival::Surv(rexp(nrow(d$x), exp(d$x[, 1])), rbinom(nrow(d$x), 1, 0.8))
  for (fam in names(ys)) {
    m <- suppressWarnings(rvflnet(d$x, ys[[fam]], family = fam, n_hidden = 6))
    cm <- suppressWarnings(cv.rvflnet(d$x, ys[[fam]], family = fam, n_hidden = 6, nfolds = 3))
    expect_output(print(m), "Family", info = fam)
    # summary() returns a summary.rvflnet object; its print method shows the counts
    expect_s3_class(summary(m), "summary.rvflnet")
    expect_output(print(summary(m)), "Hidden features non-zero", info = fam)
    expect_output(print(cm), "lambda.min", info = fam)
    expect_s3_class(summary(cm), "summary.cv.rvflnet")
    expect_output(print(summary(cm)), "Hidden features non-zero", info = fam)
  }
  m <- rvflnet(d$x, ys$cox, family = "cox", n_hidden = 6)
  # all p + n_hidden cox coefficients are counted (none dropped as "intercept")
  cf <- coef(m, s = min(m$fit$lambda))
  expect_output(print(m), sprintf("Non-zero coefficients \\(min lambda\\): %d", sum(as.matrix(cf) != 0)))
  expect_error(residuals(rvflnet(d$x, ys$cox, family = "cox", n_hidden = 6, store_y = TRUE)), "Cox")
})

test_that("cox note describes the default prediction scale correctly", {
  skip_if_not_installed("survival")
  d <- make_data()
  set.seed(3)
  y <- survival::Surv(rexp(nrow(d$x), exp(d$x[, 1])), rbinom(nrow(d$x), 1, 0.8))
  cm <- cv.rvflnet(d$x, y, family = "cox", n_hidden = 6, nfolds = 3)
  expect_equal(predict(cm, d$x[1:4, ]), exp(predict(cm, d$x[1:4, ], type = "link")))
  expect_output(print(cm), "type = 'link'")
})
