test_that("custom activation functions are accepted and used in predict", {
  d <- make_data()
  relu <- function(z) pmax(z, 0)
  a <- rvflnet(d$x, d$y, n_hidden = 10, activation = relu)
  b <- rvflnet(d$x, d$y, n_hidden = 10, activation = "relu")
  expect_true(is.function(get_activation(a)))
  expect_equal(predict(a, d$x[1:5, ], s = 0.01), predict(b, d$x[1:5, ], s = 0.01))
  expect_output(print(a), "Activation: custom function")
  expect_s3_class(cv.rvflnet(d$x, d$y, n_hidden = 10, activation = relu, nfolds = 3), "cv.rvflnet")
})

test_that("invalid activation names still error", {
  d <- make_data()
  expect_error(rvflnet(d$x, d$y, activation = "softplus"))
})

test_that("bias = TRUE keeps W, adds b and is used at predict time", {
  d <- make_data()
  a <- rvflnet(d$x, d$y, n_hidden = 10, activation = "tanh")
  b <- rvflnet(d$x, d$y, n_hidden = 10, activation = "tanh", bias = TRUE)
  expect_identical(a$W, b$W)
  expect_null(a$b)
  expect_length(b$b, 10)
  expect_output(print(b), "Hidden bias: Yes")
  # predict must rebuild exactly the training design matrix
  expect_equal(predict(b, d$x, s = 0.05),
               predict(b$fit, newx = rvflnet:::.rvfl_features(d$x, b$W, b$center, b$scale_vec, "tanh", b$b), s = 0.05))
})

test_that("default print output has no bias line", {
  d <- make_data()
  expect_false(any(grepl("bias", capture.output(print(rvflnet(d$x, d$y, n_hidden = 5))))))
})

test_that("print copes with non-integer n_hidden and NULL seed", {
  d <- make_data()
  m <- suppressWarnings(rvflnet(d$x, d$y, n_hidden = 10.5))
  expect_output(print(m), "Hidden units: 10.5")
  expect_output(print(rvflnet(d$x, d$y, n_hidden = 5, seed = NULL)), "Seed: NULL")
})

test_that("predict checks the number of columns", {
  d <- make_data()
  m <- rvflnet(d$x, d$y, n_hidden = 5)
  expect_error(predict(m, d$x[, 1:2]), "must have 3 columns")
})

test_that("sobol weights work when randtoolbox is available", {
  skip_if_not_installed("randtoolbox")
  d <- make_data()
  m <- cv.rvflnet(d$x, d$y, n_hidden = 8, W_type = "sobol", nfolds = 3)
  expect_equal(dim(m$W), c(3, 8))
})
