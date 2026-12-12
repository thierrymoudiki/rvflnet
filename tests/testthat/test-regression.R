# Values below were produced by rvflnet 0.1.0. Default fits must not change.

test_that("default rvflnet fit matches 0.1.0 output", {
  d <- make_data()
  m <- rvflnet(d$x, d$y, n_hidden = 10, activation = "tanh", seed = 42)
  expect_equal(sum(m$W), 2.05760504437477, tolerance = 1e-10)
  expect_equal(as.numeric(predict(m, d$x[1:3, ], s = 0.01)),
               c(-1.51207055873292, -1.37534526229579, 1.04934986553360),
               tolerance = 1e-6)
})

test_that("default cv.rvflnet fit (incl. CV folds) matches 0.1.0 output", {
  d <- make_data()
  cm <- cv.rvflnet(d$x, d$y, n_hidden = 10, seed = 42, nfolds = 4)
  expect_equal(cm$cvfit$lambda.min, 0.112350757082758, tolerance = 1e-6)
  expect_equal(cm$cvfit$cvm[1:2], c(1.99413060504583, 1.93401433280666), tolerance = 1e-6)
})

test_that("fits depend on `seed`, not on the caller's RNG state", {
  d <- make_data()
  set.seed(1); a <- cv.rvflnet(d$x, d$y, n_hidden = 10, seed = 5, nfolds = 4)
  set.seed(2); b <- cv.rvflnet(d$x, d$y, n_hidden = 10, seed = 5, nfolds = 4)
  expect_identical(a$W, b$W)
  expect_identical(a$cvfit$cvm, b$cvfit$cvm)
})
