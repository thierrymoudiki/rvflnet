test_that("fitting does not disturb the caller's RNG stream", {
  d <- make_data()
  set.seed(999); expected <- runif(3)
  set.seed(999); invisible(rvflnet(d$x, d$y, n_hidden = 5))
  expect_identical(runif(3), expected)
  set.seed(999); invisible(cv.rvflnet(d$x, d$y, n_hidden = 5, nfolds = 3))
  expect_identical(runif(3), expected)
})

test_that("no .Random.seed is left behind if there was none", {
  d <- make_data()
  had <- exists(".Random.seed", envir = globalenv())
  old <- if (had) get(".Random.seed", envir = globalenv())
  on.exit(if (had) assign(".Random.seed", old, envir = globalenv()))
  if (had) rm(".Random.seed", envir = globalenv())
  invisible(rvflnet(d$x, d$y, n_hidden = 5))
  expect_false(exists(".Random.seed", envir = globalenv()))
})
