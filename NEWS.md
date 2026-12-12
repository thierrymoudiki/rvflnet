# rvflnet 0.1.1

Bug fixes (results of existing default fits are unchanged):

* `activation` now accepts a custom function, as documented.
* `fitted()` and `residuals()` work when `store_y = TRUE` (the training `x`
  is now stored with `y`). Residuals handle factor/count binomial,
  multinomial and mgaussian responses. Cox gives a clear error.
* `print()` no longer fails for multinomial and mgaussian fits, and for cox
  it no longer drops the first coefficient as if it were an intercept.
* `print()` no longer errors on non-integer `n_hidden` or `seed = NULL`.
* The Cox note in `print.cv.rvflnet()` now says correctly that `predict()`
  returns `exp(lp)` by default.
* Fitting no longer changes the caller's random number stream. The caller's
  RNG state is restored on exit (after CV folds are drawn).
* Cox vignette: the C-index is computed with `reverse = TRUE` instead of
  `max(C, 1 - C)`, and the `CoxExample` chunk indexes the right fit.

New features:

* `bias = TRUE` (opt-in, default `FALSE`) adds a random bias to each hidden
  unit.
* Added a testthat test suite.
