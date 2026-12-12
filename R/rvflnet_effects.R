# =========================================================
# POINTWISE MARGINAL EFFECTS FOR RVFLNET, via summary()
# (inspired by summary.krls() in package KRLS)
# =========================================================
#
# CHANGES vs previous version
# ---------------------------
# 1. BOOTSTRAP RNG BUG (the important one): .rvfl_boot_refit() calls
#    rvflnet(..., seed = object$seed) on every replicate, on purpose --
#    that's what keeps the random hidden-layer weights W identical across
#    refits (W depends only on p/n_hidden/W_type/seed, never on the
#    data). But rvflnet() internally does set.seed(seed) before drawing
#    W, which means every refit call resets the GLOBAL RNG to the same
#    fixed state. The previous version drew
#    idx <- sample.int(n, n, replace = TRUE) *inside* the loop, after the
#    previous iteration's refit -- so every sample.int() call from
#    replicate 2 onward started from that same fixed post-refit RNG
#    state and drew the SAME resample every time. The bootstrap "SE" was
#    effectively estimated from 1-2 distinct resamples repeated R times,
#    understating it arbitrarily. Fixed by drawing all R resampling index
#    vectors up front, before any refit touches the RNG, and by restoring
#    the caller's own RNG state afterwards (summary() now has no global
#    side effect).
# 2. PROGRESS BAR: the bootstrap loop now displays progress (base R
#    utils::txtProgressBar, no new dependency), one tick per replicate,
#    including failed/skipped ones so the ETA stays honest. Controlled by
#    `progress` (default interactive()).
# 3. STUDENT-T INFERENCE: AME/SE is referred to a Student-t distribution
#    with df = (successful bootstrap replicates - 1), not a normal
#    distribution -- the SE is itself estimated from R replicates, so the
#    normal approximation understates tail uncertainty for small R.
#    Columns: "t value"/"Pr(>|t|)"; "t CI" using t_{0.975,df}. The
#    percentile CI is kept alongside it (no distributional assumption),
#    so the two can legitimately differ for small R.
# 4. SIGNIFICANCE STARS: an lm-style "Signif" column (*** < 0.001,
#    ** < 0.01, * < 0.05, . < 0.1), with the usual legend in print().
# 5. Bootstrap warnings are collected and deduplicated (one summary
#    warning instead of up to R copies of the same message), and replicate
#    failures no longer abort the whole bootstrap.
# 6. The (previously duplicated) effects/inference printing of the two
#    print methods is factored into .print_effects_block().
#
# summary() builds and returns an object of class "summary.rvflnet" (or
# "summary.cv.rvflnet"); a separate print.summary.* method does the
# formatting. Without `x`, output matches the original summary.rvflnet
# (model info + non-zero coefficient counts). Pass `x` to additionally
# get a KRLS-style effects table.
#
# Why effects need `x`
# ---------------------
# coef.rvflnet()/coef.cv.rvflnet() live in the augmented
# [original features | random hidden features] space. The augmented
# coefficients are not directly interpretable as marginal effects of the
# original inputs, because hidden-unit coefficients multiply nonlinear
# transformations of those inputs -- exactly the problem KRLS solves for
# kernel ridge regression. The derivative of fitted(x) w.r.t. an original
# input does exist analytically given the fitted network; the issue is
# that it *varies* over the covariate space, so a single global
# coefficient can't summarize it. KRLS's answer, adopted here: evaluate
# d(fitted)/dx_j pointwise at a sample of points (typically the training
# x), and summarize the resulting distribution (mean = average marginal
# effect, AME; quantiles = effect heterogeneity), rather than reporting
# one number.
#
# Two ways to get the pointwise derivative
# -----------------------------------------
# fitted(x) = intercept + x %*% beta_orig + g(scale(x) %*% W) %*% beta_hidden
#
# ANALYTIC (method = "analytic", the default): differentiate this formula
# directly via the chain rule --
#   d(eta)/dx_j = beta_orig_j + sum_k beta_hidden_k * g'(z_k) * W[j,k] / scale_vec[j]
# for built-in activations (tanh/sigmoid/relu/identity), g' is known in
# closed form; for a non-identity glmnet link (binomial/poisson/cox), one
# more factor d(mu)/d(eta) (mu(1-mu), mu, mu respectively) chains this to
# the response scale; for multinomial, all classes share the same hidden
# layer so the shared d(eta_k)/dx_j is computed once per class and
# combined via the softmax Jacobian; for mgaussian, each response column
# is an independent linear head on the shared hidden layer (no coupling).
# This needs one matrix computation per evaluation (no step size, exact
# for built-in activations, well-defined even for a constant column) --
# versus 2p predict() calls for the finite-difference version below.
#
# FINITE DIFFERENCE (method = "finite_difference"): central differences
# of predict() itself. Slower (2p predict() calls) and subject to
# rel_step tuning and zero-variance-column edge cases, but makes no
# assumption about the model's internal structure at all -- useful as a
# cross-check on the analytic path, or if that internal structure ever
# changes in a way these formulas don't anticipate.
#
# For a custom (user-supplied) activation function, there's no built-in
# closed-form g'; supply one via `activation_deriv`, or let it fall back
# to a numeric derivative of the scalar activation itself (cheap, stable
# 1-D differentiation -- not the fragile whole-model finite difference).
#
# Bootstrap inference details
# ----------------------------
# AME standard errors here condition on the fixed evaluation sample `x`
# (they capture uncertainty in the *fitted coefficients*, via resampled
# refits with W held fixed, not sampling variability in which points get
# evaluated). For each input j, the AME is the mean of the pointwise
# effects and its SE is the sample SD of the R successful replicate AMEs.
# Referring AME/SE to N(0,1) implicitly treats that SD as known; since it
# is estimated from R values, the pivot is referred to a Student-t with
# df = R_used - 1 instead (identical to N(0,1) as R -> Inf, slightly
# wider CIs / larger p-values for small R). The percentile CI stays
# purely empirical, so the two intervals shown can legitimately differ
# for small R.

# ---------------------------------------------------------
# 0. Lambda resolution (shared by every function below)
# ---------------------------------------------------------
# Resolves `s` to a single fixed numeric lambda, once, so that
# rvfl_effects(), the base coefficient summary, and every bootstrap
# replicate all evaluate at *exactly* the same penalty.

.rvfl_resolve_s <- function(object, s) {
  if (!is.null(s) && length(s) != 1) {
    stop("`s` must be a single value (e.g. \"lambda.min\", \"lambda.1se\", or a numeric scalar), not a vector.")
  }
  if (inherits(object, "cv.rvflnet")) {
    if (is.null(s)) s <- "lambda.min"
    if (identical(s, "lambda.min")) return(object$cvfit$lambda.min)
    if (identical(s, "lambda.1se")) return(object$cvfit$lambda.1se)
    if (!is.numeric(s)) stop("`s` must be \"lambda.min\", \"lambda.1se\", or numeric for a cv.rvflnet object.")
    return(as.numeric(s))
  } else {
    if (is.null(s)) return(min(object$fit$lambda))
    if (!is.numeric(s)) stop("`s` must be numeric for an rvflnet (non-CV) object.")
    return(as.numeric(s))
  }
}

# ---------------------------------------------------------
# 1. Analytic derivative machinery
# ---------------------------------------------------------

# g'(z) in closed form, as a function of the PRE-activation value z, so
# no separate forward pass is needed just to obtain the derivative.
.rvfl_builtin_activation_deriv <- function(activation) {
  switch(activation,
         tanh     = function(z) 1 - tanh(z)^2,
         sigmoid  = function(z) { p <- 1 / (1 + exp(-z)); p * (1 - p) },
         identity = function(z) matrix(1, nrow(z), ncol(z)),
         relu     = function(z) (z > 0) * 1,  # subgradient 0 at z == 0 (measure-zero in practice)
         NULL
  )
}

# Resolves the g'(z) function to use: a user-supplied `activation_deriv`,
# a built-in closed form, or -- for a custom activation with neither --
# a numeric derivative of the scalar activation function itself.
.rvfl_resolve_gprime <- function(activation, activation_deriv, h = 1e-6) {
  if (!is.null(activation_deriv)) return(activation_deriv)
  if (is.function(activation)) {
    g <- activation
    warning("Custom activation with no `activation_deriv` supplied: falling back to a numeric derivative of the activation function itself (not of the whole model).")
    return(function(z) (g(z + h) - g(z - h)) / (2 * h))
  }
  bi <- .rvfl_builtin_activation_deriv(activation)
  if (is.null(bi)) stop(sprintf("No analytic derivative available for activation '%s'.", activation))
  bi
}

# dmu/deta for the glmnet families with a single linear predictor
# (gaussian/binomial/poisson/cox). Not used for multinomial (softmax
# coupling, handled separately) or mgaussian (identity link, handled inline).
.rvfl_mean_deriv <- function(family, eta) {
  switch(family,
         gaussian = rep(1, length(eta)),
         binomial = { mu <- 1 / (1 + exp(-eta)); mu * (1 - mu) },
         poisson  = exp(eta),
         cox      = exp(eta),  # relative risk = exp(linear predictor)
         stop(sprintf("Analytic response-scale derivative not implemented for family '%s'.", family))
  )
}

# Core d(eta)/dx computation shared across every family/class: everything
# up to "which linear combination of hidden units" is identical; only the
# coefficient vector (beta_orig, beta_hidden) differs by family/class.
.rvfl_deta_dx <- function(x, W, center, scale_vec, gprime_fun,
                          beta_orig, beta_hidden, include_original) {
  x_scaled <- scale(x, center = center, scale = scale_vec)
  Zlin <- x_scaled %*% W                # n x H, pre-activation
  Gp <- gprime_fun(Zlin)                # n x H, g'(z) elementwise

  WB <- sweep(W, 2, beta_hidden, `*`)   # p x H, column k scaled by beta_hidden_k
  deriv <- Gp %*% t(WB)                 # n x p
  deriv <- sweep(deriv, 2, scale_vec, `/`)

  if (include_original) deriv <- sweep(deriv, 2, beta_orig, `+`)
  deriv
}

# Splits an augmented coefficient matrix/column (intercept + p original +
# n_hidden hidden) into (beta_orig, beta_hidden), used for every
# non-multi family and for one class/column at a time otherwise.
.rvfl_split_coef <- function(cm, p, include_original) {
  cm <- as.matrix(cm)
  if (include_original) {
    list(beta_orig = cm[2:(p + 1), 1], beta_hidden = cm[(p + 2):nrow(cm), 1])
  } else {
    list(beta_orig = rep(0, p), beta_hidden = cm[-1, 1])
  }
}

# ---------------------------------------------------------
# 2. Pointwise marginal effects: analytic or finite-difference
# ---------------------------------------------------------

#' Pointwise marginal effects for an rvflnet / cv.rvflnet model
#'
#' Computes d(fitted)/dx_j at each row of `newdata`, for every original
#' input j, either analytically (default) or via central finite
#' differences through predict().
#'
#' @param object rvflnet or cv.rvflnet object
#' @param newdata matrix/data.frame of points at which to evaluate effects
#' @param s lambda; NULL uses the model default (min lambda for rvflnet,
#'   "lambda.min" for cv.rvflnet). Must resolve to a single value.
#' @param type "response" (effect on the mean, e.g. probability for
#'   binomial) or "link" (effect on the linear predictor); identical for
#'   family = "gaussian"/"mgaussian"
#' @param class_of for family = "multinomial" (a class label or integer
#'   index) or "mgaussian" (a response column name or integer index):
#'   which single column of the multi-column prediction to differentiate.
#'   Required for those two families, ignored otherwise.
#' @param method "analytic" (default; exact for built-in activations, one
#'   matrix computation) or "finite_difference" (central differences
#'   through predict(); useful as a cross-check, or if the model's
#'   internal structure is customized in a way the analytic formulas
#'   don't anticipate)
#' @param activation_deriv optional function g'(z) for a custom
#'   (user-supplied) activation, used only when method = "analytic". If
#'   omitted for a custom activation, falls back to a numeric derivative
#'   of the activation function itself.
#' @param rel_step relative step size (as a fraction of each column's SD)
#'   used only when method = "finite_difference"; ignored otherwise. For
#'   a single-row `newdata`, SD is undefined and rel_step is used
#'   directly as an absolute step instead.
#'
#' @return list with `deriv` (n x p matrix of pointwise derivatives),
#'   `fitted` (fitted value at each row), and `method` (which path was used)
#' @export
rvfl_effects <- function(object, newdata, s = NULL,
                         type = c("response", "link"),
                         class_of = NULL,
                         method = c("analytic", "finite_difference"),
                         activation_deriv = NULL,
                         rel_step = 1e-4) {

  if (!inherits(object, "rvflnet") && !inherits(object, "cv.rvflnet")) {
    stop("object must be of class 'rvflnet' or 'cv.rvflnet'")
  }
  type <- match.arg(type)
  method <- match.arg(method)
  s <- .rvfl_resolve_s(object, s)  # always a single numeric lambda from here on

  x <- as.matrix(newdata)
  if (ncol(x) != object$p) {
    stop(sprintf("newdata must have %d columns (got %d)", object$p, ncol(x)))
  }
  n <- nrow(x); p <- ncol(x)
  vnames <- colnames(x)
  if (is.null(vnames)) vnames <- paste0("X", seq_len(p))

  needs_class <- object$family %in% c("multinomial", "mgaussian")
  if (needs_class) {
    if (is.null(class_of)) {
      stop(sprintf(
        "family = '%s' has a multi-column prediction: pass `class_of` (a %s, or an integer index) identifying which one to differentiate.",
        object$family, if (object$family == "multinomial") "class label" else "response column name"
      ))
    }
    if (is.factor(class_of)) class_of <- as.character(class_of)
    if (length(class_of) != 1) stop("`class_of` must identify exactly one class/response column.")
  }

  # predict() for multinomial/mgaussian can return an (n x K x 1) array
  # even for a single lambda; everything else returns a plain (n x 1)
  # column. Reduce either case to the one numeric vector requested.
  predict_vec <- function(xx, ptype = type) {
    pr <- predict(object, newx = xx, s = s, type = ptype)
    if (needs_class) {
      if (length(dim(pr)) == 3) pr <- pr[, , 1]
      col <- if (is.character(class_of)) match(class_of, colnames(pr)) else as.integer(class_of)
      if (is.na(col) || col < 1 || col > ncol(pr)) {
        stop(sprintf("class_of = '%s' not found/valid; available columns: %s",
                     class_of, paste(colnames(pr), collapse = ", ")))
      }
      as.numeric(pr[, col])
    } else {
      as.numeric(pr)
    }
  }

  fitted0 <- predict_vec(x)

  # -----------------------------------------------------
  # Finite-difference path
  # -----------------------------------------------------
  if (method == "finite_difference") {
    if (length(rel_step) != 1L || !is.finite(rel_step) || rel_step <= 0) {
      stop("rel_step must be a positive finite scalar.")
    }
    if (n == 1) {
      step <- rep(rel_step, p)
      zero_var <- rep(FALSE, p)
    } else {
      col_sd <- apply(x, 2, stats::sd)
      zero_var <- !is.finite(col_sd) | col_sd < 1e-8
      step <- pmax(rel_step * col_sd, 1e-6)
    }
    deriv <- matrix(NA_real_, n, p, dimnames = list(NULL, vnames))
    for (j in seq_len(p)) {
      if (zero_var[j]) next
      xp <- x; xp[, j] <- xp[, j] + step[j]
      xm <- x; xm[, j] <- xm[, j] - step[j]
      deriv[, j] <- (predict_vec(xp) - predict_vec(xm)) / (2 * step[j])
    }
    if (any(zero_var)) {
      warning(sprintf("Zero/near-zero-variance column(s) in newdata skipped (derivative set to NA): %s",
                      paste(vnames[zero_var], collapse = ", ")))
    }
    return(list(deriv = deriv, fitted = fitted0, method = "finite_difference"))
  }

  # -----------------------------------------------------
  # Analytic path
  # -----------------------------------------------------
  gprime_fun <- .rvfl_resolve_gprime(object$activation, activation_deriv)

  if (object$family == "multinomial") {
    coefs <- coef(object, s = s)  # list of matrices, one per class
    classes <- names(coefs)
    deriv_by_class <- lapply(coefs, function(cm) {
      sp <- .rvfl_split_coef(cm, p, object$include_original)
      .rvfl_deta_dx(x, object$W, object$center, object$scale_vec, gprime_fun,
                    sp$beta_orig, sp$beta_hidden, object$include_original)
    })

    if (type == "link") {
      col <- if (is.character(class_of)) class_of else classes[as.integer(class_of)]
      if (!(col %in% classes)) {
        stop(sprintf("class_of = '%s' not found; available classes: %s", col, paste(classes, collapse = ", ")))
      }
      deriv <- deriv_by_class[[col]]
    } else {
      # response scale: probabilities couple across classes via softmax,
      # so d(p_k)/dx_j = p_k * (d(eta_k)/dx_j - sum_k' p_k' * d(eta_k')/dx_j)
      p_all <- predict(object, newx = x, s = s, type = "response")
      if (length(dim(p_all)) == 3) p_all <- p_all[, , 1]
      col_idx <- if (is.character(class_of)) match(class_of, colnames(p_all)) else as.integer(class_of)
      if (is.na(col_idx) || col_idx < 1 || col_idx > ncol(p_all)) {
        stop(sprintf("class_of = '%s' not found/valid; available columns: %s",
                     class_of, paste(colnames(p_all), collapse = ", ")))
      }
      weighted_sum <- matrix(0, n, p)
      for (k in seq_along(classes)) {
        weighted_sum <- weighted_sum + p_all[, k] * deriv_by_class[[classes[k]]]
      }
      deriv <- p_all[, col_idx] * (deriv_by_class[[classes[col_idx]]] - weighted_sum)
    }

  } else if (object$family == "mgaussian") {
    coefs <- coef(object, s = s)  # list of matrices, one per response column
    cols <- names(coefs)
    col <- if (is.character(class_of)) class_of else cols[as.integer(class_of)]
    if (!(col %in% cols)) {
      stop(sprintf("class_of = '%s' not found; available response columns: %s", col, paste(cols, collapse = ", ")))
    }
    sp <- .rvfl_split_coef(coefs[[col]], p, object$include_original)
    # identity link, and response columns are NOT coupled -- no chain-rule
    # multiplier needed, "response" and "link" coincide
    deriv <- .rvfl_deta_dx(x, object$W, object$center, object$scale_vec, gprime_fun,
                           sp$beta_orig, sp$beta_hidden, object$include_original)

  } else {
    # gaussian / binomial / poisson / cox: single coefficient vector
    sp <- .rvfl_split_coef(coef(object, s = s), p, object$include_original)
    deriv <- .rvfl_deta_dx(x, object$W, object$center, object$scale_vec, gprime_fun,
                           sp$beta_orig, sp$beta_hidden, object$include_original)
    if (type == "response" && object$family != "gaussian") {
      eta <- as.numeric(predict(object, newx = x, s = s, type = "link"))
      m <- .rvfl_mean_deriv(object$family, eta)
      deriv <- m * deriv  # m has length n == nrow(deriv): recycles row-wise across all columns
    }
  }

  colnames(deriv) <- vnames
  list(deriv = deriv, fitted = fitted0, method = "analytic")
}

# ---------------------------------------------------------
# 3. Bootstrap refit helper (for AME standard errors)
# ---------------------------------------------------------
# Keeps the architecture fixed (same n_hidden/activation/W_type/seed ->
# identical W, which depends only on p/n_hidden/W_type/seed, never on the
# data) and re-estimates only the glmnet coefficients on a bootstrap
# resample of (x, y), always at the single fixed `s` resolved once by the
# caller. `fit_args` lets the caller pass through any extra glmnet
# hyperparameters used in the original fit (alpha, standardize,
# penalty.factor, lower.limits, upper.limits, ...).
#
# IMPORTANT: this calls rvflnet(seed = object$seed), which internally
# does set.seed(seed) to draw W. That means calling this resets the
# GLOBAL RNG to a fixed state as a side effect. Callers that need several
# independent bootstrap resamples MUST draw all their resampling indices
# BEFORE calling this in a loop -- see .rvfl_effects_table() below -- or
# every replicate from the 2nd one on will silently reuse the same
# resample, collapsing the bootstrap SE.

.rvfl_boot_refit <- function(object, x, y, idx, s, fit_args = list()) {
  xb <- x[idx, , drop = FALSE]
  yb <- if (is.matrix(y) || inherits(y, "Surv")) y[idx, , drop = FALSE] else y[idx]

  base_args <- list(
    x = xb, y = yb,
    n_hidden = object$n_hidden,
    activation = object$activation,
    W_type = object$W_type,
    seed = object$seed,                    # keeps W identical across replicates
    scale = object$scaled_input,
    include_original = object$include_original,
    family = object$family,
    store_y = FALSE
  )
  args <- utils::modifyList(base_args, fit_args)
  mb <- do.call(rvflnet, args)

  list(model = mb, s = s)  # s is already fixed/resolved -- identical every replicate
}

# lm-style significance stars from a vector of p-values:
# *** < 0.001, ** < 0.01, * < 0.05, . < 0.1, "" otherwise.
.rvfl_signif_stars <- function(p) {
  stars <- rep("", length(p))
  stars[!is.na(p) & p < 0.1]   <- "."
  stars[!is.na(p) & p < 0.05]  <- "*"
  stars[!is.na(p) & p < 0.01]  <- "**"
  stars[!is.na(p) & p < 0.001] <- "***"
  stars
}

# ---------------------------------------------------------
# 4. Coefficient-count summary, handling multinomial/mgaussian
# ---------------------------------------------------------
# coef.rvflnet()/coef.cv.rvflnet() return a single matrix for ordinary
# families, but a LIST of matrices (one per class/response) for
# family = "multinomial" or "mgaussian" (glmnet's own behavior).

.rvfl_coef_summary <- function(object, s) {
  coef_obj <- coef(object, s = s)
  is_multi <- is.list(coef_obj) && !is.matrix(coef_obj)

  extract_one <- function(cm) {
    sp <- .rvfl_split_coef(cm, object$p, object$include_original)
    cm <- as.matrix(cm)
    list(intercept = cm[1, 1],
         n_nonzero_orig = if (object$include_original) sum(sp$beta_orig != 0) else NA,
         n_orig = length(sp$beta_orig),
         n_nonzero_hidden = sum(sp$beta_hidden != 0),
         n_hidden_total = length(sp$beta_hidden))
  }

  if (is_multi) {
    list(multi = TRUE, classes = names(coef_obj),
         per_class = lapply(coef_obj, extract_one))
  } else {
    list(multi = FALSE, single = extract_one(coef_obj))
  }
}

.print_coef_summary_block <- function(cs) {
  cat("\nCoefficient summary:\n")
  cat("-------------------\n")
  if (!cs$multi) {
    s1 <- cs$single
    cat(sprintf("Intercept: %.4f\n", s1$intercept))
    if (!is.na(s1$n_nonzero_orig)) {
      cat(sprintf("Original features non-zero: %d / %d\n", s1$n_nonzero_orig, s1$n_orig))
    }
    cat(sprintf("Hidden features non-zero: %d / %d\n", s1$n_nonzero_hidden, s1$n_hidden_total))
  } else {
    cat("(Multi-column response -- one coefficient vector per class/response)\n")
    for (cl in cs$classes) {
      sc <- cs$per_class[[cl]]
      cat(sprintf("\n  [%s] Intercept: %.4f\n", cl, sc$intercept))
      if (!is.na(sc$n_nonzero_orig)) {
        cat(sprintf("  [%s] Original features non-zero: %d / %d\n", cl, sc$n_nonzero_orig, sc$n_orig))
      }
      cat(sprintf("  [%s] Hidden features non-zero: %d / %d\n", cl, sc$n_nonzero_hidden, sc$n_hidden_total))
    }
  }
}

# ---------------------------------------------------------
# 5a. Bootstrap progress bar (base R only, no dependencies)
# ---------------------------------------------------------

.rvfl_progress_bar <- function(total, enabled = TRUE) {
  if (!isTRUE(enabled)) {
    return(list(tick = function(i) invisible(NULL), close = function() invisible(NULL)))
  }
  pb <- utils::txtProgressBar(min = 0, max = total, style = 3, file = stderr())
  list(
    tick = function(i) utils::setTxtProgressBar(pb, i),
    close = function() close(pb)
  )
}

# ---------------------------------------------------------
# 5b. Shared effects-table builder
# ---------------------------------------------------------

.rvfl_effects_table <- function(object, x, y, s, type, boot, R, seed,
                                class_of = NULL, fit_args = list(),
                                method = "analytic", activation_deriv = NULL,
                                rel_step = 1e-4, progress = interactive()) {
  s <- .rvfl_resolve_s(object, s)  # resolve ONCE; reused for the point estimate and every bootstrap refit

  eff <- rvfl_effects(object, newdata = x, s = s, type = type, class_of = class_of,
                      method = method, activation_deriv = activation_deriv, rel_step = rel_step)
  deriv <- eff$deriv
  p <- ncol(deriv)

  qtiles <- function(col) {
    if (all(is.na(col))) {
      return(c(Min = NA, `1Q` = NA, Median = NA, Mean = NA, `3Q` = NA, Max = NA,
               SD = NA, `%Neg` = NA, `%Pos` = NA))
    }
    qs <- stats::quantile(col, c(.25, .75), na.rm = TRUE)
    c(Min = min(col, na.rm = TRUE), `1Q` = qs[[1]], Median = stats::median(col, na.rm = TRUE),
      Mean = mean(col, na.rm = TRUE), `3Q` = qs[[2]], Max = max(col, na.rm = TRUE),
      SD = stats::sd(col, na.rm = TRUE),
      `%Neg` = 100 * mean(col < 0, na.rm = TRUE), `%Pos` = 100 * mean(col > 0, na.rm = TRUE))
  }
  tab <- t(apply(deriv, 2, qtiles))
  rownames(tab) <- colnames(deriv)

  inference <- NULL
  if (boot) {
    if (is.null(y)) {
      if (!is.null(object$y)) {
        y <- object$y
      } else {
        stop("boot = TRUE requires y: pass y = ..., or refit the model with store_y = TRUE.")
      }
    }
    if (length(R) != 1L || !is.finite(R) || R < 2 || R != as.integer(R)) {
      stop("R must be a whole number >= 2.")
    }
    R <- as.integer(R)
    xm <- as.matrix(x)
    n <- nrow(xm)
    if (NROW(y) != n) stop("y and x must have the same number of rows.")

    # --- RNG handling (see the warning on .rvfl_boot_refit) -----------
    # rvflnet(seed = object$seed) resets the global RNG on every refit,
    # so ALL resampling indices are drawn up front, before any refit
    # runs -- never interleaved with refits inside the loop. The
    # caller's own RNG state is saved and restored afterwards so
    # summary() has no observable side effect on it.
    had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
    old_seed <- if (had_seed) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
    on.exit({
      if (had_seed) assign(".Random.seed", old_seed, envir = globalenv())
      else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE))
        rm(".Random.seed", envir = globalenv())
    }, add = TRUE)
    if (!is.null(seed)) set.seed(seed)
    idx_list <- lapply(seq_len(R), function(b) sample.int(n, n, replace = TRUE))

    ame_boot <- matrix(NA_real_, R, p, dimnames = list(NULL, colnames(deriv)))
    failed <- integer(0)
    boot_warnings <- character(0)

    pb <- .rvfl_progress_bar(R, progress)
    on.exit(pb$close(), add = TRUE)

    for (b in seq_len(R)) {
      result <- tryCatch(
        withCallingHandlers({
          rf <- .rvfl_boot_refit(object, xm, y, idx_list[[b]], s, fit_args = fit_args)
          effb <- rvfl_effects(rf$model, newdata = x, s = rf$s, type = type, class_of = class_of,
                               method = method, activation_deriv = activation_deriv, rel_step = rel_step)
          colMeans(effb$deriv, na.rm = TRUE)
        }, warning = function(w) {
          boot_warnings <<- c(boot_warnings, conditionMessage(w))
          invokeRestart("muffleWarning")
        }),
        error = function(e) e)
      if (inherits(result, "error")) {
        failed <- c(failed, b)
      } else {
        ame_boot[b, ] <- result
      }
      pb$tick(b)
    }

    if (length(boot_warnings) > 0) {
      tw <- table(boot_warnings)
      warning(paste0("Warnings raised during bootstrap refits:\n",
                     paste(sprintf("  [%dx] %s", as.integer(tw), names(tw)), collapse = "\n")),
              call. = FALSE)
    }
    if (length(failed) > 0) {
      warning(sprintf("%d/%d bootstrap replicate(s) failed and were skipped (indices: %s).",
                      length(failed), R, paste(failed, collapse = ", ")), call. = FALSE)
    }

    # Judge replicate success only on columns with a point estimate: a
    # column that is NA by construction (e.g. zero-variance under finite
    # differences) must not discard every replicate.
    ame <- tab[, "Mean"]
    est_cols <- is.finite(ame)
    ok <- stats::complete.cases(ame_boot[, est_cols, drop = FALSE])
    ame_boot <- ame_boot[ok, , drop = FALSE]
    if (nrow(ame_boot) < 2) {
      stop("Too few successful bootstrap replicates remain to estimate a standard error.")
    }

    # Student-t inference: df = successful replicates - 1 (the SE itself
    # is estimated from these R_used values).
    boot_df <- nrow(ame_boot) - 1L
    se <- apply(ame_boot, 2, stats::sd)
    tstat <- ame / se
    pval <- 2 * stats::pt(-abs(tstat), df = boot_df)
    tcrit <- stats::qt(.975, df = boot_df)
    t_lo <- ame - tcrit * se
    t_hi <- ame + tcrit * se
    pctl <- apply(ame_boot, 2, stats::quantile, probs = c(.025, .975), na.rm = TRUE)

    inference <- data.frame(
      AME = ame, `Std. Error` = se, `t value` = tstat, `Pr(>|t|)` = pval,
      Signif = .rvfl_signif_stars(pval),
      `t CI 2.5%` = t_lo, `t CI 97.5%` = t_hi,
      `Pctl CI 2.5%` = pctl[1, ], `Pctl CI 97.5%` = pctl[2, ],
      check.names = FALSE, stringsAsFactors = FALSE
    )
    rownames(inference) <- colnames(deriv)
    attr(inference, "n_boot_used") <- nrow(ame_boot)
    attr(inference, "n_boot_requested") <- R
    attr(inference, "boot_df") <- boot_df
  }

  list(effects = tab, inference = inference, n_eval = nrow(deriv), type = type, method = eff$method)
}

# Prints the effects / inference part; shared by both print.summary.* methods.
.print_effects_block <- function(x, digits) {
  if (is.null(x$effects_table)) {
    cat("\n(Pass x = <design matrix> to summary() for a table of pointwise\n")
    cat(" marginal effects on the original inputs. For family = 'multinomial'\n")
    cat(" or 'mgaussian', also pass class_of = <name or index>.)\n")
    return(invisible(NULL))
  }
  et <- x$effects_table
  cat("\n----------------------------------------\n")
  cat("Pointwise Marginal Effects (original inputs)\n")
  if (!is.null(x$effects_class)) {
    cat(sprintf("(class/column: %s; evaluated at %d points, %s scale, %s derivatives)\n",
                x$effects_class, et$n_eval, et$type, et$method))
  } else {
    cat(sprintf("(evaluated at %d points, %s scale, %s derivatives)\n", et$n_eval, et$type, et$method))
  }
  cat("----------------------------------------\n\n")
  cat("Distribution across observations (\"Mean\" = Average Marginal Effect):\n\n")
  print(round(et$effects, digits))

  if (is.null(et$inference)) {
    cat("\n(No bootstrap: pass boot = TRUE for AME Std. Error / t / p-values;\n")
    cat(" needs y = ... unless the model was fit with store_y = TRUE.)\n")
    return(invisible(NULL))
  }

  inf <- et$inference
  nb <- attr(inf, "n_boot_used"); nreq <- attr(inf, "n_boot_requested"); bdf <- attr(inf, "boot_df")
  cat(sprintf("\nBootstrap inference on the AME (%d/%d successful replicates):\n", nb, nreq))
  cat(sprintf("t value / Pr(>|t|) refer AME/SE to a Student-t distribution (df = %d).\n", bdf))
  cat(sprintf("t CI = AME +/- t_{0.975, %d} * SE. Pctl CI = 2.5/97.5 bootstrap percentiles.\n\n", bdf))

  shown <- inf
  num <- vapply(shown, is.numeric, logical(1))
  num[["Pr(>|t|)"]] <- FALSE
  shown[num] <- lapply(shown[num], function(v) formatC(v, digits = digits, format = "f"))
  shown[["Pr(>|t|)"]] <- format.pval(inf[["Pr(>|t|)"]], digits = max(1L, digits - 1L),
                                     eps = .Machine$double.eps)
  names(shown)[names(shown) == "Signif"] <- " "
  print(shown, right = TRUE, quote = FALSE)
  cat("---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n")
  invisible(NULL)
}

# ---------------------------------------------------------
# 6. summary.rvflnet -- overrides the version in rvflnet.R
# ---------------------------------------------------------

#' Summary method for RVFLNet (with optional effects table)
#'
#' Base output matches the original summary.rvflnet(): model info and
#' non-zero coefficient counts. Passing `x` additionally computes a
#' KRLS-style table of pointwise marginal effects for the original
#' inputs (mean = average marginal effect, plus quantiles showing effect
#' heterogeneity), by default via the analytic chain-rule derivative
#' (see rvfl_effects()); adding `boot = TRUE` further bootstraps a
#' standard error for each AME, reported with a Student-t test
#' (df = successful replicates - 1), significance stars, a t-based CI
#' and a bootstrap percentile CI, with a progress bar over the R refits.
#'
#' @param object rvflnet object
#' @param s lambda value (as in the original method); must resolve to a
#'   single value
#' @param x optional design matrix at which to evaluate effects (e.g. the
#'   training x). If omitted, no effects table is produced.
#' @param y optional response vector; used only if boot = TRUE. Defaults
#'   to object$y if the model was fit with store_y = TRUE.
#' @param type "response" or "link" scale for the effects
#' @param class_of for family = "multinomial"/"mgaussian": which class or
#'   response column to compute effects for
#' @param method "analytic" (default) or "finite_difference" -- see rvfl_effects()
#' @param activation_deriv optional g'(z) for a custom activation (analytic method only)
#' @param rel_step finite-difference step (finite_difference method only)
#' @param boot logical; bootstrap AME inference (costs R refits)
#' @param R number of bootstrap replicates (integer >= 2)
#' @param seed optional seed for the bootstrap resampling. The caller's
#'   own RNG state is restored afterwards.
#' @param fit_args optional named list of extra glmnet hyperparameters
#'   (e.g. list(alpha = 0.5, standardize = FALSE)) used in the original
#'   fit, reproduced in every bootstrap refit
#' @param progress logical; show a text progress bar over the R refits.
#'   Default interactive(). Ignored when boot = FALSE.
#' @param ... ignored
#'
#' @return object of class "summary.rvflnet"
#' @export
#'
#' @examples
#' \dontrun{
#' m <- rvflnet(x, y, n_hidden = 50, activation = "tanh", store_y = TRUE)
#' summary(m)                        # original-style output
#' summary(m, x = x)                 # + effects heterogeneity (analytic)
#' summary(m, x = x, boot = TRUE)    # + AME inference (y taken from m$y)
#' }
summary.rvflnet <- function(object, s = NULL, x = NULL, y = NULL,
                            type = c("response", "link"), class_of = NULL,
                            method = c("analytic", "finite_difference"),
                            activation_deriv = NULL, rel_step = 1e-4,
                            boot = FALSE, R = 200, seed = NULL,
                            fit_args = list(), progress = interactive(), ...) {
  type <- match.arg(type)
  method <- match.arg(method)
  s_resolved <- .rvfl_resolve_s(object, s)
  cs <- .rvfl_coef_summary(object, s_resolved)

  out <- list(
    call = object$call, p = object$p, n_hidden = object$n_hidden,
    total_features = ifelse(object$include_original, object$p + object$n_hidden, object$n_hidden),
    activation = object$activation, W_type = object$W_type, seed = object$seed,
    scaled_input = object$scaled_input, include_original = object$include_original,
    family = object$family, s_used = s_resolved,
    coef_summary = cs,
    effects_table = NULL, effects_class = NULL
  )

  if (!is.null(x)) {
    out$effects_table <- .rvfl_effects_table(object, x, y, s_resolved, type, boot, R, seed,
                                             class_of = class_of, fit_args = fit_args,
                                             method = method, activation_deriv = activation_deriv,
                                             rel_step = rel_step, progress = progress)
    out$effects_class <- class_of
  }

  class(out) <- "summary.rvflnet"
  out
}

#' @export
print.summary.rvflnet <- function(x, digits = 4, ...) {
  cat("\n========================================\n")
  cat("RVFLNet Model Summary\n")
  cat("========================================\n")
  cat(sprintf("Call: %s\n", paste(deparse(x$call), collapse = " ")))
  cat(sprintf("Input features: %d\n", x$p))
  cat(sprintf("Hidden units: %d\n", x$n_hidden))
  cat(sprintf("Total features: %d\n", x$total_features))
  cat(sprintf("Activation: %s\n", if (is.function(x$activation)) "custom function" else x$activation))
  cat(sprintf("Weight distribution: %s\n", x$W_type))
  cat(sprintf("Seed: %s\n", if (is.null(x$seed)) "NULL" else as.character(x$seed)))
  cat(sprintf("Input scaling: %s\n", ifelse(x$scaled_input, "Yes", "No")))
  cat(sprintf("Include original features: %s\n", x$include_original))
  cat(sprintf("Family: %s\n", x$family))
  cat(sprintf("Lambda (s) used: %s\n", format(x$s_used, digits = digits)))

  .print_coef_summary_block(x$coef_summary)
  .print_effects_block(x, digits)
  cat("========================================\n")
  invisible(x)
}

# ---------------------------------------------------------
# 7. summary.cv.rvflnet -- overrides the version in rvflnet.R
# ---------------------------------------------------------

#' Summary method for cross-validated RVFLNet (with optional effects table)
#'
#' Same behavior as summary.rvflnet(), plus the cross-validation summary
#' (lambda.min / lambda.1se and their CV error) from the original method.
#'
#' @inheritParams summary.rvflnet
#' @param object cv.rvflnet object
#' @param s lambda value ("lambda.min", "lambda.1se", or numeric)
#'
#' @return object of class "summary.cv.rvflnet"
#' @export
summary.cv.rvflnet <- function(object, s = "lambda.min", x = NULL, y = NULL,
                               type = c("response", "link"), class_of = NULL,
                               method = c("analytic", "finite_difference"),
                               activation_deriv = NULL, rel_step = 1e-4,
                               boot = FALSE, R = 200, seed = NULL,
                               fit_args = list(), progress = interactive(), ...) {
  type <- match.arg(type)
  method <- match.arg(method)
  s_resolved <- .rvfl_resolve_s(object, s)
  cs <- .rvfl_coef_summary(object, s_resolved)

  i_min <- which.min(object$cvfit$cvm)
  i_1se <- which.min(abs(object$cvfit$lambda - object$cvfit$lambda.1se))
  cv_stats <- data.frame(
    Lambda = c(object$cvfit$lambda.min, object$cvfit$lambda.1se),
    CV_Error = c(object$cvfit$cvm[i_min], object$cvfit$cvm[i_1se]),
    CV_SD = c(object$cvfit$cvsd[i_min], object$cvfit$cvsd[i_1se])
  )
  rownames(cv_stats) <- c("lambda.min", "lambda.1se")

  cs_min <- .rvfl_coef_summary(object, object$cvfit$lambda.min)
  cs_1se <- .rvfl_coef_summary(object, object$cvfit$lambda.1se)
  count_nonzero <- function(cs) {
    if (!cs$multi) cs$single$n_nonzero_hidden + ifelse(is.na(cs$single$n_nonzero_orig), 0, cs$single$n_nonzero_orig)
    else sum(vapply(cs$per_class, function(s1) s1$n_nonzero_hidden + ifelse(is.na(s1$n_nonzero_orig), 0, s1$n_nonzero_orig), numeric(1)))
  }

  out <- list(
    call = object$call, p = object$p, n_hidden = object$n_hidden,
    total_features = ifelse(object$include_original, object$p + object$n_hidden, object$n_hidden),
    activation = object$activation, W_type = object$W_type, seed = object$seed,
    scaled_input = object$scaled_input, include_original = object$include_original,
    family = object$family, cv_stats = cv_stats, s_used = s_resolved,
    n_nonzero_min = count_nonzero(cs_min), n_nonzero_1se = count_nonzero(cs_1se),
    coef_summary = cs,
    effects_table = NULL, effects_class = NULL
  )

  if (!is.null(x)) {
    out$effects_table <- .rvfl_effects_table(object, x, y, s_resolved, type, boot, R, seed,
                                             class_of = class_of, fit_args = fit_args,
                                             method = method, activation_deriv = activation_deriv,
                                             rel_step = rel_step, progress = progress)
    out$effects_class <- class_of
  }

  class(out) <- "summary.cv.rvflnet"
  out
}

#' @export
print.summary.cv.rvflnet <- function(x, digits = 4, ...) {
  cat("\n========================================\n")
  cat("Cross-Validated RVFLNet Model Summary\n")
  cat("========================================\n")
  cat(sprintf("Call: %s\n", paste(deparse(x$call), collapse = " ")))
  cat(sprintf("Input features: %d\n", x$p))
  cat(sprintf("Hidden units: %d\n", x$n_hidden))
  cat(sprintf("Total features: %d\n", x$total_features))
  cat(sprintf("Activation: %s\n", if (is.function(x$activation)) "custom function" else x$activation))
  cat(sprintf("Weight distribution: %s\n", x$W_type))
  cat(sprintf("Seed: %s\n", if (is.null(x$seed)) "NULL" else as.character(x$seed)))
  cat(sprintf("Input scaling: %s\n", ifelse(x$scaled_input, "Yes", "No")))
  cat(sprintf("Include original features: %s\n", x$include_original))
  cat(sprintf("Family: %s\n", x$family))

  cat("\nCross-validation summary:\n")
  cat("------------------------\n")
  print(round(x$cv_stats, digits))
  cat(sprintf("Non-zero coefficients at lambda.min: %d\n", x$n_nonzero_min))
  cat(sprintf("Non-zero coefficients at lambda.1se: %d\n", x$n_nonzero_1se))
  cat(sprintf("\nLambda (s) used below: %s\n", format(x$s_used, digits = digits)))

  .print_coef_summary_block(x$coef_summary)
  .print_effects_block(x, digits)
  cat("========================================\n")
  invisible(x)
}
