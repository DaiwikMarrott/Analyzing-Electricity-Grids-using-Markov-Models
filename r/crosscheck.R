# Cross-check the NumPy HMM against depmixS4, the package the 2024 R code used.
#
#   python -m gridhmm export-r     # writes results/r_crosscheck/{windows.csv,pars.txt,meta.csv}
#   Rscript r/crosscheck.R         # or: Rscript r/crosscheck.R <dir>
#
# 1. Loads the Python model's parameters into an identical depmixS4 model and rescores the same
#    windows with depmixS4's forward-backward. The two log-likelihoods should agree to rounding.
# 2. Fits depmixS4 from its own starting values on the same windows, to compare the fit it reaches
#    and how long it takes.

suppressMessages(library(depmixS4))

args <- commandArgs(trailingOnly = TRUE)
dir  <- if (length(args) > 0) args[1] else "results/r_crosscheck"
meta <- read.csv(file.path(dir, "meta.csv"), header = FALSE, row.names = 1)
get  <- function(key) as.numeric(meta[key, 1])
k    <- get("n_states")
n    <- get("n_windows")
len  <- get("window_length")

x    <- read.csv(file.path(dir, "windows.csv"))
pars <- scan(file.path(dir, "pars.txt"), quiet = TRUE)
resp <- lapply(names(x), function(v) as.formula(paste(v, "~ 1")))
fam  <- rep(list(gaussian()), ncol(x))

spec <- depmix(resp, data = x, nstates = k, family = fam, ntimes = rep(len, n))
same <- setpars(spec, pars)
r_ll <- forwardbackward(same)$logLik
py_ll <- get("python_loglik")
cat(sprintf("Same parameters  python: %.6f  depmixS4: %.6f  |diff|: %.2e\n",
            py_ll, r_ll, abs(py_ll - r_ll)))

set.seed(7)
t0 <- proc.time()[["elapsed"]]
log_lines <- capture.output(
  fitted <- fit(spec, verbose = FALSE, emcontrol = em.control(maxit = 500))
)
r_secs <- proc.time()[["elapsed"]] - t0
r_iter <- as.numeric(sub(".*iteration ([0-9]+).*", "\\1",
                         grep("iteration", log_lines, value = TRUE)[1]))
r_fit_ll <- as.numeric(logLik(fitted))
cat(sprintf("Own fit          depmixS4: %.2f in %.2fs (%d iterations)\n", r_fit_ll, r_secs, r_iter))

out <- data.frame(
  metric = c("n_states", "python_loglik_same_pars", "depmix_loglik_same_pars", "abs_diff",
             "depmix_fit_loglik", "depmix_fit_seconds", "depmix_fit_iterations",
             "python_fit_seconds", "python_fit_iterations", "depmixS4_version"),
  value = c(k, py_ll, r_ll, abs(py_ll - r_ll), r_fit_ll, r_secs, r_iter,
            get("python_fit_seconds"), get("python_n_iter"),
            as.character(packageVersion("depmixS4")))
)
write.csv(out, file.path(dir, "summary.csv"), row.names = FALSE)

if (abs(py_ll - r_ll) > 1e-6 * abs(r_ll)) {
  stop(sprintf("Python and depmixS4 disagree: |diff| = %.3g", abs(py_ll - r_ll)))
}
