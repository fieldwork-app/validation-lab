# A TEST AGAINST ITS REFERENCE, by epiR (lab check 70's other opinion).
#
# Reads "a,b,c,d" on standard input: the test's result down the rows, positive first, and the reference standard's
# across the columns, present first. Prints sensitivity, specificity and the positive and negative predictive values,
# each its estimate, lower and upper bound, then epiR's version. epiR's epi.tests is by other authors (Stevenson and
# others); method = "exact" gives Clopper-Pearson intervals.
#
# Exits 3 when epiR is not installed, so the check can tell "not installed" from "epiR failed".
if (!requireNamespace("epiR", quietly = TRUE)) { cat("epiR is not installed\n"); quit(status = 3) }
suppressPackageStartupMessages(library(epiR))
cells <- as.numeric(strsplit(readLines(file("stdin"), warn = FALSE)[1], ",")[[1]])
dat <- as.table(matrix(cells, nrow = 2, byrow = TRUE))
r <- epi.tests(dat, method = "exact", conf.level = 0.95)$detail
row <- function(name) {
  x <- r[r$statistic == name, ]
  if (!nrow(x)) return(c(NA, NA, NA))
  c(x$est, x$lower, x$upper)
}
v <- c(row("se"), row("sp"), row("pv.pos"), row("pv.neg"))
cat(ifelse(is.na(v) | !is.finite(v), "NA", format(v, digits = 17)), as.character(packageVersion("epiR")), "\n")
