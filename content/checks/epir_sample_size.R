# HOW MANY TO STUDY, by epiR (lab check 71's other opinion).
#
# Called as one of:
#   Rscript epir_sample_size.R survey <N> <p> <absolute error> <confidence>
#   Rscript epir_sample_size.R cohort <p1> <p0> <power> <r, exposed over unexposed> <confidence>
#   Rscript epir_sample_size.R casecontrol <OR> <p0> <power> <r, controls per case> <confidence>
# and prints epiR's unrounded sizes (nfractional = TRUE), then its version: the total for a survey; the first and
# second group for the others.
# epiR is by other authors (Stevenson and others). epi.sscohortc is Fleiss without continuity correction; so is
# epi.sscc with fleiss = FALSE at r = 1, whereas at r != 1 epiR 2.0.91's epi.sscc inverts r in both Pc and its
# alternative-hypothesis variance (using r = cases/controls while splitting n.control = r * n.case).
#
# Exits 3 when epiR is not installed, so the check can tell "not installed" from "epiR failed".
if (!requireNamespace("epiR", quietly = TRUE)) { cat("epiR is not installed\n"); quit(status = 3) }
suppressPackageStartupMessages(library(epiR))
a <- commandArgs(TRUE)
v <- as.numeric(a[-1])
version <- as.character(packageVersion("epiR"))
if (a[1] == "survey") {
  n <- epi.sssimpleestb(N = v[1], Py = v[2], epsilon = v[3], error = "absolute", se = 1, sp = 1, nfractional = TRUE, conf.level = v[4])
  cat(format(n, digits = 17), version, "\n")
} else if (a[1] == "cohort") {
  r <- epi.sscohortc(irexp1 = v[1], irexp0 = v[2], n = NA, power = v[3], r = v[4], conf.level = v[5], nfractional = TRUE)
  cat(format(c(r$n.exp1, r$n.exp0), digits = 17), version, "\n")
} else if (a[1] == "casecontrol") {
  r <- epi.sscc(OR = v[1], p0 = v[2], n = NA, power = v[3], r = v[4], conf.level = v[5], nfractional = TRUE, fleiss = FALSE)
  cat(format(c(r$n.case, r$n.control), digits = 17), version, "\n")
} else stop("unknown calculation ", a[1])
