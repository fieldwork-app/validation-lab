# THE MANTEL-HAENSZEL RISK RATIO, ITS INTERVAL, AND BRESLOW-DAY'S TEST, by metafor (lab check 58's fourth opinion).
#
# Reads the strata as lines "a,b,c,d" on standard input, exposure down the rows and cases first. Every stratum is
# given, with no rule applied first: metafor decides for itself which strata count. Prints, separated by spaces:
# the risk ratio, its lower and upper bound; Breslow-Day's statistic and p; the same with Tarone's correction; the
# number of strata metafor's Breslow-Day reads; and metafor's version. "NA" where metafor gives no value.
#
# metafor's rma.mh is by Viechtbauer, not by the authors of statsmodels or epiR. Its Breslow-Day reads only the strata
# where `(N11 > 0) & (xt > 0) & (yt > 0)`: an expected exposed-case count above 0, a case and a non-case (metafor
# 4.8-0, rma.mh's own code). Its risk ratio's variance is Greenland and Robins' (1985), the formula check 58 also
# writes, so for the risk ratio it is a second implementation of the same formula, not another formula.
#
# Exits 3 when metafor is not installed. Any other failure is R's own error, which the check records.
if (!requireNamespace("metafor", quietly = TRUE)) { cat("metafor is not installed\n"); quit(status = 3) }
suppressPackageStartupMessages(library(metafor))
# THE LEVEL THE CASE DECLARES, in percent, as the check passes it (95 where none is given).
level <- if (length(commandArgs(TRUE))) as.numeric(commandArgs(TRUE)[1]) else 95
lines <- readLines(file("stdin"), warn = FALSE)
cells <- do.call(rbind, lapply(strsplit(lines[nzchar(lines)], ","), as.numeric))
# Warnings only say some strata have no odds ratio of their own; the Mantel-Haenszel figures do not use those.
rr <- suppressWarnings(rma.mh(ai = cells[, 1], bi = cells[, 2], ci = cells[, 3], di = cells[, 4], measure = "RR", level = level))
or <- suppressWarnings(rma.mh(ai = cells[, 1], bi = cells[, 2], ci = cells[, 3], di = cells[, 4], measure = "OR", level = level))
f <- function(x) if (is.null(x) || is.na(x)) "NA" else format(x, digits = 17)
cat(f(exp(rr$beta)), f(exp(rr$ci.lb)), f(exp(rr$ci.ub)), f(or$BD), f(or$BDp), f(or$TA), f(or$TAp), or$k.pos,
    as.character(packageVersion("metafor")), "\n")
