# Each author's output, counted whole and shared out, by bibliometrix (check 78).
#
# bibliometrix::biblioAnalysis computes both: `Authors` is each author's number of works, and `AuthorsFrac` is the
# same works shared out, 1/k for a work listing k authors. That is the rule Fieldwork's authors mart states, so this
# is a second implementation of it by other authors, in another language.
#
# A bibliometric data frame is built here rather than read from Scopus or Web of Science: the corpus is an open search
# and `convert2df` has no format for it. Only `AU` is read by the two tallies; the other columns are what the data
# frame is required to carry.
#
# Reads from stdin: one work a line, its authors joined by ";" in the order the source lists them.
# Writes to stdout: one author a line, tab separated -- the author, its number of works, its fractional total.
suppressMessages(library(bibliometrix))

lines <- readLines(file("stdin"), warn = FALSE)
lines <- lines[nzchar(lines)]
M <- data.frame(
  AU = lines,
  TI = paste0("work-", seq_along(lines)),
  SO = rep("", length(lines)),
  PY = rep(NA_integer_, length(lines)),
  DT = rep("ARTICLE", length(lines)),
  DB = rep("ISI", length(lines)),
  stringsAsFactors = FALSE
)

analysis <- biblioAnalysis(M, sep = ";")
full <- analysis$Authors
frac <- analysis$AuthorsFrac

# `Authors` is a table keyed by author; `AuthorsFrac` a data frame of Author and Frequency. Joined on the author.
whole <- setNames(as.integer(full), names(full))
shared <- setNames(as.numeric(frac$Frequency), as.character(frac$Author))
for (author in names(whole)) {
  cat(author, whole[[author]], sprintf("%.9f", shared[[author]]), sep = "\t")
  cat("\n")
}
