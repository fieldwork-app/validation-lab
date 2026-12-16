# DESCRIPTIVE STATISTICS BY R (lab check 72's other opinion).
#
# Called as: Rscript r_describe.R <records.json>, a file holding records, the columns to describe and the by column.
# Prints one line a figure, tab-separated: column, kind, value, group, statistic, number. Numbers by mean, sd, median,
# the mode defined below, quantile(type = 7), min and max; categories by table. A blank by value is the group "not recorded", All is every record.
#
# Exits 3 when jsonlite is not installed, so the check can tell "not installed" from "R failed".
if (!requireNamespace("jsonlite", quietly = TRUE)) { cat("jsonlite is not installed\n"); quit(status = 3) }
input <- jsonlite::fromJSON(commandArgs(TRUE)[1], simplifyVector = FALSE)
records <- input$records
blank <- function(v) is.null(v) || (is.character(v) && trimws(v) == "")
by <- input$by
byValues <- vapply(records, function(r) if (blank(r[[by]])) NA_character_ else trimws(as.character(r[[by]])), "")
groups <- c(list(All = rep(TRUE, length(records))),
            setNames(lapply(unique(na.omit(byValues)), function(v) !is.na(byValues) & byValues == v), unique(na.omit(byValues))))
if (any(is.na(byValues))) groups[["not recorded"]] <- is.na(byValues)
# THE MODE, which R has no function for: the smallest of the values that occur most often, and how many occur that often.
# Both are NA where nothing repeats, or where there is no value at all.
modeOf <- function(x) {
  if (length(x) == 0) return(c(NA_real_, NA_real_))
  values <- sort(unique(x))
  counts <- vapply(values, function(v) sum(x == v), 0L)
  if (max(counts) == 1) return(c(NA_real_, NA_real_))
  tied <- values[counts == max(counts)]
  c(min(tied), length(tied))
}
out <- function(column, kind, value, group, statistic, number)
  cat(paste(column, kind, value, group, statistic, if (is.na(number)) "NA" else format(number, digits = 17), sep = "\t"), "\n", sep = "")
for (column in unlist(input$columns)) {
  values <- lapply(records, function(r) r[[column]])
  isNumber <- all(vapply(values, function(v) blank(v) || is.numeric(v), TRUE))
  for (group in names(groups)) {
    members <- values[groups[[group]]]
    if (isNumber) {
      x <- as.numeric(unlist(Filter(Negate(blank), members)))
      out(column, "numbers", "", group, "n", length(x))
      out(column, "numbers", "", group, "not recorded", length(members) - length(x))
      out(column, "numbers", "", group, "mean", mean(x))
      out(column, "numbers", "", group, "standard deviation", if (length(x) > 1) sd(x) else NA)
      out(column, "numbers", "", group, "median", median(x))
      m <- modeOf(x)
      out(column, "numbers", "", group, "mode", m[[1]])
      out(column, "numbers", "", group, "values tied as mode", m[[2]])
      out(column, "numbers", "", group, "lower quartile", unname(quantile(x, 0.25, type = 7)))
      out(column, "numbers", "", group, "upper quartile", unname(quantile(x, 0.75, type = 7)))
      out(column, "numbers", "", group, "minimum", min(x))
      out(column, "numbers", "", group, "maximum", max(x))
    } else {
      x <- trimws(as.character(unlist(Filter(Negate(blank), members))))
      counts <- table(x)
      for (value in names(counts)) {
        out(column, "categories", value, group, "n", counts[[value]])
        out(column, "categories", value, group, "percent", 100 * counts[[value]] / length(x))
      }
    }
  }
}
