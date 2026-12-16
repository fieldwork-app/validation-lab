# Genetic distance in R with ape::dist.dna, as a second opinion for Check 76.
#
# Called as: Rscript r_genetic_distance.R <case.json>, where the JSON holds:
#   { "metric": "tn93" | "p-distance" | "snp", "sequences": [{ "id": "...", "sequence": "..." }, ...] }
# Prints one "#ape<TAB><version>" line, then one tab-separated line per pair: id_a, id_b, distance.
# Exits 3 when jsonlite or ape is not installed, so the check tells "not installed" apart from "R failed".
if (!requireNamespace("jsonlite", quietly = TRUE)) { cat("jsonlite is not installed\n"); quit(status = 3) }
if (!requireNamespace("ape", quietly = TRUE)) { cat("ape is not installed\n"); quit(status = 3) }
input <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
model_map <- c(tn93 = "TN93", `p-distance` = "raw", snp = "N")
model <- unname(model_map[[input$metric]])
if (is.null(model) || is.na(model)) { cat("unsupported metric\n"); quit(status = 4) }
seqs <- input$sequences
ids <- vapply(seqs, function(s) s$id, "")
mat <- do.call(rbind, lapply(seqs, function(s) strsplit(tolower(s$sequence), "", fixed = TRUE)[[1]]))
rownames(mat) <- ids
cat("#ape\t", as.character(utils::packageVersion("ape")), "\n", sep = "")
d <- as.matrix(ape::dist.dna(ape::as.DNAbin(mat), model = model, pairwise.deletion = TRUE, as.matrix = TRUE))
n <- length(ids)
if (n >= 2) {
  for (i in 1:(n - 1)) {
    for (j in (i + 1):n) {
      val <- d[i, j]
      cat(paste(ids[[i]], ids[[j]], if (is.na(val)) "NA" else format(val, digits = 17), sep = "\t"), "\n", sep = "")
    }
  }
}
