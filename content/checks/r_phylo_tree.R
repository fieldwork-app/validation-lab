# Newick tree structure in R with ape::read.tree, as a second opinion for Check 77.
#
# Called as: Rscript r_phylo_tree.R <case.json>, where the JSON holds:
#   { "newick": "(...);" }
# Prints one JSON object: apeVersion, tipCount, internalNodes, totalNodes, rooted, hasBranchLengths,
# rootChildren, and tips (tip label -> root-to-tip distance) when the tree carries branch lengths.
# Exits 3 when jsonlite or ape is not installed, so the check tells "not installed" apart from "R failed".
if (!requireNamespace("jsonlite", quietly = TRUE)) { cat("jsonlite is not installed\n"); quit(status = 3) }
if (!requireNamespace("ape", quietly = TRUE)) { cat("ape is not installed\n"); quit(status = 3) }
input <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
phy <- ape::read.tree(text = input$newick)
n_tip <- length(phy$tip.label)
root <- n_tip + 1L
has_lengths <- !is.null(phy$edge.length)
out <- list(
  apeVersion = as.character(utils::packageVersion("ape")),
  tipCount = n_tip,
  internalNodes = phy$Nnode,
  totalNodes = n_tip + phy$Nnode,
  # ape's own verdict, and the root's own degree, which is what "rooted" is read from here.
  rooted = ape::is.rooted(phy),
  rootChildren = sum(phy$edge[, 1] == root),
  hasBranchLengths = has_lengths
)
if (has_lengths) {
  depths <- ape::node.depth.edgelength(phy)
  out$tips <- as.list(stats::setNames(depths[1:n_tip], phy$tip.label))
  out$maxRootDistance <- max(depths[1:n_tip])
}
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17), "\n", sep = "")
