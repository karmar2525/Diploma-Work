args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[1] else "amp_preprocessing/benchmark_sequences.csv"
output <- if (length(args) >= 2) args[2] else "amp_preprocessing/benchmark_AmpGram.csv"

library(AmpGram)
library(AmpGramModel)
if (!exists("AmpGram_model")) data("AmpGram_model", package = "AmpGramModel")
if (!exists("AmpGram_model")) {
  cat("AmpGram_model not found, the data of AmpGramModel:\n")
  print(data(package = "AmpGramModel")$results[, "Item"])
  quit(status = 1)
}

data <- read.csv(input, stringsAsFactors = FALSE)
data$sequence <- toupper(trimws(data$sequence))

first_error <- NULL
score_one <- function(seq) {
  tryCatch({
    pred <- predict(AmpGram_model, list(strsplit(seq, "")[[1]]))
    as.numeric(pred[[1]]$single_prot_pred)
  }, error = function(e) {
    if (is.null(first_error)) first_error <<- conditionMessage(e)
    NA_real_
  })
}

data$score <- vapply(data$sequence, score_one, numeric(1))
ok <- !is.na(data$score)
cat(sprintf("%d of %d sequences have a score\n", sum(ok), nrow(data)))
if (!is.null(first_error)) cat("first error:", first_error, "\n")
if (sum(ok) == 0) quit(status = 1)
cat(sprintf("shortest sequence with a score: %d\n", min(nchar(data$sequence[ok]))))

write.csv(data[ok, c("ID_Peptide", "sequence", "score")], output, row.names = FALSE)
cat(sprintf("saved: %s\n", output))
