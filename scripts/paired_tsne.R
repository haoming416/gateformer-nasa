#!/usr/bin/env Rscript
# Usage: Rscript scripts/paired_tsne.R INPUT_DIR DATASET OUTPUT_DIR
# Each row in INPUT_DIR/DATASET/entity/features/case.csv.gz is a matched
# test window: label, b1..b128 (initial features), a1..a128 (trained features).
suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(Rtsne)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Expected INPUT_DIR DATASET OUTPUT_DIR")
dataset <- args[2]
if (!toupper(dataset) %in% c("SMAP", "MSL", "ATTITUDE")) stop("Unknown dataset")
root <- normalizePath(file.path(args[1], dataset), mustWork = TRUE)
entities <- sort(list.dirs(root, recursive = FALSE, full.names = FALSE))
if (!length(entities)) stop("No entity directories under ", root)
dir.create(args[3], showWarnings = FALSE, recursive = TRUE)
stem <- file.path(args[3], paste0(dataset, "_paired_tsne"))
if (any(file.exists(paste0(stem, c(".csv", ".pdf"))))) stop("Choose a fresh output path")

seed <- 2026L
set.seed(seed)
before <- paste0("b", 1:128)
after <- paste0("a", 1:128)
header <- c("label", before, after)

# Read one case at a time. Keep row IDs and labels first, then load only
# selected pairs into the pooled feature matrices.
read_case <- function(path, rows = NULL) {
  con <- gzfile(path, open = "rt")
  on.exit(close(con))
  first <- readLines(con, n = 1L)
  if (!identical(first, paste(header, collapse = ","))) stop("Invalid feature header: ", path)
  lines <- readLines(con)
  if (!length(lines)) stop("Empty case: ", path)
  if (is.null(rows)) {
    label <- as.numeric(sub(",.*$", "", lines))
    if (!all(label %in% 0:1)) stop("Invalid window labels: ", path)
    return(as.integer(label))
  }
  values <- fread(text = paste0(paste(lines[rows], collapse = "\n"), "\n"),
                  sep = ",", header = FALSE, colClasses = "numeric", nThread = 1L)
  if (nrow(values) != length(rows) || ncol(values) != length(header) ||
      any(!is.finite(as.matrix(values)))) stop("Invalid feature rows: ", path)
  setnames(values, header)
  values
}

inventory <- rbindlist(lapply(entities, function(id) {
  files <- sort(list.files(file.path(root, id, "features"), pattern = "\\.csv\\.gz$",
                           full.names = TRUE))
  if (!length(files)) stop("No feature files for ", id)
  rbindlist(lapply(files, function(path) {
    labels <- read_case(path)
    data.table(entity = id, case_id = sub("\\.csv\\.gz$", "", basename(path)),
               row_id = seq_along(labels), label = labels, source = path)
  }))
}))
available <- table(inventory$entity, factor(inventory$label, levels = 0:1))
quota <- as.integer(min(3000L %/% length(entities), available))
if (quota < 1L) stop("Each entity needs both classes of test windows")

# Allocate the same number per entity and label, sharing the available quota
# across cases without replacement. Labels never enter the projection.
allocate <- function(capacity, total) {
  if (total < length(capacity)) stop("Quota too small to represent every available case")
  used <- integer(length(capacity))
  order <- sample.int(length(capacity))
  while (total > 0L) {
    eligible <- order[used[order] < capacity[order]]
    take <- head(eligible, total)
    used[take] <- used[take] + 1L
    total <- total - length(take)
  }
  used
}

sample_rows <- function(cases) {
  groups <- split(seq_along(cases), cases)
  counts <- allocate(lengths(groups), quota)
  unlist(lapply(seq_along(groups), function(i) {
    idx <- groups[[i]]
    idx[sample.int(length(idx), counts[i])]
  }), use.names = FALSE)
}
selected <- inventory[, .I[sample_rows(case_id)], by = .(entity, label)]$V1
meta <- inventory[sort(selected)]
stopifnot(all(table(meta$entity, meta$label) == quota),
          uniqueN(meta$source) == uniqueN(inventory$source))
features <- rbindlist(lapply(unique(meta$source), function(path) {
  subset <- meta[source == path]
  d <- read_case(path, subset$row_id)
  if (!all(d$label == subset$label)) stop("Labels changed while reading ", path)
  d
}))
meta[, source := NULL]
message(sprintf("Selected %d windows per class in each of %d entities", quota, length(entities)))

project <- function(columns, state_name) {
  vectors <- copy(features[, ..columns])
  vectors[, group_id := .GRP, by = columns]
  ids <- vectors$group_id
  x <- as.matrix(vectors[!duplicated(ids), ..columns])
  n <- nrow(x)
  if (n < 5L) stop("Too few distinct vectors for t-SNE in ", state_name)
  perplexity <- min(30, (n - 2) / 3)
  set.seed(seed)
  fit <- Rtsne(x, dims = 2L, perplexity = perplexity, max_iter = 1000L,
               pca = TRUE, initial_dims = min(50L, n - 1L), theta = 0.5,
               check_duplicates = FALSE, normalize = TRUE, num_threads = 2L)
  if (!all(is.finite(fit$Y))) stop("Non-finite t-SNE coordinates")
  out <- copy(meta)
  out[, `:=`(state = state_name, duplicate_group = ids, x = fit$Y[ids, 1],
             y = fit$Y[ids, 2], used_perplexity = perplexity)]
  out[, mixed := uniqueN(label) > 1L, by = duplicate_group]
  out
}

coords <- rbindlist(list(project(before, "Before training"), project(after, "After training")))
coords[, state := factor(state, levels = c("Before training", "After training"))]
mixed <- unique(coords[mixed == TRUE], by = c("state", "duplicate_group"))
set.seed(seed)
draw <- coords[sample.int(.N)]
figure <- ggplot(draw, aes(x, y)) +
  geom_point(aes(colour = factor(label)), alpha = 0.5, size = 0.55, stroke = 0) +
  geom_point(data = mixed, shape = 4, size = 1.2, stroke = 0.35, colour = "black") +
  scale_colour_manual(values = c("0" = "#3977A8", "1" = "#D56934"),
                      labels = c("Normal", "Anomaly-containing")) +
  facet_wrap(~state, scales = "free", ncol = 2) +
  labs(title = sprintf("%s | %d entities | %d windows per panel",
                       dataset, length(entities), nrow(meta)),
       x = "t-SNE 1", y = "t-SNE 2", colour = NULL,
       caption = paste("Coordinates are fitted independently for the same test windows.",
                       "Black crosses mark identical feature vectors with mixed labels.", sep = "\n")) +
  guides(colour = guide_legend(override.aes = list(size = 2, alpha = 1))) +
  theme_classic(base_size = 9) +
  theme(legend.position = "bottom", plot.caption = element_text(hjust = 0))
ggsave(paste0(stem, ".pdf"), figure, width = 7, height = 4.6, useDingbats = FALSE)
fwrite(coords, paste0(stem, ".csv"))
message("Saved projections and paired plot to ", stem)
