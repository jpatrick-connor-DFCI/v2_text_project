# Figure 5: the longitudinal note transformer.
#   a  hold-out C-index, transformer versus the mean-pooled Cox text model (one point per endpoint)
#   b  attention by note type (share of attention / share of notes, per endpoint)
#   c  attention versus occlusion versus note timing (shares by days before the landmark)
#   d  sample patients: every note the model read, its effect on the risk and its attention
# Individual panels and compiled PNG/PDF, with panel letters and no plot titles.
#
# Reads fig5_transformer_vs_pooled.csv, fig5_attention_note_type.csv,
# fig5_attention_recency.csv and fig5_case_timelines.csv (figures/prep/figure5.py).

suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr); library(scales)
})

source("/data/gusev/USERS/jpconnor/code/v2_text_project/R/figure_utils.R")
source(file.path(REPO_ROOT, "R", "publication_style.R"))

FIG5_MIN_ENDPOINT_LABEL <- 10   # panel c draws per-endpoint lines only up to this many endpoints

# Endpoint display names and row order (death first, then metastatic sites).
FIG5_EVENT_LABELS <- c(death = "Death", adrenalM = "Adrenal mets", boneM = "Bone mets",
                       brainM = "Brain mets", liverM = "Liver mets", lungM = "Lung mets",
                       nodeM = "Node mets", peritonealM = "Peritoneal mets")
fig5_event_label <- function(event) {
  out <- unname(FIG5_EVENT_LABELS[as.character(event)])
  ifelse(is.na(out), as.character(event), out)
}
fig5_event_levels <- function(event) {
  seen <- unique(as.character(event))
  c(intersect(names(FIG5_EVENT_LABELS), seen), sort(setdiff(seen, names(FIG5_EVENT_LABELS))))
}

# The three quantities of panels c and d keep one color each across the figure.
FIG5_SERIES_COLORS <- c(notes = "#8C8C8C", attention = "#E08214", occlusion = "#2E6F9E")
FIG5_SERIES_LABELS <- c(notes = "Share of notes", attention = "Share of attention",
                        occlusion = "Share of note effect (|occlusion|)")
FIG5_NOTE_TYPE_COLORS <- c(Clinician = "#D62728", Imaging = "#1F77B4", Pathology = "#2CA02C",
                           Unknown = "#8C8C8C")
FIG5_RECENCY_LABELS <- c("0-7d" = "0-7", "7-30d" = "7-30", "30-90d" = "30-90", "90-180d" = "90-180",
                         "180-365d" = "180-365", "365-730d" = "365-730", ">730d" = ">730")


# ============================================================================
# fig5a: transformer versus mean-pooled Cox text model
# ============================================================================
build_fig5a <- function(scatter) {
  if (nrow(scatter) == 0) return(placeholder_panel("fig5_transformer_vs_pooled.csv empty"))
  d <- scatter %>%
    filter(!is.na(pooled_cindex), !is.na(transformer_cindex)) %>%
    mutate(plot_group = factor(group, levels = FIG2A_GROUP_ORDER))
  if (nrow(d) == 0) return(placeholder_panel("no endpoint with both hold-out C-indices"))
  lo <- max(0, min(c(d$pooled_cindex, d$transformer_cindex)) - 0.02)
  hi <- min(1, max(c(d$pooled_cindex, d$transformer_cindex)) + 0.02)
  n_higher <- sum(d$transformer_cindex > d$pooled_cindex)
  shown <- droplevels(d$plot_group)
  p <- ggplot(d, aes(pooled_cindex, transformer_cindex, color = plot_group, shape = plot_group)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#666666") +
    geom_point(data = filter(d, !as.character(plot_group) %in% c("death", "mets")),
               size = 1.2, alpha = 0.5) +
    # Death and the metastatic sites are drawn last and larger: a handful of
    # endpoints that would otherwise disappear in the cloud of diagnosis codes.
    geom_point(data = filter(d, as.character(plot_group) == "mets"), size = 2.2, alpha = 1) +
    geom_point(data = filter(d, as.character(plot_group) == "death"), size = 2.8, alpha = 1) +
    scale_color_manual(values = FIG2A_GROUP_COLORS, labels = FIG2A_GROUP_LABELS, name = NULL,
                       limits = levels(shown)) +
    scale_shape_manual(values = FIG2A_GROUP_SHAPES, labels = FIG2A_GROUP_LABELS, name = NULL,
                       limits = levels(shown)) +
    coord_fixed(xlim = c(lo, hi), ylim = c(lo, hi), expand = FALSE) +
    labs(x = "Mean-pooled text model C-index", y = "Note transformer C-index",
         title = "Transformer versus mean pooling",
         subtitle = sprintf("Transformer higher for %d of %d endpoints", n_higher, nrow(d))) +
    theme_manuscript() +
    theme(legend.position = c(0.98, 0.04), legend.justification = c(1, 0),
          legend.background = element_rect(fill = "white", color = NA))
  attr(p, "caption_detail") <- sprintf(
    paste0("Panel a includes %d endpoints with at least 10 held-out events; the transformer had the ",
           "higher C-index for %d (median difference %+.3f)."),
    nrow(d), n_higher, median(d$transformer_cindex - d$pooled_cindex))
  p
}


# ============================================================================
# fig5b: attention by note type
# ============================================================================
build_fig5b <- function(note_type) {
  if (nrow(note_type) == 0) return(placeholder_panel("fig5_attention_note_type.csv empty"))
  d <- note_type %>%
    filter(!is.na(note_type), is.finite(enrichment), enrichment > 0) %>%
    mutate(log2_enrichment = log2(enrichment),
           event = factor(event, levels = rev(fig5_event_levels(event))))
  if (nrow(d) == 0) return(placeholder_panel("no finite attention enrichment by note type"))
  lim <- max(0.5, max(abs(d$log2_enrichment)))
  ggplot(d, aes(note_type, event, fill = log2_enrichment)) +
    geom_tile(color = "white", linewidth = 0.6) +
    geom_text(aes(label = sprintf("%.2f\u00d7", enrichment),
                  color = abs(log2_enrichment) > 0.6 * lim),
              size = MANUSCRIPT_SMALL_TEXT_SIZE, show.legend = FALSE) +
    scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "#222222"), guide = "none") +
    scale_fill_gradient2(low = "#2E6F9E", mid = "#F7F7F7", high = "#C0392B", midpoint = 0,
                         limits = c(-lim, lim), name = "log2 attention\nenrichment") +
    scale_x_discrete(expand = c(0, 0)) +
    scale_y_discrete(labels = fig5_event_label, expand = c(0, 0)) +
    labs(x = NULL, y = NULL, title = "Attention by note type",
         subtitle = "Share of attention / share of notes") +
    theme_manuscript() +
    theme(axis.line = element_blank(), axis.ticks = element_blank(),
          legend.position = "right", legend.key.height = grid::unit(9, "mm"))
}


# ============================================================================
# fig5c: attention versus occlusion versus note timing
# ============================================================================
build_fig5c <- function(recency) {
  if (nrow(recency) == 0) return(placeholder_panel("fig5_attention_recency.csv empty"))
  # Oldest notes on the left, so time runs left to right as in panel d.
  bins <- recency %>% distinct(recency, recency_order) %>% arrange(desc(recency_order)) %>% pull(recency)
  d <- recency %>%
    select(endpoint, recency, notes = note_share, attention = attention_share,
           occlusion = occlusion_share) %>%
    pivot_longer(c(notes, attention, occlusion), names_to = "series", values_to = "share") %>%
    filter(is.finite(share)) %>%
    mutate(recency = factor(recency, levels = bins),
           series = factor(series, levels = names(FIG5_SERIES_COLORS)))
  if (nrow(d) == 0) return(placeholder_panel("no finite shares by note timing"))
  n_endpoints <- n_distinct(d$endpoint)
  centre <- d %>% group_by(series, recency) %>%
    summarise(median = median(share), q25 = quantile(share, 0.25), q75 = quantile(share, 0.75),
              .groups = "drop")
  dodge <- position_dodge(width = 0.55)
  p <- ggplot(centre, aes(recency, median, color = series, group = series))
  if (n_endpoints > 1 && n_endpoints <= FIG5_MIN_ENDPOINT_LABEL) {
    p <- p + geom_point(data = d, aes(y = share), position = dodge, size = 0.9, alpha = 0.35)
  }
  bin_labels <- ifelse(bins %in% names(FIG5_RECENCY_LABELS), FIG5_RECENCY_LABELS[bins], bins)
  p +
    geom_line(position = dodge, linewidth = 0.7) +
    geom_errorbar(aes(ymin = q25, ymax = q75), position = dodge, width = 0, linewidth = 0.6) +
    geom_point(position = dodge, size = 2.2) +
    scale_color_manual(values = FIG5_SERIES_COLORS, labels = FIG5_SERIES_LABELS, name = NULL) +
    scale_x_discrete(labels = unname(bin_labels)) +
    scale_y_continuous(labels = label_percent(accuracy = 1), limits = c(0, NA),
                       expand = expansion(mult = c(0, 0.06))) +
    labs(x = "Days before first treatment", y = "Share across a patient's notes",
         title = "Attention, note effect and note timing",
         subtitle = sprintf("Median and interquartile range across %d endpoint%s", n_endpoints,
                            ifelse(n_endpoints == 1, "", "s"))) +
    theme_manuscript() +
    theme(legend.position = "top", legend.justification = "left", legend.direction = "vertical",
          legend.box.margin = margin(0, 0, -4, 0),
          panel.grid.major.y = element_line(color = "grey92", linewidth = 0.3))
}


# ============================================================================
# fig5d: sample patient timelines
# ============================================================================
build_fig5d <- function(cases) {
  if (nrow(cases) == 0) return(placeholder_panel("fig5_case_timelines.csv empty"))
  header <- cases %>% distinct(case, n_notes, log_risk, notes_effect) %>% arrange(case) %>%
    mutate(strip = sprintf("Patient %d: %d notes, notes change log-risk by %+.2f",
                           case, n_notes, notes_effect))
  d <- cases %>%
    left_join(select(header, case, strip), by = "case") %>%
    mutate(strip = factor(strip, levels = header$strip),
           note_type = factor(ifelse(note_type %in% names(FIG5_NOTE_TYPE_COLORS), note_type, "Unknown"),
                              levels = names(FIG5_NOTE_TYPE_COLORS)))
  endpoint_event <- sub("^[^:]*:", "", unique(cases$endpoint)[1])
  ggplot(d, aes(days_from_landmark, occlusion, color = note_type)) +
    geom_hline(yintercept = 0, color = "#555555", linewidth = 0.3) +
    geom_segment(aes(xend = days_from_landmark, yend = 0), linewidth = 0.45, alpha = 0.8) +
    geom_point(aes(size = attention), alpha = 0.85) +
    facet_wrap(~strip, ncol = 1, scales = "free") +
    scale_color_manual(values = FIG5_NOTE_TYPE_COLORS, name = "Note type", drop = TRUE) +
    scale_size_area(max_size = 4.5, name = "Attention", labels = label_percent(accuracy = 1),
                    breaks = breaks_extended(3)) +
    scale_x_continuous(labels = label_comma()) +
    labs(x = "Days relative to first treatment",
         y = "Change in log-risk when the note is removed",
         title = sprintf("Sample patients (%s)", tolower(fig5_event_label(endpoint_event))),
         subtitle = "Above zero: the note raises predicted risk") +
    theme_manuscript() +
    theme(strip.text = element_text(size = 9, face = "bold", hjust = 0),
          legend.position = "bottom", legend.box = "vertical", legend.box.just = "left",
          legend.spacing.y = grid::unit(0, "mm"))
}


# ============================================================================
# Compose
# ============================================================================
p5a <- build_fig5a(load_figure_data("fig5_transformer_vs_pooled.csv"))
p5b <- build_fig5b(load_figure_data("fig5_attention_note_type.csv"))
p5c <- build_fig5c(load_figure_data("fig5_attention_recency.csv"))
p5d <- build_fig5d(load_figure_data("fig5_case_timelines.csv"))

retire_main_panels(5, letters[1:4])

.tag <- metric_tag()
save_panel(p5a, paste0("fig5a", .tag), group = "figure5", width = 4.2, height = 4.2, dpi = 600)
save_panel(p5b, paste0("fig5b", .tag), group = "figure5", width = 5.0, height = 3.8, dpi = 600)
save_panel(p5c, paste0("fig5c", .tag), group = "figure5", width = 5.0, height = 4.4, dpi = 600)
save_panel(p5d, paste0("fig5d", .tag), group = "figure5", width = 5.0, height = 6.4, dpi = 600)
save_compiled_figure(
  list(a = p5a, b = p5b, c = p5c, d = p5d),
  number = 5, width = COMPILED_FIGURE_WIDTH, height = 10.5,
  design = "ab\ncd", heights = c(1, 1.35)
)
