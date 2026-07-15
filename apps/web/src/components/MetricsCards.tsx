import {
  Activity,
  AlertCircle,
  AlertOctagon,
  AlertTriangle,
  Clock3,
  Gauge,
  HardHat,
  ListChecks,
  ScanLine,
  Users,
} from "lucide-react";

import type { ProcessingMetrics } from "../types/api";

interface MetricsCardsProps {
  metrics: ProcessingMetrics | null;
}

const cards = [
  {
    key: "workers",
    label: "Peak workers visible",
    icon: Users,
    title:
      "Maximum confirmed worker tracks visible in one frame; this is not biometric identity counting.",
  },
  { key: "events", label: "Total events", icon: ListChecks },
  { key: "critical", label: "Critical", icon: AlertOctagon, tone: "danger" },
  { key: "high", label: "High", icon: AlertTriangle, tone: "warning" },
  { key: "medium", label: "Medium", icon: AlertCircle },
  { key: "missing", label: "Missing PPE", icon: HardHat },
  { key: "processingFps", label: "Processing FPS", icon: Gauge },
  { key: "sourceFps", label: "Source FPS", icon: ScanLine },
  { key: "duration", label: "Duration", icon: Clock3 },
  { key: "frames", label: "Frames", icon: Activity },
] as const;

export function MetricsCards({ metrics }: MetricsCardsProps) {
  const hasPeakWorkerMetric = metrics?.peak_confirmed_tracks !== undefined;
  const values: Record<(typeof cards)[number]["key"], string> = metrics
    ? {
        workers: (
          metrics.peak_confirmed_tracks ?? metrics.total_workers_detected
        ).toLocaleString(),
        events: metrics.total_events.toLocaleString(),
        critical: (metrics.severity_counts.critical ?? 0).toLocaleString(),
        high: (metrics.severity_counts.high ?? 0).toLocaleString(),
        medium: (metrics.severity_counts.medium ?? 0).toLocaleString(),
        missing: (metrics.ppe_status_counts.missing ?? 0).toLocaleString(),
        processingFps: metrics.processing_fps.toFixed(1),
        sourceFps: metrics.source_fps.toFixed(1),
        duration: `${metrics.duration_seconds.toFixed(1)}s`,
        frames: metrics.frame_count.toLocaleString(),
      }
    : {
        workers: "—",
        events: "—",
        critical: "—",
        high: "—",
        medium: "—",
        missing: "—",
        processingFps: "—",
        sourceFps: "—",
        duration: "—",
        frames: "—",
      };

  return (
    <section
      className="metric-grid"
      aria-label="Run metrics"
      aria-busy={metrics === null}
    >
      {cards.map((card) => {
        const Icon = card.icon;
        const legacyWorkerMetric =
          card.key === "workers" && metrics !== null && !hasPeakWorkerMetric;
        const label = legacyWorkerMetric ? "Confirmed track IDs" : card.label;
        const title = legacyWorkerMetric
          ? "Legacy run: cumulative confirmed tracker IDs, not unique physical workers. Reprocess to record the peak-visible metric."
          : "title" in card
            ? card.title
            : undefined;
        return (
          <article
            className={`metric-card ${"tone" in card ? card.tone : ""}`}
            key={card.key}
            title={title}
          >
            <div className="metric-icon" aria-hidden="true">
              <Icon size={18} />
            </div>
            <span>{label}</span>
            <strong>{values[card.key]}</strong>
          </article>
        );
      })}
    </section>
  );
}
