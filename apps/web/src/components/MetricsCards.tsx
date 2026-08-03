import {
  Activity,
  AlertOctagon,
  Clock3,
  Gauge,
  HardHat,
  ListChecks,
  MapPin,
  ScanLine,
  ShieldAlert,
  Siren,
  UserRoundSearch,
  Users,
} from "lucide-react";

import type { ProcessingMetrics } from "../types/api";

interface MetricsCardsProps {
  metrics: ProcessingMetrics | null;
}

const cards = [
  {
    key: "peakTracks",
    label: "Peak tracks visible",
    icon: Users,
    title:
      "Maximum confirmed tracker IDs visible in one processed frame; not a unique-person count.",
  },
  {
    key: "profiles",
    label: "Track profiles",
    icon: UserRoundSearch,
    title:
      "Confirmed tracker trajectories across the run. Tracking loss can create another profile for the same person.",
  },
  {
    key: "activeIncidents",
    label: "Active incidents",
    icon: Siren,
    tone: "danger",
  },
  {
    key: "totalIncidents",
    label: "Total incidents",
    icon: ShieldAlert,
  },
  {
    key: "rawEvents",
    label: "Raw audit events",
    icon: ListChecks,
    title:
      "Low-level audit transitions. Several raw events can belong to one operator incident.",
  },
  {
    key: "missingPpeIncidents",
    label: "Missing-PPE incidents",
    icon: HardHat,
    tone: "warning",
  },
  {
    key: "zoneIncidents",
    label: "Zone incidents",
    icon: MapPin,
    tone: "warning",
  },
  {
    key: "criticalIncidents",
    label: "Critical incidents",
    icon: AlertOctagon,
    tone: "danger",
  },
  { key: "processingFps", label: "Processing FPS", icon: Gauge },
  { key: "sourceFps", label: "Source FPS", icon: ScanLine },
  { key: "duration", label: "Duration", icon: Clock3 },
  { key: "frames", label: "Frames", icon: Activity },
] as const;

export function MetricsCards({ metrics }: MetricsCardsProps) {
  const unavailable = "N/A";
  const values: Record<(typeof cards)[number]["key"], string> = metrics
    ? {
        peakTracks:
          metrics.peak_confirmed_tracks === undefined
            ? unavailable
            : metrics.peak_confirmed_tracks.toLocaleString(),
        profiles: (
          metrics.confirmed_track_ids_total ?? metrics.total_workers_detected
        ).toLocaleString(),
        activeIncidents:
          metrics.active_incidents === undefined
            ? unavailable
            : metrics.active_incidents.toLocaleString(),
        totalIncidents:
          (metrics.incidents_total ?? metrics.total_incidents) === undefined
            ? unavailable
            : (
                metrics.incidents_total ??
                metrics.total_incidents ??
                0
              ).toLocaleString(),
        rawEvents: metrics.total_events.toLocaleString(),
        missingPpeIncidents:
          metrics.confirmed_missing_ppe_incidents === undefined
            ? unavailable
            : metrics.confirmed_missing_ppe_incidents.toLocaleString(),
        zoneIncidents:
          metrics.restricted_zone_incidents === undefined
            ? unavailable
            : metrics.restricted_zone_incidents.toLocaleString(),
        criticalIncidents:
          metrics.incident_severity_counts === undefined
            ? unavailable
            : (metrics.incident_severity_counts.critical ?? 0).toLocaleString(),
        processingFps: metrics.processing_fps.toFixed(1),
        sourceFps: metrics.source_fps.toFixed(1),
        duration: `${metrics.duration_seconds.toFixed(1)}s`,
        frames: metrics.frame_count.toLocaleString(),
      }
    : (Object.fromEntries(cards.map((card) => [card.key, "—"])) as Record<
        (typeof cards)[number]["key"],
        string
      >);

  return (
    <section
      className="metric-grid"
      aria-label="Run metrics"
      aria-busy={metrics === null}
    >
      {cards.map((card) => {
        const Icon = card.icon;
        const value = values[card.key];
        const isLegacyUnavailable = metrics !== null && value === unavailable;
        return (
          <article
            className={`metric-card ${"tone" in card ? card.tone : ""}`}
            key={card.key}
            title={
              isLegacyUnavailable
                ? "Unavailable for this legacy run; reprocess the source video to generate this metric."
                : "title" in card
                  ? card.title
                  : undefined
            }
          >
            <div className="metric-icon" aria-hidden="true">
              <Icon size={18} />
            </div>
            <span>{card.label}</span>
            <strong>{value}</strong>
          </article>
        );
      })}
    </section>
  );
}
