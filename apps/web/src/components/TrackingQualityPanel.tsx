import { Route, ScanSearch, Unplug, Waypoints } from "lucide-react";

import type {
  ArtifactAvailability,
  TrackingDiagnosticsArtifact,
} from "../types/api";

interface TrackingQualityPanelProps {
  diagnostics: TrackingDiagnosticsArtifact | null;
  availability: ArtifactAvailability;
  hasRun: boolean;
}

export function TrackingQualityPanel({
  diagnostics,
  availability,
  hasRun,
}: TrackingQualityPanelProps) {
  const summary = diagnostics?.summary;

  return (
    <section className="panel tracking-panel" aria-labelledby="tracking-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Tracking quality</p>
          <h2 id="tracking-title">Anonymous continuity diagnostics</h2>
        </div>
        <Waypoints size={21} aria-hidden="true" />
      </div>
      {summary ? (
        <>
          <div className="tracking-summary-grid">
            <div>
              <ScanSearch size={17} aria-hidden="true" />
              <span>Short confirmed tracks</span>
              <strong>{summary.short_confirmed_tracks}</strong>
            </div>
            <div>
              <Route size={17} aria-hidden="true" />
              <span>Probable fragments</span>
              <strong>{summary.probable_fragmentation_count}</strong>
            </div>
            <div>
              <Waypoints size={17} aria-hidden="true" />
              <span>Median duration</span>
              <strong>
                {summary.median_track_duration_seconds.toFixed(1)}s
              </strong>
            </div>
            <div>
              <Unplug size={17} aria-hidden="true" />
              <span>Identity switches</span>
              <strong>
                {summary.identity_switches === null
                  ? "Not measured"
                  : summary.identity_switches}
              </strong>
            </div>
          </div>
          <p className="tracking-disclosure">
            Probable fragmentation is a temporal/spatial review flag, not a
            verified identity match. Identity switches require labeled tracking
            ground truth and are intentionally not inferred here.
          </p>
        </>
      ) : (
        <div className="empty-state compact compatibility-empty">
          <Waypoints size={28} aria-hidden="true" />
          <strong>
            {!hasRun
              ? "Tracking diagnostics will appear here"
              : availability === "legacy_unavailable"
                ? "Unavailable for this run"
                : "Tracking diagnostics could not be loaded"}
          </strong>
          <span>
            {!hasRun
              ? "Complete a run to inspect track durations and fragmentation flags."
              : availability === "legacy_unavailable"
                ? "This may be a legacy run or diagnostics may be disabled. Reprocess with tracking diagnostics enabled to generate continuity data."
                : "Worker profiles remain available, but continuity quality cannot be summarized."}
          </span>
        </div>
      )}
    </section>
  );
}
