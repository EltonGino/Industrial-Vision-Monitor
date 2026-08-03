import {
  ChevronLeft,
  ChevronRight,
  FilterX,
  ShieldCheck,
  ShieldX,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import type {
  ArtifactAvailability,
  IncidentRecord,
  IncidentState,
  Severity,
} from "../types/api";

interface IncidentTimelineProps {
  incidents: IncidentRecord[];
  availability: ArtifactAvailability;
  hasRun: boolean;
}

const severities: Severity[] = ["critical", "high", "medium", "low", "info"];
const states: IncidentState[] = ["active", "pending", "resolved", "closed"];
const INCIDENTS_PER_PAGE = 20;

function label(value: string): string {
  return value.replaceAll("_", " ");
}

export function IncidentTimeline({
  incidents,
  availability,
  hasRun,
}: IncidentTimelineProps) {
  const [incidentType, setIncidentType] = useState("all");
  const [severity, setSeverity] = useState("all");
  const [trackId, setTrackId] = useState("all");
  const [state, setState] = useState("all");
  const [page, setPage] = useState(0);

  const types = useMemo(
    () => [...new Set(incidents.map((item) => item.incident_type))].sort(),
    [incidents],
  );
  const trackIds = useMemo(
    () =>
      [
        ...new Set(
          incidents.flatMap((item) =>
            item.track_id === null ? [] : [item.track_id],
          ),
        ),
      ].sort((left, right) => left - right),
    [incidents],
  );
  const hasSystemIncidents = incidents.some((item) => item.track_id === null);
  const filtered = useMemo(
    () =>
      [...incidents]
        .filter(
          (item) =>
            incidentType === "all" || item.incident_type === incidentType,
        )
        .filter((item) => severity === "all" || item.severity === severity)
        .filter((item) => state === "all" || item.state === state)
        .filter((item) => {
          if (trackId === "all") return true;
          if (trackId === "system") return item.track_id === null;
          return item.track_id === Number(trackId);
        })
        .sort(
          (left, right) =>
            Number(right.state === "active") -
              Number(left.state === "active") ||
            right.start_time_seconds - left.start_time_seconds,
        ),
    [incidentType, incidents, severity, state, trackId],
  );
  const hasFilters =
    incidentType !== "all" ||
    severity !== "all" ||
    trackId !== "all" ||
    state !== "all";
  const pageCount = Math.max(
    1,
    Math.ceil(filtered.length / INCIDENTS_PER_PAGE),
  );
  const pagedIncidents = filtered.slice(
    page * INCIDENTS_PER_PAGE,
    (page + 1) * INCIDENTS_PER_PAGE,
  );

  useEffect(
    () => setPage((current) => Math.min(current, pageCount - 1)),
    [pageCount],
  );

  return (
    <section
      className="panel incident-timeline-panel"
      aria-labelledby="incident-timeline-title"
    >
      <div className="section-heading table-heading">
        <div>
          <p className="eyebrow">Operator incident timeline</p>
          <h2 id="incident-timeline-title">Grouped safety incidents</h2>
        </div>
        <span className="result-count" aria-live="polite">
          {filtered.length} of {incidents.length}
        </span>
      </div>
      <p className="worker-profile-note">
        Compatible audit transitions are grouped into one lifecycle with an
        active or resolved state.
      </p>

      {availability === "available" ? (
        <>
          <div className="incident-filters" aria-label="Incident filters">
            <label>
              <span>Type</span>
              <select
                value={incidentType}
                onChange={(event) => {
                  setIncidentType(event.target.value);
                  setPage(0);
                }}
              >
                <option value="all">All incident types</option>
                {types.map((value) => (
                  <option value={value} key={value}>
                    {label(value)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Severity</span>
              <select
                value={severity}
                onChange={(event) => {
                  setSeverity(event.target.value);
                  setPage(0);
                }}
              >
                <option value="all">All severities</option>
                {severities.map((value) => (
                  <option value={value} key={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Track</span>
              <select
                value={trackId}
                onChange={(event) => {
                  setTrackId(event.target.value);
                  setPage(0);
                }}
              >
                <option value="all">All tracks</option>
                {hasSystemIncidents ? (
                  <option value="system">System</option>
                ) : null}
                {trackIds.map((value) => (
                  <option value={value} key={value}>
                    Track {value}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>State</span>
              <select
                value={state}
                onChange={(event) => {
                  setState(event.target.value);
                  setPage(0);
                }}
              >
                <option value="all">All states</option>
                {states.map((value) => (
                  <option value={value} key={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              className="clear-filters focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
              disabled={!hasFilters}
              onClick={() => {
                setIncidentType("all");
                setSeverity("all");
                setTrackId("all");
                setState("all");
                setPage(0);
              }}
            >
              <FilterX size={16} aria-hidden="true" /> Reset
            </button>
          </div>
          {filtered.length > 0 ? (
            <div className="incident-timeline">
              {pagedIncidents.map((incident) => (
                <IncidentTimelineItem
                  incident={incident}
                  key={incident.incident_id}
                />
              ))}
            </div>
          ) : (
            <div className="empty-state compact">
              <ShieldCheck size={28} aria-hidden="true" />
              <strong>
                {incidents.length > 0
                  ? "No incidents match these filters"
                  : hasRun
                    ? "No operator incidents were created"
                    : "Incident results will appear here"}
              </strong>
              <span>
                {incidents.length > 0
                  ? "Reset or change the filters to continue review."
                  : "An empty incident list can be valid when no configured condition is confirmed."}
              </span>
            </div>
          )}
          {filtered.length > INCIDENTS_PER_PAGE ? (
            <nav className="gallery-pagination" aria-label="Incident pages">
              <button
                type="button"
                className="icon-button"
                disabled={page === 0}
                aria-label="Previous incident page"
                onClick={() => setPage((current) => Math.max(0, current - 1))}
              >
                <ChevronLeft size={17} aria-hidden="true" />
              </button>
              <span aria-live="polite">
                Page {page + 1} of {pageCount}
              </span>
              <button
                type="button"
                className="icon-button"
                disabled={page >= pageCount - 1}
                aria-label="Next incident page"
                onClick={() =>
                  setPage((current) => Math.min(pageCount - 1, current + 1))
                }
              >
                <ChevronRight size={17} aria-hidden="true" />
              </button>
            </nav>
          ) : null}
        </>
      ) : (
        <div className="empty-state compact compatibility-empty">
          <ShieldX size={28} aria-hidden="true" />
          <strong>
            {!hasRun
              ? "Incident results will appear here"
              : availability === "legacy_unavailable"
                ? "Grouped incidents unavailable for this legacy run"
                : "Grouped incidents could not be loaded"}
          </strong>
          <span>
            {!hasRun
              ? "Complete a run to review grouped safety-condition lifecycles."
              : availability === "legacy_unavailable"
                ? "Use the raw audit view below or reprocess the source video to create incident lifecycles."
                : "The raw audit events remain available for review."}
          </span>
        </div>
      )}
    </section>
  );
}

function IncidentTimelineItem({ incident }: { incident: IncidentRecord }) {
  const scope = [
    incident.track_id === null ? "System" : `Track ${incident.track_id}`,
    incident.ppe_item,
    incident.zone_name,
    incident.vehicle_class,
  ].filter(Boolean);
  return (
    <article className={`incident-item ${incident.severity}`}>
      <div className="incident-time">
        <strong>{incident.start_time_seconds.toFixed(2)}s</strong>
        <span>
          {incident.end_time_seconds == null
            ? "ongoing at run end"
            : `to ${incident.end_time_seconds.toFixed(2)}s`}
        </span>
      </div>
      <div className="incident-main">
        <div>
          <strong>{label(incident.incident_type)}</strong>
          <span className={`incident-state-badge ${incident.state}`}>
            {incident.state}
          </span>
          <span className={`severity-pill ${incident.severity}`}>
            {incident.severity}
          </span>
        </div>
        <p>{scope.join(" · ")}</p>
        <small>
          {incident.event_count} raw{" "}
          {incident.event_count === 1 ? "event" : "events"}
          {incident.duration_seconds == null
            ? ""
            : ` · ${incident.duration_seconds.toFixed(2)}s duration`}
          {incident.resolution_reason
            ? ` · ${label(incident.resolution_reason)}`
            : ""}
        </small>
      </div>
      <code>{incident.incident_id}</code>
    </article>
  );
}
