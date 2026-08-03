import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  ImageOff,
  Images,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import type {
  ArtifactAvailability,
  EventRecord,
  IncidentRecord,
  ScreenshotRecord,
} from "../types/api";

interface ScreenshotGalleryProps {
  screenshots: ScreenshotRecord[];
  events: EventRecord[];
  incidents: IncidentRecord[];
  incidentAvailability: ArtifactAvailability;
  hasRun: boolean;
}

const INCIDENTS_PER_PAGE = 4;
const LEGACY_SCREENSHOTS_PER_PAGE = 8;

function readableBytes(bytes: number): string {
  if (bytes <= 0) return "Size unavailable";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function label(value: string): string {
  return value.replaceAll("_", " ");
}

export function ScreenshotGallery({
  screenshots,
  events,
  incidents,
  incidentAvailability,
  hasRun,
}: ScreenshotGalleryProps) {
  const [page, setPage] = useState(0);
  const eventsById = useMemo(
    () => new Map(events.map((event) => [event.event_id, event])),
    [events],
  );
  const screenshotsByEventId = useMemo(
    () =>
      new Map(
        screenshots.flatMap((screenshot) =>
          screenshot.event_id
            ? [[screenshot.event_id, screenshot] as const]
            : [],
        ),
      ),
    [screenshots],
  );
  const evidenceGroups = useMemo(
    () =>
      incidents.flatMap((incident) => {
        const representatives = incident.representative_screenshot_ids.flatMap(
          (eventId) => {
            const screenshot = screenshotsByEventId.get(eventId);
            return screenshot ? [screenshot] : [];
          },
        );
        return representatives.length > 0
          ? [{ incident, screenshots: representatives }]
          : [];
      }),
    [incidents, screenshotsByEventId],
  );
  const itemCount =
    incidentAvailability === "available"
      ? evidenceGroups.length
      : screenshots.length;
  const pageSize =
    incidentAvailability === "available"
      ? INCIDENTS_PER_PAGE
      : LEGACY_SCREENSHOTS_PER_PAGE;
  const pageCount = Math.max(1, Math.ceil(itemCount / pageSize));

  useEffect(() => {
    setPage((current) => Math.min(current, pageCount - 1));
  }, [pageCount]);

  const pagedGroups = evidenceGroups.slice(
    page * INCIDENTS_PER_PAGE,
    (page + 1) * INCIDENTS_PER_PAGE,
  );
  const pagedLegacyScreenshots = screenshots.slice(
    page * LEGACY_SCREENSHOTS_PER_PAGE,
    (page + 1) * LEGACY_SCREENSHOTS_PER_PAGE,
  );

  return (
    <section
      className="panel screenshots-panel"
      aria-labelledby="screenshots-title"
    >
      <div className="section-heading">
        <div>
          <p className="eyebrow">Incident evidence</p>
          <h2 id="screenshots-title">Representative screenshots</h2>
        </div>
        <span className="count-badge">
          {incidentAvailability === "available"
            ? evidenceGroups.length
            : screenshots.length}
        </span>
      </div>
      <p className="worker-profile-note">
        {!hasRun
          ? "Completed runs show a bounded evidence set for each screenshot-eligible incident."
          : incidentAvailability === "available"
            ? "A bounded first, peak, and latest evidence set is retained for each eligible incident."
            : "Grouped incident evidence is unavailable, so this compatibility view shows raw event screenshots."}
      </p>

      {incidentAvailability === "available" && pagedGroups.length > 0 ? (
        <div className="incident-evidence-list">
          {pagedGroups.map(({ incident, screenshots: representatives }) => (
            <article
              className="incident-evidence-group"
              key={incident.incident_id}
            >
              <header>
                <div>
                  <strong>{label(incident.incident_type)}</strong>
                  <span>
                    {incident.track_id === null
                      ? "System"
                      : `Track ${incident.track_id}`}
                    {incident.ppe_item ? ` · ${incident.ppe_item}` : ""}
                    {incident.zone_name ? ` · ${incident.zone_name}` : ""}
                  </span>
                  <small className="incident-evidence-meta">
                    {incident.start_time_seconds.toFixed(2)}s–
                    {incident.end_time_seconds == null
                      ? "run end"
                      : `${incident.end_time_seconds.toFixed(2)}s`}
                    {incident.duration_seconds == null
                      ? ""
                      : ` · ${incident.duration_seconds.toFixed(2)}s duration`}
                    {` · ${incident.event_count} raw ${
                      incident.event_count === 1 ? "event" : "events"
                    }`}
                  </small>
                </div>
                <div>
                  <span className={`incident-state-badge ${incident.state}`}>
                    {incident.state}
                  </span>
                  <span className={`severity-pill ${incident.severity}`}>
                    {incident.severity}
                  </span>
                </div>
              </header>
              <div className="screenshot-grid bounded-grid">
                {representatives.map((screenshot) => (
                  <ScreenshotCard
                    key={`${incident.incident_id}-${screenshot.event_id ?? screenshot.filename}`}
                    screenshot={screenshot}
                    event={
                      screenshot.event_id
                        ? eventsById.get(screenshot.event_id)
                        : undefined
                    }
                    captionPrefix={incident.incident_id}
                  />
                ))}
              </div>
            </article>
          ))}
        </div>
      ) : incidentAvailability !== "available" &&
        pagedLegacyScreenshots.length > 0 ? (
        <div className="screenshot-grid">
          {pagedLegacyScreenshots.map((screenshot) => (
            <ScreenshotCard
              key={`${screenshot.filename}-${screenshot.event_id ?? "none"}`}
              screenshot={screenshot}
              event={
                screenshot.event_id
                  ? eventsById.get(screenshot.event_id)
                  : undefined
              }
              captionPrefix="Raw audit evidence"
            />
          ))}
        </div>
      ) : (
        <div className="empty-state">
          <Images size={30} aria-hidden="true" />
          <strong>
            {hasRun
              ? "No representative incident screenshots"
              : "Incident evidence will appear here"}
          </strong>
          <span>
            {hasRun
              ? incidentAvailability === "available"
                ? "No screenshot-eligible incident evidence was retained for this run."
                : "No raw screenshots are available for this compatibility view."
              : "Run a video to review bounded evidence for grouped incidents."}
          </span>
        </div>
      )}

      {itemCount > pageSize ? (
        <nav className="gallery-pagination" aria-label="Evidence pages">
          <button
            type="button"
            className="icon-button"
            disabled={page === 0}
            aria-label="Previous evidence page"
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
            aria-label="Next evidence page"
            onClick={() =>
              setPage((current) => Math.min(pageCount - 1, current + 1))
            }
          >
            <ChevronRight size={17} aria-hidden="true" />
          </button>
        </nav>
      ) : null}
    </section>
  );
}

function ScreenshotCard({
  screenshot,
  event,
  captionPrefix,
}: {
  screenshot: ScreenshotRecord;
  event?: EventRecord;
  captionPrefix: string;
}) {
  const [imageFailed, setImageFailed] = useState(false);
  const eventType = screenshot.event_type ?? event?.event_type;
  const severity = screenshot.severity ?? event?.severity;
  const workerId = screenshot.track_id ?? event?.track_id;
  const timeSeconds = screenshot.time_seconds ?? event?.time_seconds;

  return (
    <figure className="screenshot-card">
      <a
        className="screenshot-image focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
        href={screenshot.url}
        target="_blank"
        rel="noreferrer"
        aria-label={`Open ${screenshot.filename} in a new tab`}
      >
        {imageFailed ? (
          <span className="image-error">
            <ImageOff size={28} aria-hidden="true" /> Image unavailable
          </span>
        ) : (
          <img
            src={screenshot.url}
            alt={
              eventType
                ? `${label(eventType)} incident evidence`
                : "Safety incident evidence"
            }
            loading="lazy"
            onError={() => setImageFailed(true)}
          />
        )}
        <ExternalLink className="external-icon" size={16} aria-hidden="true" />
      </a>
      <figcaption>
        <div>
          <strong>{eventType ? label(eventType) : captionPrefix}</strong>
          {severity ? (
            <span className={`severity-pill ${severity}`}>{severity}</span>
          ) : null}
        </div>
        <p>
          {workerId === null || workerId === undefined
            ? "System"
            : `Track ${workerId}`}
          {timeSeconds !== null && timeSeconds !== undefined
            ? ` · ${timeSeconds.toFixed(2)}s`
            : ""}
        </p>
        <small>
          {captionPrefix} · {readableBytes(screenshot.size_bytes)}
        </small>
      </figcaption>
    </figure>
  );
}
