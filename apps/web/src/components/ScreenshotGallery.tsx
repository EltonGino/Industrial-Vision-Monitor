import { ExternalLink, ImageOff, Images } from "lucide-react";
import { useState } from "react";

import type { EventRecord, ScreenshotRecord } from "../types/api";

interface ScreenshotGalleryProps {
  screenshots: ScreenshotRecord[];
  events: EventRecord[];
  hasRun: boolean;
}

function readableBytes(bytes: number): string {
  if (bytes <= 0) return "Size unavailable";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ScreenshotGallery({
  screenshots,
  events,
  hasRun,
}: ScreenshotGalleryProps) {
  const eventsById = new Map(events.map((event) => [event.event_id, event]));

  return (
    <section
      className="panel screenshots-panel"
      aria-labelledby="screenshots-title"
    >
      <div className="section-heading">
        <div>
          <p className="eyebrow">Evidence</p>
          <h2 id="screenshots-title">Violation screenshots</h2>
        </div>
        <span className="count-badge">{screenshots.length}</span>
      </div>
      {screenshots.length > 0 ? (
        <div className="screenshot-grid">
          {screenshots.map((screenshot) => {
            const event = screenshot.event_id
              ? eventsById.get(screenshot.event_id)
              : undefined;
            return (
              <ScreenshotCard
                key={`${screenshot.filename}-${screenshot.event_id ?? "none"}`}
                screenshot={screenshot}
                event={event}
              />
            );
          })}
        </div>
      ) : (
        <div className="empty-state">
          <Images size={30} aria-hidden="true" />
          <strong>
            {hasRun
              ? "No violation screenshots"
              : "Screenshot evidence will appear here"}
          </strong>
          <span>
            {hasRun
              ? "No screenshots were generated for this run. This can be valid when no screenshot-eligible violations occur."
              : "Run a video to view images captured for safety violations."}
          </span>
        </div>
      )}
    </section>
  );
}

function ScreenshotCard({
  screenshot,
  event,
}: {
  screenshot: ScreenshotRecord;
  event?: EventRecord;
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
            <ImageOff size={28} aria-hidden="true" />
            Image unavailable
          </span>
        ) : (
          <img
            src={screenshot.url}
            alt={
              eventType
                ? `${eventType.replaceAll("_", " ")} violation`
                : "Violation screenshot"
            }
            loading="lazy"
            onError={() => setImageFailed(true)}
          />
        )}
        <ExternalLink className="external-icon" size={16} aria-hidden="true" />
      </a>
      <figcaption>
        <div>
          <strong>
            {eventType?.replaceAll("_", " ") ?? screenshot.filename}
          </strong>
          {severity ? (
            <span className={`severity-pill ${severity}`}>{severity}</span>
          ) : null}
        </div>
        <p>
          {workerId === null || workerId === undefined
            ? "System"
            : `Worker #${workerId}`}
          {timeSeconds !== null && timeSeconds !== undefined
            ? ` · ${timeSeconds.toFixed(2)}s`
            : ""}
        </p>
        <small>{readableBytes(screenshot.size_bytes)}</small>
      </figcaption>
    </figure>
  );
}
