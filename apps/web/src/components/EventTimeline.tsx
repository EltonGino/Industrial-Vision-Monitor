import { Clock3 } from "lucide-react";

import type { EventRecord } from "../types/api";

interface EventTimelineProps {
  events: EventRecord[];
  hasRun: boolean;
}

function eventLabel(value: string): string {
  return value.replaceAll("_", " ");
}

export function EventTimeline({ events, hasRun }: EventTimelineProps) {
  const latestEvents = [...events]
    .sort((a, b) => b.time_seconds - a.time_seconds)
    .slice(0, 8);

  return (
    <section className="panel timeline-panel" aria-labelledby="timeline-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Raw audit view</p>
          <h2 id="timeline-title">Latest audit transitions</h2>
        </div>
        <span className="count-badge">{events.length}</span>
      </div>
      {latestEvents.length > 0 ? (
        <div className="timeline">
          {latestEvents.map((event) => (
            <article
              className={`timeline-item ${event.severity}`}
              key={event.event_id}
            >
              <time dateTime={event.timestamp}>
                {event.time_seconds.toFixed(2)}s
              </time>
              <div>
                <strong>{eventLabel(event.event_type)}</strong>
                <span>Frame {event.frame.toLocaleString()}</span>
              </div>
              <em>
                {event.track_id === null
                  ? "system"
                  : `worker ${event.track_id}`}
              </em>
            </article>
          ))}
        </div>
      ) : (
        <div className="empty-state compact">
          <Clock3 size={28} aria-hidden="true" />
          <strong>
            {hasRun
              ? "No audit events were recorded"
              : "The raw audit timeline is empty"}
          </strong>
          <span>
            {hasRun
              ? "The completed run returned an empty raw event list."
              : "Low-level transitions will appear after a run completes."}
          </span>
        </div>
      )}
    </section>
  );
}
