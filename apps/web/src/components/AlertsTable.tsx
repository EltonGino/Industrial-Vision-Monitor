import { FilterX, SearchX } from "lucide-react";
import { useMemo, useState } from "react";

import type { EventRecord, Severity } from "../types/api";

interface AlertsTableProps {
  events: EventRecord[];
  hasRun: boolean;
}

const severities: Severity[] = ["critical", "high", "medium", "low", "info"];

function eventLabel(value: string): string {
  return value.replaceAll("_", " ");
}

export function AlertsTable({ events, hasRun }: AlertsTableProps) {
  const [eventType, setEventType] = useState("all");
  const [workerId, setWorkerId] = useState("all");
  const [severity, setSeverity] = useState("all");

  const eventTypes = useMemo(
    () =>
      [...new Set(events.map((event) => event.event_type))].sort((a, b) =>
        a.localeCompare(b),
      ),
    [events],
  );
  const workerIds = useMemo(
    () =>
      [
        ...new Set(
          events.flatMap((event) =>
            event.track_id === null ? [] : [event.track_id],
          ),
        ),
      ].sort((a, b) => a - b),
    [events],
  );
  const includesSystemEvents = events.some((event) => event.track_id === null);

  const filteredEvents = useMemo(
    () =>
      [...events]
        .filter(
          (event) => eventType === "all" || event.event_type === eventType,
        )
        .filter((event) => {
          if (workerId === "all") return true;
          if (workerId === "system") return event.track_id === null;
          return event.track_id === Number(workerId);
        })
        .filter((event) => severity === "all" || event.severity === severity)
        .sort((a, b) => b.time_seconds - a.time_seconds),
    [eventType, events, severity, workerId],
  );

  const hasFilters =
    eventType !== "all" || workerId !== "all" || severity !== "all";

  return (
    <section className="panel table-panel" aria-labelledby="events-table-title">
      <div className="section-heading table-heading">
        <div>
          <p className="eyebrow">Raw audit view</p>
          <h2 id="events-table-title">Audit event records</h2>
        </div>
        <span className="result-count" aria-live="polite">
          {filteredEvents.length} of {events.length}
        </span>
      </div>

      <p className="worker-profile-note">
        These low-level transitions are retained for traceability. Multiple rows
        can belong to one grouped operator incident.
      </p>

      <div className="event-filters" aria-label="Event filters">
        <label>
          <span>Event type</span>
          <select
            value={eventType}
            onChange={(event) => setEventType(event.target.value)}
          >
            <option value="all">All event types</option>
            {eventTypes.map((value) => (
              <option key={value} value={value}>
                {eventLabel(value)}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>Worker ID</span>
          <select
            value={workerId}
            onChange={(event) => setWorkerId(event.target.value)}
          >
            <option value="all">All workers</option>
            {includesSystemEvents ? (
              <option value="system">System events</option>
            ) : null}
            {workerIds.map((value) => (
              <option key={value} value={value}>
                Worker {value}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>Severity</span>
          <select
            value={severity}
            onChange={(event) => setSeverity(event.target.value)}
          >
            <option value="all">All severities</option>
            {severities.map((value) => (
              <option key={value} value={value}>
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
            setEventType("all");
            setWorkerId("all");
            setSeverity("all");
          }}
        >
          <FilterX size={16} aria-hidden="true" />
          Reset
        </button>
      </div>

      {filteredEvents.length > 0 ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Time</th>
                <th scope="col">Type</th>
                <th scope="col">Worker</th>
                <th scope="col">Frame</th>
                <th scope="col">Severity</th>
                <th scope="col">PPE status</th>
                <th scope="col">Confidence</th>
              </tr>
            </thead>
            <tbody>
              {filteredEvents.map((event) => (
                <tr key={event.event_id}>
                  <td>{event.time_seconds.toFixed(2)}s</td>
                  <td className="event-type-cell">
                    {eventLabel(event.event_type)}
                  </td>
                  <td>
                    {event.track_id === null ? "System" : `#${event.track_id}`}
                  </td>
                  <td>{event.frame.toLocaleString()}</td>
                  <td>
                    <span className={`severity-pill ${event.severity}`}>
                      {event.severity}
                    </span>
                  </td>
                  <td>{event.ppe_status ?? "—"}</td>
                  <td>
                    {event.confidence > 0
                      ? `${Math.round(event.confidence * 100)}%`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="empty-state table-empty">
          <SearchX size={28} aria-hidden="true" />
          <strong>
            {events.length > 0
              ? "No events match these filters"
              : hasRun
                ? "No events were recorded"
                : "No run results yet"}
          </strong>
          <span>
            {events.length > 0
              ? "Adjust or reset the filters to see more events."
              : hasRun
                ? "The API returned an empty event list for this run."
                : "Process a video to populate the event table."}
          </span>
        </div>
      )}
    </section>
  );
}
