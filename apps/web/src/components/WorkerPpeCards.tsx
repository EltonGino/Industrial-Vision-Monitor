import {
  AlertTriangle,
  CheckCircle2,
  CircleHelp,
  Filter,
  ShieldAlert,
  UserRoundSearch,
} from "lucide-react";
import { useMemo, useState } from "react";

import type { PpeState, PpeStatus, WorkerProfile } from "../types/api";

interface WorkerPpeCardsProps {
  workers: WorkerProfile[];
  hasRun: boolean;
}

type WorkerFilter =
  | "all"
  | "active_violation"
  | "resolved"
  | "confirmed_missing"
  | "no_confirmed_violation"
  | "not_verified"
  | "short_track"
  | "probable_fragmented";
type WorkerSort =
  "active_violation" | "severity" | "latest_seen" | "duration" | "track";

const ppeOrder = ["helmet", "vest", "gloves", "boots", "goggles"];

function orderedPpe(worker: WorkerProfile): [string, PpeState][] {
  return Object.entries(worker.ppe_profile)
    .flatMap(([item, state]) =>
      state ? [[item, state] as [string, PpeState]] : [],
    )
    .sort(([left], [right]) => {
      const leftIndex = ppeOrder.indexOf(left);
      const rightIndex = ppeOrder.indexOf(right);
      return (
        (leftIndex < 0 ? 99 : leftIndex) - (rightIndex < 0 ? 99 : rightIndex)
      );
    });
}

function conclusionStatus(state: PpeState): PpeStatus {
  return state.track_conclusion?.status ?? state.status;
}

function isConfirmed(state: PpeState): boolean {
  return state.track_conclusion?.confirmed ?? false;
}

function confirmedMissingItems(worker: WorkerProfile): [string, PpeState][] {
  return orderedPpe(worker).filter(
    ([, state]) => isConfirmed(state) && conclusionStatus(state) === "missing",
  );
}

function confirmedPresentItems(worker: WorkerProfile): [string, PpeState][] {
  return orderedPpe(worker).filter(
    ([, state]) => isConfirmed(state) && conclusionStatus(state) === "present",
  );
}

function notVerifiedItems(worker: WorkerProfile): [string, PpeState][] {
  return orderedPpe(worker).filter(([, state]) => !isConfirmed(state));
}

function hasActiveIncident(worker: WorkerProfile): boolean {
  return (
    orderedPpe(worker).some(
      ([, state]) => state.incident?.state === "active",
    ) || worker.alerts.some((alert) => alert.incident_state === "active")
  );
}

function hasResolvedIncident(worker: WorkerProfile): boolean {
  return (
    orderedPpe(worker).some(
      ([, state]) =>
        state.track_conclusion?.resolved_after_missing ||
        state.incident?.state === "resolved" ||
        state.incident?.state === "closed",
    ) ||
    worker.alerts.some(
      (alert) =>
        alert.incident_state === "resolved" ||
        alert.incident_state === "closed",
    )
  );
}

function severityScore(worker: WorkerProfile): number {
  const weights = { info: 0, low: 1, medium: 2, high: 3, critical: 4 };
  return worker.alerts.reduce(
    (highest, alert) => Math.max(highest, weights[alert.severity]),
    confirmedMissingItems(worker).length > 0 ? weights.high : 0,
  );
}

export function WorkerPpeCards({ workers, hasRun }: WorkerPpeCardsProps) {
  const [filter, setFilter] = useState<WorkerFilter>("all");
  const [sort, setSort] = useState<WorkerSort>("active_violation");

  const visibleWorkers = useMemo(() => {
    const filtered = workers.filter((worker) => {
      if (filter === "active_violation") return hasActiveIncident(worker);
      if (filter === "resolved") return hasResolvedIncident(worker);
      if (filter === "confirmed_missing")
        return confirmedMissingItems(worker).length > 0;
      if (filter === "no_confirmed_violation")
        return (
          confirmedMissingItems(worker).length === 0 &&
          !hasActiveIncident(worker)
        );
      if (filter === "not_verified") return notVerifiedItems(worker).length > 0;
      if (filter === "short_track") return Boolean(worker.short_track);
      if (filter === "probable_fragmented")
        return Boolean(
          worker.probable_fragment_source || worker.probable_fragment_target,
        );
      return true;
    });
    return filtered.sort((left, right) => {
      if (sort === "track") return left.track_id - right.track_id;
      if (sort === "latest_seen")
        return right.last_seen_frame - left.last_seen_frame;
      if (sort === "duration")
        return (right.duration_frames ?? 0) - (left.duration_frames ?? 0);
      if (sort === "severity")
        return (
          severityScore(right) - severityScore(left) ||
          right.last_seen_frame - left.last_seen_frame ||
          left.track_id - right.track_id
        );
      return (
        Number(hasActiveIncident(right)) - Number(hasActiveIncident(left)) ||
        severityScore(right) - severityScore(left) ||
        right.last_seen_frame - left.last_seen_frame ||
        left.track_id - right.track_id
      );
    });
  }, [filter, sort, workers]);

  return (
    <section className="panel worker-panel" aria-labelledby="workers-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Confirmed track profiles</p>
          <h2 id="workers-title">PPE conclusions</h2>
        </div>
        <span className="count-badge">{workers.length}</span>
      </div>
      <p className="worker-profile-note">
        Profiles are anonymous tracker trajectories, not unique people.
        Confirmed conclusions summarize sustained evaluable evidence; detector
        silence remains not verified.
      </p>

      {workers.length > 0 ? (
        <>
          <div className="worker-controls" aria-label="Worker profile controls">
            <label>
              <span>
                <Filter size={14} aria-hidden="true" /> Filter
              </span>
              <select
                value={filter}
                onChange={(event) =>
                  setFilter(event.target.value as WorkerFilter)
                }
              >
                <option value="all">All profiles</option>
                <option value="active_violation">Active violations</option>
                <option value="resolved">Resolved violations</option>
                <option value="confirmed_missing">Confirmed missing PPE</option>
                <option value="no_confirmed_violation">
                  No confirmed violation
                </option>
                <option value="not_verified">Has not-verified items</option>
                <option value="short_track">Short tracks</option>
                <option value="probable_fragmented">
                  Probable fragmented tracks
                </option>
              </select>
            </label>
            <label>
              <span>Sort</span>
              <select
                value={sort}
                onChange={(event) => setSort(event.target.value as WorkerSort)}
              >
                <option value="active_violation">
                  Active violations first
                </option>
                <option value="severity">Highest severity</option>
                <option value="latest_seen">Latest seen</option>
                <option value="duration">Longest duration</option>
                <option value="track">Track ID</option>
              </select>
            </label>
            <span className="result-count" aria-live="polite">
              {visibleWorkers.length} of {workers.length}
            </span>
          </div>
          {visibleWorkers.length > 0 ? (
            <div className="worker-list">
              {visibleWorkers.map((worker) => (
                <WorkerCard worker={worker} key={worker.track_id} />
              ))}
            </div>
          ) : (
            <div className="empty-state compact">
              <UserRoundSearch size={28} aria-hidden="true" />
              <strong>No profiles match this filter</strong>
              <span>Select another worker category to continue review.</span>
            </div>
          )}
        </>
      ) : (
        <div className="empty-state compact">
          <UserRoundSearch size={28} aria-hidden="true" />
          <strong>
            {hasRun
              ? "No worker tracks were confirmed"
              : "Worker track profiles will appear here"}
          </strong>
          <span>
            {hasRun
              ? "This run did not produce any confirmed worker track profiles."
              : "Complete a video run to inspect PPE conclusions by track."}
          </span>
        </div>
      )}
    </section>
  );
}

function WorkerCard({ worker }: { worker: WorkerProfile }) {
  const missing = confirmedMissingItems(worker);
  const present = confirmedPresentItems(worker);
  const notVerified = notVerifiedItems(worker);
  const legacyProfile = orderedPpe(worker).some(
    ([, state]) => state.track_conclusion === undefined,
  );
  const activeIncident = hasActiveIncident(worker);
  const resolvedIncident = hasResolvedIncident(worker);

  return (
    <article className={`worker-card ${activeIncident ? "priority" : ""}`}>
      <header>
        <div>
          <strong>Worker track #{worker.track_id}</strong>
          <span>
            Frames {worker.first_seen_frame.toLocaleString()}–
            {worker.last_seen_frame.toLocaleString()}
            {worker.duration_seconds != null
              ? ` · ${worker.duration_seconds.toFixed(1)}s`
              : ""}
          </span>
        </div>
        <span
          className={`incident-state-badge ${
            activeIncident ? "active" : resolvedIncident ? "resolved" : "quiet"
          }`}
        >
          {activeIncident
            ? "Active violation"
            : resolvedIncident
              ? "Resolved violation"
              : "No confirmed violation"}
        </span>
      </header>

      {missing.length > 0 ? (
        <div className="ppe-conclusion-group missing-group">
          <h3>
            <ShieldAlert size={16} aria-hidden="true" /> Confirmed missing
          </h3>
          {missing.map(([item, state]) => (
            <MissingConclusion item={item} state={state} key={item} />
          ))}
        </div>
      ) : null}

      {present.length > 0 ? (
        <div className="ppe-conclusion-group present-group">
          <h3>
            <CheckCircle2 size={16} aria-hidden="true" /> Confirmed present
          </h3>
          <div className="ppe-chip-row">
            {present.map(([item, state]) => (
              <span className="ppe-chip present" key={item}>
                {item}
                {state.track_conclusion?.resolved_after_missing
                  ? " · resolved"
                  : ""}
              </span>
            ))}
          </div>
        </div>
      ) : null}

      {notVerified.length > 0 ? (
        <div className="ppe-conclusion-group unknown-group">
          <h3>
            <CircleHelp size={16} aria-hidden="true" /> Not verified
          </h3>
          <div className="ppe-chip-row">
            {notVerified.map(([item, state]) => (
              <span
                className="ppe-chip unknown"
                key={item}
                title={
                  state.current_observation?.reason
                    ? `Latest reason: ${state.current_observation.reason.replaceAll("_", " ")}`
                    : "No confirmed temporal conclusion"
                }
              >
                {item}
                {legacyProfile && state.status !== "unknown"
                  ? ` · legacy ${state.status}`
                  : ""}
              </span>
            ))}
          </div>
        </div>
      ) : null}

      {legacyProfile ? (
        <p className="legacy-profile-note">
          <AlertTriangle size={14} aria-hidden="true" /> Legacy PPE fields do
          not include temporal confirmation evidence. Reprocess for operator
          conclusions.
        </p>
      ) : null}

      <footer className="worker-diagnostics">
        <span>{worker.duration_frames ?? "—"} duration frames</span>
        <span>{worker.incident_ids?.length ?? 0} linked incidents</span>
        {worker.short_track ? <strong>Short track</strong> : null}
        {worker.probable_fragment_source || worker.probable_fragment_target ? (
          <strong>Probable fragmentation</strong>
        ) : null}
      </footer>
    </article>
  );
}

function MissingConclusion({ item, state }: { item: string; state: PpeState }) {
  const conclusion = state.track_conclusion;
  const evidence = state.evidence;
  const incident = state.incident;
  const confidence = conclusion?.confidence ?? state.confidence;
  const firstFrame = conclusion?.first_missing_confirmed_frame;
  const firstTime = conclusion?.first_missing_confirmed_time_seconds;
  const lastFrame = conclusion?.last_verified_frame;
  const lastTime = conclusion?.last_verified_time_seconds;
  const observation = state.current_observation;

  return (
    <div className="missing-conclusion">
      <div>
        <strong>{item}</strong>
        <span>
          {confidence == null
            ? "Confidence unavailable"
            : `${Math.round(confidence * 100)}% conclusion confidence`}
        </span>
      </div>
      <dl>
        <div>
          <dt>Evidence</dt>
          <dd>
            {evidence
              ? `${evidence.missing_frames}/${evidence.evaluable_frames} evaluable frames${
                  evidence.missing_ratio == null
                    ? ""
                    : ` · ${Math.round(evidence.missing_ratio * 100)}% missing`
                }`
              : "Not recorded"}
          </dd>
        </div>
        <div>
          <dt>Confirmed</dt>
          <dd>
            {firstTime == null
              ? firstFrame == null
                ? "—"
                : `Frame ${firstFrame}`
              : `${firstTime.toFixed(2)}s${
                  firstFrame == null ? "" : ` · frame ${firstFrame}`
                }`}
          </dd>
        </div>
        <div>
          <dt>Last verified</dt>
          <dd>
            {lastTime == null
              ? lastFrame == null
                ? "—"
                : `Frame ${lastFrame}`
              : `${lastTime.toFixed(2)}s${
                  lastFrame == null ? "" : ` · frame ${lastFrame}`
                }`}
          </dd>
        </div>
        <div>
          <dt>Incident</dt>
          <dd className={incident?.state === "active" ? "active-text" : ""}>
            {incident?.state ?? "none"}
            {incident?.incident_id ? ` · ${incident.incident_id}` : ""}
          </dd>
        </div>
      </dl>
      {observation ? (
        <small className="current-observation-note">
          Latest observation:{" "}
          {observation.evaluable
            ? observation.status
            : "temporarily not verified"}
          {observation.reason
            ? ` · ${observation.reason.replaceAll("_", " ")}`
            : ""}
        </small>
      ) : null}
      {conclusion?.stale ? (
        <small>
          Conclusion retained after the track became unevaluable; check the
          last-verified frame.
        </small>
      ) : null}
    </div>
  );
}
