import { UserRoundSearch } from "lucide-react";

import type { PpeStatus, WorkerProfile } from "../types/api";

interface WorkerPpeCardsProps {
  workers: WorkerProfile[];
  hasRun: boolean;
}

const ppeOrder = ["helmet", "vest", "gloves", "boots", "goggles"];

export function WorkerPpeCards({ workers, hasRun }: WorkerPpeCardsProps) {
  return (
    <section className="panel worker-panel" aria-labelledby="workers-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Confirmed track profiles</p>
          <h2 id="workers-title">PPE compliance</h2>
        </div>
        <span className="count-badge">{workers.length}</span>
      </div>
      <p className="worker-profile-note">
        Profiles are tracker IDs, not unique identities. A person can receive a
        new profile after tracking is lost.
      </p>
      {workers.length > 0 ? (
        <div className="worker-list">
          {workers.map((worker) => (
            <article className="worker-card" key={worker.track_id}>
              <header>
                <div>
                  <strong>Worker track #{worker.track_id}</strong>
                  <span>
                    Frames {worker.first_seen_frame.toLocaleString()}–
                    {worker.last_seen_frame.toLocaleString()}
                  </span>
                </div>
                <span
                  className={`alert-count ${worker.alerts.length > 0 ? "has-alerts" : ""}`}
                >
                  {worker.alerts.length}{" "}
                  {worker.alerts.length === 1 ? "alert" : "alerts"}
                </span>
              </header>
              <div className="ppe-grid">
                {ppeOrder.map((item) => {
                  const state = worker.ppe_profile[item];
                  return (
                    <PpeBadge
                      key={item}
                      item={item}
                      status={state?.status ?? "unknown"}
                      confidence={state?.confidence ?? 0}
                    />
                  );
                })}
              </div>
            </article>
          ))}
        </div>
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
              : "Complete a video run to inspect PPE by worker track."}
          </span>
        </div>
      )}
    </section>
  );
}

function PpeBadge({
  item,
  status,
  confidence,
}: {
  item: string;
  status: PpeStatus;
  confidence: number;
}) {
  return (
    <div className={`ppe-badge ${status}`}>
      <span>{item}</span>
      <strong>{status}</strong>
      <small>
        {status === "unknown"
          ? "No observation"
          : `${Math.round(confidence * 100)}% confidence`}
      </small>
    </div>
  );
}
