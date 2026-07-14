import { Film, LoaderCircle, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";

import type { RunStatus } from "../types/api";

interface VideoPlayerProps {
  videoSrc: string | null;
  status: RunStatus | "idle";
  videoId: string | null;
}

export function VideoPlayer({ videoSrc, status, videoId }: VideoPlayerProps) {
  const [playbackError, setPlaybackError] = useState(false);

  useEffect(() => {
    setPlaybackError(false);
  }, [videoSrc]);

  return (
    <section className="video-panel" aria-labelledby="video-title">
      <header className="video-heading">
        <div>
          <p className="eyebrow">Run output</p>
          <h2 id="video-title">Annotated video</h2>
        </div>
        {videoId ? (
          <span className="run-id" title={videoId}>
            {videoId}
          </span>
        ) : null}
      </header>
      <div className="video-surface">
        {videoSrc && status === "completed" && !playbackError ? (
          <video
            key={videoSrc}
            controls
            preload="metadata"
            src={videoSrc}
            aria-label={`Annotated result for run ${videoId ?? "video"}`}
            onError={() => setPlaybackError(true)}
          />
        ) : (
          <div
            className="video-placeholder"
            role={playbackError ? "alert" : undefined}
          >
            {playbackError ? (
              <TriangleAlert size={34} aria-hidden="true" />
            ) : status === "queued" || status === "processing" ? (
              <LoaderCircle className="spin" size={34} aria-hidden="true" />
            ) : (
              <Film size={34} aria-hidden="true" />
            )}
            <strong>
              {playbackError
                ? "Video could not be loaded"
                : status === "queued" || status === "processing"
                  ? "Creating the annotated video"
                  : status === "failed"
                    ? "No result video was produced"
                    : "Process a video to review its result"}
            </strong>
            <span>
              {playbackError
                ? "The run completed, but the annotated-video endpoint is unavailable or the browser cannot decode the file."
                : "Results are shown only after a successful API run."}
            </span>
          </div>
        )}
      </div>
    </section>
  );
}
