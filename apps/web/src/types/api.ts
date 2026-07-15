export type PpeStatus = "present" | "missing" | "unknown";
export type Severity = "info" | "low" | "medium" | "high" | "critical";
export type RunStatus = "queued" | "processing" | "completed" | "failed";
export type DetectorChoice = "mock" | "yolo";
export type TrackerChoice = "simple_iou" | "bytetrack";
export type PersonPresetChoice = "fast" | "balanced" | "accuracy";

export interface PpeState {
  status: PpeStatus;
  confidence: number;
  last_seen_frame: number | null;
}

export interface WorkerAlert {
  event_type: string;
  start_frame: number;
  end_frame: number | null;
  severity: Severity;
}

export interface WorkerProfile {
  track_id: number;
  first_seen_frame: number;
  last_seen_frame: number;
  person_bbox: number[];
  ppe_profile: Partial<Record<string, PpeState>>;
  alerts: WorkerAlert[];
}

export interface EventRecord {
  event_id: string;
  video_id: string;
  timestamp: string;
  frame: number;
  time_seconds: number;
  event_type: string;
  severity: Severity;
  track_id: number | null;
  confidence: number;
  person_bbox: number[] | null;
  ppe_item: string | null;
  ppe_status: PpeStatus | null;
  screenshot_path: string | null;
  metadata: Record<string, unknown>;
}

export interface ProcessingMetrics {
  video_id: string;
  input_path: string;
  annotated_video_path: string | null;
  frame_count: number;
  source_fps: number;
  duration_seconds: number;
  processing_fps: number;
  detector: string;
  tracker: string;
  confirmed_track_ids_total?: number;
  peak_confirmed_tracks?: number;
  total_workers_detected: number;
  total_events: number;
  severity_counts: Record<string, number>;
  ppe_status_counts: Record<string, number>;
  notes: string[];
}

export interface ScreenshotRecord {
  filename: string;
  event_id: string | null;
  url: string;
  size_bytes: number;
  event_type?: string | null;
  severity?: Severity | null;
  track_id?: number | null;
  frame?: number | null;
  time_seconds?: number | null;
}

export interface VideoLinks {
  events?: string;
  workers?: string;
  metrics?: string;
  screenshots?: string;
  annotated_video?: string;
}

export interface VideoRun {
  video_id: string;
  status: RunStatus;
  links: VideoLinks;
  error?: string | null;
}

export interface ProcessVideoInput {
  file: File;
  detector: DetectorChoice;
  tracker: TrackerChoice;
  maxFrames?: number;
  personPreset: PersonPresetChoice;
  personConfidence?: number;
  personImageSize?: number;
  enableTiledPersonDetection: boolean;
  tileSize?: number;
  tileOverlap?: number;
  enableDetectionDiagnostics: boolean;
  diagnosticFrame?: number;
}

export interface DashboardData {
  metrics: ProcessingMetrics;
  workers: WorkerProfile[];
  events: EventRecord[];
  screenshots: ScreenshotRecord[];
}
