import { FrameEmotionResult } from "../types/emotion";

interface FrameThumbsProps {
  results: FrameEmotionResult[];
  backendOrigin: string;
}

export function FrameThumbs({ results, backendOrigin }: FrameThumbsProps) {
  return (
    <div className="card">
      <h2>Frame Thumbnails</h2>
      <div className="thumb-grid">
        {results.slice(0, 24).map((row) => (
          <div key={row.frame_index} className="thumb-item">
            <img
              src={`${backendOrigin}${row.frame_path}`}
              alt={`Frame ${row.frame_index}`}
              className="thumb-image"
            />
            <div className="thumb-index">#{row.frame_index}</div>
            <div className="thumb-emotion">{row.dominant_emotion}</div>
            <div className="thumb-path">{row.timestamp_sec.toFixed(3)}s</div>
          </div>
        ))}
      </div>
    </div>
  );
}
