import { FrameEmotionResult } from "../types/emotion";

interface FrameResultsTableProps {
  results: FrameEmotionResult[];
}

export function FrameResultsTable({ results }: FrameResultsTableProps) {
  return (
    <div className="card">
      <h2>Per-Frame Results</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Frame</th>
              <th>Time (s)</th>
              <th>Emotion</th>
              <th>Confidence</th>
              <th>Face</th>
            </tr>
          </thead>
          <tbody>
            {results.map((row) => (
              <tr key={row.frame_index}>
                <td>{row.frame_index}</td>
                <td>{row.timestamp_sec.toFixed(3)}</td>
                <td>{row.dominant_emotion}</td>
                <td>{row.confidence.toFixed(2)}%</td>
                <td>{row.face_detected ? "Yes" : "No"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
