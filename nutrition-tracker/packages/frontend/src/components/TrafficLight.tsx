import type { DailyAssessment, TrafficLight as Light } from '@nutrition/shared';

const labels: Record<Light, string> = {
  good: 'Good day',
  regular: 'Regular day',
  bad: 'Tough day',
};

export function TrafficLightPanel({ assessment }: { assessment?: DailyAssessment }) {
  if (!assessment) {
    return (
      <div className="traffic regular">
        <div className="label">Daily assessment</div>
        <div className="value">Not scored</div>
        <p style={{ margin: 0 }}>Add entries and recalculate to see your traffic light.</p>
      </div>
    );
  }

  return (
    <div className={`traffic ${assessment.trafficLight}`}>
      <div className="label">Daily assessment</div>
      <div className="value">{labels[assessment.trafficLight]}</div>
      <p style={{ margin: 0 }}>{assessment.recommendation}</p>
      <ul style={{ margin: '0.6rem 0 0', paddingLeft: '1.1rem', color: 'var(--ink-muted)' }}>
        {assessment.comparisons.slice(0, 4).map((c) => (
          <li key={c.metric}>{c.reason}</li>
        ))}
      </ul>
    </div>
  );
}
