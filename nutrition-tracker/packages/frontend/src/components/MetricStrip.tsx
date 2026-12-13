import type { DailyRecord, Goals } from '@nutrition/shared';

export function MetricStrip({ day, goals }: { day: DailyRecord; goals?: Goals }) {
  const totals = day.totals ?? {
    caloriesIn: 0,
    caloriesOut: 0,
    proteinG: 0,
    carbsG: 0,
    fatG: 0,
    fiberG: 0,
  };

  return (
    <div className="metrics">
      <div className="metric">
        <div className="k">Calories in</div>
        <div className="v">{Math.round(totals.caloriesIn)}</div>
        <div className="s">goal {goals?.calorieTarget ?? '—'}</div>
      </div>
      <div className="metric">
        <div className="k">Activity</div>
        <div className="v">{Math.round(totals.caloriesOut)}</div>
        <div className="s">goal {goals?.activityCaloriesTarget ?? '—'}</div>
      </div>
      <div className="metric">
        <div className="k">Protein</div>
        <div className="v">{Math.round(totals.proteinG)}g</div>
        <div className="s">goal {goals?.proteinG ?? '—'}g</div>
      </div>
      <div className="metric">
        <div className="k">Net</div>
        <div className="v">{Math.round(totals.caloriesIn - totals.caloriesOut)}</div>
        <div className="s">in − out</div>
      </div>
    </div>
  );
}
