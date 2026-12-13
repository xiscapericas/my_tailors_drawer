import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import type { DailyRecord } from '@nutrition/shared';
import { api, todayInTz, weekRange } from '../lib/api';

export function HistoryPage() {
  const anchor = todayInTz();
  const range = useMemo(() => weekRange(anchor), [anchor]);
  const [days, setDays] = useState<DailyRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .listDays(range.from, range.to)
      .then(setDays)
      .catch((err: Error) => setError(err.message));
  }, [range.from, range.to]);

  const maxCal = Math.max(1, ...days.map((d) => d.totals?.caloriesIn ?? 0));

  return (
    <>
      <section className="panel">
        <h2>This week</h2>
        <p>
          {range.from} → {range.to}. Bars show calories in; open a day for detail.
        </p>
        {error && <p className="error">{error}</p>}
        {days.length === 0 && !error ? (
          <p>No logged days in this range yet.</p>
        ) : (
          <div className="bars">
            {days.map((d) => {
              const cal = d.totals?.caloriesIn ?? 0;
              const width = `${Math.round((cal / maxCal) * 100)}%`;
              return (
                <Link key={d.date} to={`/day/${d.date}`} className="bar-row" style={{ color: 'inherit' }}>
                  <span>{d.date.slice(5)}</span>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width }} />
                  </div>
                  <span>{Math.round(cal)}</span>
                </Link>
              );
            })}
          </div>
        )}
      </section>

      <section className="panel">
        <h3>Assessments</h3>
        <div className="list">
          {days.map((d) => (
            <div className="row" key={`a-${d.date}`}>
              <div>
                <strong>{d.date}</strong>
                <div className="meta">
                  {d.nutrition.length} foods · {d.activity.length} activities
                </div>
              </div>
              <div style={{ textAlign: 'right' }}>
                <span
                  style={{
                    textTransform: 'capitalize',
                    color:
                      d.assessment?.trafficLight === 'good'
                        ? 'var(--good)'
                        : d.assessment?.trafficLight === 'bad'
                          ? 'var(--bad)'
                          : 'var(--regular)',
                  }}
                >
                  {d.assessment?.trafficLight ?? 'unscored'}
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
