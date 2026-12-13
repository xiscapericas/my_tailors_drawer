import { useEffect, useState, type FormEvent } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import type { DailyRecord, Goals, NutritionInput, ActivityInput } from '@nutrition/shared';
import { api, shiftDate, todayInTz } from '../lib/api';
import { MetricStrip } from '../components/MetricStrip';
import { TrafficLightPanel } from '../components/TrafficLight';

export function DayPage() {
  const params = useParams();
  const navigate = useNavigate();
  const date = params.date ?? todayInTz();
  const [day, setDay] = useState<DailyRecord | null>(null);
  const [goals, setGoals] = useState<Goals | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [showNutrition, setShowNutrition] = useState(false);
  const [showActivity, setShowActivity] = useState(false);

  async function load() {
    setError(null);
    try {
      const [d, g] = await Promise.all([api.getDay(date), api.getGoals()]);
      setDay(d);
      setGoals(g);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load day');
    }
  }

  useEffect(() => {
    void load();
  }, [date]);

  async function onAddNutrition(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fd = new FormData(e.currentTarget);
    const body: NutritionInput = {
      name: String(fd.get('name') ?? ''),
      meal: String(fd.get('meal') ?? 'other') as NutritionInput['meal'],
      calories: Number(fd.get('calories')),
      proteinG: Number(fd.get('proteinG') || 0),
      carbsG: Number(fd.get('carbsG') || 0),
      fatG: Number(fd.get('fatG') || 0),
      fiberG: Number(fd.get('fiberG') || 0),
      source: 'manual',
    };
    setBusy(true);
    try {
      await api.addNutrition(date, body);
      setShowNutrition(false);
      e.currentTarget.reset();
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not add nutrition');
    } finally {
      setBusy(false);
    }
  }

  async function onAddActivity(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fd = new FormData(e.currentTarget);
    const body: ActivityInput = {
      type: String(fd.get('type') ?? ''),
      durationMin: Number(fd.get('durationMin') || 0),
      intensity: String(fd.get('intensity') ?? 'moderate') as ActivityInput['intensity'],
      caloriesBurned: Number(fd.get('caloriesBurned')),
      source: 'manual',
    };
    setBusy(true);
    try {
      await api.addActivity(date, body);
      setShowActivity(false);
      e.currentTarget.reset();
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not add activity');
    } finally {
      setBusy(false);
    }
  }

  async function recalculate() {
    setBusy(true);
    try {
      await api.recalculate(date);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Recalculate failed');
    } finally {
      setBusy(false);
    }
  }

  if (!day) {
    return (
      <div className="panel">
        {error ? <p className="error">{error}</p> : <p>Loading day…</p>}
      </div>
    );
  }

  return (
    <>
      <section className="panel hero-day">
        <div>
          <div className="date-nav">
            <button
              className="btn ghost"
              type="button"
              onClick={() => navigate(`/day/${shiftDate(date, -1)}`)}
            >
              ←
            </button>
            <strong>{date}</strong>
            <button
              className="btn ghost"
              type="button"
              onClick={() => navigate(`/day/${shiftDate(date, 1)}`)}
            >
              →
            </button>
            {date !== todayInTz() && (
              <Link className="btn" to="/">
                Jump to today
              </Link>
            )}
          </div>
          <h2>Daily log</h2>
          <p>Track intake and movement, then compare against your goals.</p>
          <MetricStrip day={day} goals={goals ?? undefined} />
          <div className="actions" style={{ marginTop: '1rem' }}>
            <button className="btn primary" type="button" onClick={() => setShowNutrition(true)}>
              Add food
            </button>
            <button className="btn" type="button" onClick={() => setShowActivity(true)}>
              Add activity
            </button>
            <Link className="btn" to="/upload">
              Scan screenshot
            </Link>
            <button className="btn" type="button" disabled={busy} onClick={() => void recalculate()}>
              Recalculate
            </button>
          </div>
        </div>
        <TrafficLightPanel assessment={day.assessment} />
      </section>

      {error && (
        <div className="panel">
          <p className="error">{error}</p>
        </div>
      )}

      {showNutrition && (
        <section className="panel">
          <h3>Add nutrition</h3>
          <form className="form-grid two" onSubmit={(e) => void onAddNutrition(e)}>
            <label>
              Name
              <input name="name" required placeholder="Chicken salad" />
            </label>
            <label>
              Meal
              <select name="meal" defaultValue="lunch">
                <option value="breakfast">Breakfast</option>
                <option value="lunch">Lunch</option>
                <option value="dinner">Dinner</option>
                <option value="snack">Snack</option>
                <option value="other">Other</option>
              </select>
            </label>
            <label>
              Calories
              <input name="calories" type="number" min={0} step={1} required />
            </label>
            <label>
              Protein (g)
              <input name="proteinG" type="number" min={0} step={0.1} defaultValue={0} />
            </label>
            <label>
              Carbs (g)
              <input name="carbsG" type="number" min={0} step={0.1} defaultValue={0} />
            </label>
            <label>
              Fat (g)
              <input name="fatG" type="number" min={0} step={0.1} defaultValue={0} />
            </label>
            <div className="actions">
              <button className="btn primary" type="submit" disabled={busy}>
                Save
              </button>
              <button className="btn ghost" type="button" onClick={() => setShowNutrition(false)}>
                Cancel
              </button>
            </div>
          </form>
        </section>
      )}

      {showActivity && (
        <section className="panel">
          <h3>Add activity</h3>
          <form className="form-grid two" onSubmit={(e) => void onAddActivity(e)}>
            <label>
              Type
              <input name="type" required placeholder="Walk" />
            </label>
            <label>
              Intensity
              <select name="intensity" defaultValue="moderate">
                <option value="low">Low</option>
                <option value="moderate">Moderate</option>
                <option value="high">High</option>
              </select>
            </label>
            <label>
              Duration (min)
              <input name="durationMin" type="number" min={0} step={1} required />
            </label>
            <label>
              Calories burned
              <input name="caloriesBurned" type="number" min={0} step={1} required />
            </label>
            <div className="actions">
              <button className="btn primary" type="submit" disabled={busy}>
                Save
              </button>
              <button className="btn ghost" type="button" onClick={() => setShowActivity(false)}>
                Cancel
              </button>
            </div>
          </form>
        </section>
      )}

      <section className="panel">
        <h3>Nutrition</h3>
        {day.nutrition.length === 0 ? (
          <p>No food logged yet.</p>
        ) : (
          <div className="list">
            {day.nutrition.map((n) => (
              <div className="row" key={n.id}>
                <div>
                  <strong>{n.name}</strong>
                  <div className="meta">
                    {n.meal} · {n.source}
                    {n.servingNote ? ` · ${n.servingNote}` : ''}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <strong>{Math.round(n.calories)} kcal</strong>
                  <div className="meta">
                    P{Math.round(n.proteinG)} C{Math.round(n.carbsG)} F{Math.round(n.fatG)}
                  </div>
                  <button
                    className="btn danger"
                    type="button"
                    style={{ marginTop: '0.35rem' }}
                    onClick={() =>
                      void api.deleteNutrition(n.id).then(load).catch((err: Error) => setError(err.message))
                    }
                  >
                    Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="panel">
        <h3>Activity</h3>
        {day.activity.length === 0 ? (
          <p>No activity logged yet.</p>
        ) : (
          <div className="list">
            {day.activity.map((a) => (
              <div className="row" key={a.id}>
                <div>
                  <strong>{a.type}</strong>
                  <div className="meta">
                    {a.durationMin} min · {a.intensity}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <strong>{Math.round(a.caloriesBurned)} kcal</strong>
                  <div>
                    <button
                      className="btn danger"
                      type="button"
                      style={{ marginTop: '0.35rem' }}
                      onClick={() =>
                        void api
                          .deleteActivity(a.id)
                          .then(load)
                          .catch((err: Error) => setError(err.message))
                      }
                    >
                      Remove
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </>
  );
}
