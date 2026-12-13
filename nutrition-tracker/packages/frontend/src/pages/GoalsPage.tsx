import { useEffect, useState, type FormEvent } from 'react';
import type { Goals, Profile } from '@nutrition/shared';
import { api, todayInTz } from '../lib/api';

export function GoalsPage() {
  const [goals, setGoals] = useState<Goals | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void Promise.all([api.getGoals(), api.getProfile()])
      .then(([g, p]) => {
        setGoals(g);
        setProfile(p);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  async function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!goals) return;
    const fd = new FormData(e.currentTarget);
    const next: Goals = {
      effectiveFrom: String(fd.get('effectiveFrom') || todayInTz()),
      calorieTarget: Number(fd.get('calorieTarget')),
      calorieTolerancePct: Number(fd.get('calorieTolerancePct') || 10),
      proteinG: Number(fd.get('proteinG') || 0) || undefined,
      carbsG: Number(fd.get('carbsG') || 0) || undefined,
      fatG: Number(fd.get('fatG') || 0) || undefined,
      fiberG: Number(fd.get('fiberG') || 0) || undefined,
      activityCaloriesTarget: Number(fd.get('activityCaloriesTarget') || 0),
      activityTolerancePct: Number(fd.get('activityTolerancePct') || 20),
      hydrationMl: Number(fd.get('hydrationMl') || 0) || undefined,
      notes: String(fd.get('notes') || '') || undefined,
    };
    setBusy(true);
    setSaved(false);
    setError(null);
    try {
      const savedGoals = await api.putGoals(next);
      setGoals(savedGoals);
      if (profile && !profile.wellnessDisclaimerAcceptedAt) {
        const updated = await api.putProfile({
          ...profile,
          wellnessDisclaimerAcceptedAt: new Date().toISOString(),
        });
        setProfile(updated);
      }
      setSaved(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Save failed');
    } finally {
      setBusy(false);
    }
  }

  if (!goals) {
    return (
      <div className="panel">
        {error ? <p className="error">{error}</p> : <p>Loading goals…</p>}
      </div>
    );
  }

  return (
    <section className="panel">
      <h2>Targets</h2>
      <p>Set the goals used for daily actual-versus-target scoring.</p>
      <form className="form-grid two" onSubmit={(e) => void onSubmit(e)}>
        <label>
          Effective from
          <input name="effectiveFrom" type="date" defaultValue={goals.effectiveFrom} required />
        </label>
        <label>
          Daily calories
          <input
            name="calorieTarget"
            type="number"
            min={800}
            max={6000}
            defaultValue={goals.calorieTarget}
            required
          />
        </label>
        <label>
          Calorie tolerance %
          <input
            name="calorieTolerancePct"
            type="number"
            min={0}
            max={50}
            defaultValue={goals.calorieTolerancePct}
          />
        </label>
        <label>
          Activity calories
          <input
            name="activityCaloriesTarget"
            type="number"
            min={0}
            max={3000}
            defaultValue={goals.activityCaloriesTarget}
            required
          />
        </label>
        <label>
          Activity tolerance %
          <input
            name="activityTolerancePct"
            type="number"
            min={0}
            max={50}
            defaultValue={goals.activityTolerancePct}
          />
        </label>
        <label>
          Protein (g)
          <input name="proteinG" type="number" min={0} defaultValue={goals.proteinG ?? ''} />
        </label>
        <label>
          Carbs (g)
          <input name="carbsG" type="number" min={0} defaultValue={goals.carbsG ?? ''} />
        </label>
        <label>
          Fat (g)
          <input name="fatG" type="number" min={0} defaultValue={goals.fatG ?? ''} />
        </label>
        <label>
          Fiber (g)
          <input name="fiberG" type="number" min={0} defaultValue={goals.fiberG ?? ''} />
        </label>
        <label>
          Hydration (ml)
          <input name="hydrationMl" type="number" min={0} defaultValue={goals.hydrationMl ?? ''} />
        </label>
        <label style={{ gridColumn: '1 / -1' }}>
          Notes
          <textarea name="notes" rows={3} defaultValue={goals.notes ?? ''} />
        </label>
        <div className="actions">
          <button className="btn primary" type="submit" disabled={busy}>
            Save goals
          </button>
        </div>
      </form>
      {saved && <p style={{ color: 'var(--good)', marginTop: '1rem' }}>Goals saved.</p>}
      {error && <p className="error">{error}</p>}
    </section>
  );
}
