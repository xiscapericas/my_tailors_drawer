import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import type { ExtractionRecord } from '@nutrition/shared';
import { api, todayInTz } from '../lib/api';

export function UploadPage() {
  const [date, setDate] = useState(todayInTz());
  const [kind, setKind] = useState<'food' | 'nutrition_report' | 'activity'>('food');
  const [file, setFile] = useState<File | null>(null);
  const [extraction, setExtraction] = useState<ExtractionRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirmedDate, setConfirmedDate] = useState<string | null>(null);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError('Choose a screenshot first.');
      return;
    }
    setBusy(true);
    setError(null);
    setConfirmedDate(null);
    try {
      const contentType = (file.type || 'image/jpeg') as 'image/jpeg' | 'image/png' | 'image/webp';
      if (!['image/jpeg', 'image/png', 'image/webp'].includes(contentType)) {
        throw new Error('Use JPEG, PNG, or WebP');
      }
      const upload = await api.createUpload({
        date,
        contentType,
        filename: file.name,
        kind,
      });

      // Local API: PUT to the returned upload URL; AWS: same with presigned S3 URL.
      await fetch(upload.uploadUrl, {
        method: 'PUT',
        headers: { 'content-type': contentType },
        body: file,
      });

      // In local/mock mode the PUT already processes; poll/get extraction either way.
      let current = await api.getExtraction(upload.extractionId);
      if (current.status === 'awaiting_upload' || current.status === 'processing') {
        // Local helper if S3 event is not available
        try {
          current = await api.simulateExtraction(upload.extractionId);
        } catch {
          // ignore if route unavailable in prod
        }
      }

      // Poll briefly
      for (let i = 0; i < 8 && (current.status === 'processing' || current.status === 'awaiting_upload'); i++) {
        await new Promise((r) => setTimeout(r, 400));
        current = await api.getExtraction(upload.extractionId);
      }

      setExtraction(current);
      if (current.status === 'failed') {
        setError(current.error ?? 'Extraction failed');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  }

  async function confirm() {
    if (!extraction) return;
    setBusy(true);
    setError(null);
    try {
      const day = await api.confirmExtraction(extraction.id, {
        idempotencyKey: `confirm-${extraction.id}`,
        items: extraction.result?.items,
        activity: extraction.result?.activity,
      });
      setConfirmedDate(day.date);
      setExtraction({ ...extraction, status: 'confirmed' });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Confirm failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <section className="panel">
        <h2>Scan a screenshot</h2>
        <p>
          Upload a food photo or nutrition/activity report. AI estimates calories; you review before
          anything is saved.
        </p>
        <form className="form-grid two" onSubmit={(e) => void onSubmit(e)}>
          <label>
            Date
            <input type="date" value={date} onChange={(e) => setDate(e.target.value)} required />
          </label>
          <label>
            Kind
            <select value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
              <option value="food">Food photo</option>
              <option value="nutrition_report">Nutrition report</option>
              <option value="activity">Activity screenshot</option>
            </select>
          </label>
          <label style={{ gridColumn: '1 / -1' }}>
            Screenshot
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              required
            />
          </label>
          <div className="actions">
            <button className="btn primary" type="submit" disabled={busy}>
              {busy ? 'Processing…' : 'Extract'}
            </button>
          </div>
        </form>
        {error && <p className="error">{error}</p>}
      </section>

      {extraction?.result && (
        <section className="panel">
          <h3>Review extraction</h3>
          <div className="review-box">
            <p style={{ marginBottom: '0.4rem' }}>
              Confidence {(extraction.result.confidence * 100).toFixed(0)}% · model{' '}
              {extraction.model ?? 'n/a'} · status {extraction.status}
            </p>
            {extraction.result.summary && <p>{extraction.result.summary}</p>}
            {extraction.result.assumptions.length > 0 && (
              <ul>
                {extraction.result.assumptions.map((a) => (
                  <li key={a}>{a}</li>
                ))}
              </ul>
            )}
          </div>

          {extraction.result.items.length > 0 && (
            <div className="list" style={{ marginTop: '1rem' }}>
              {extraction.result.items.map((item, idx) => (
                <div className="row" key={`${item.name}-${idx}`}>
                  <div>
                    <strong>{item.name}</strong>
                    <div className="meta">{item.meal}</div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <strong>{Math.round(item.calories)} kcal</strong>
                    <div className="meta">
                      P{item.proteinG} C{item.carbsG} F{item.fatG}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {extraction.result.activity && (
            <div className="row">
              <div>
                <strong>{extraction.result.activity.type}</strong>
                <div className="meta">
                  {extraction.result.activity.durationMin} min · {extraction.result.activity.intensity}
                </div>
              </div>
              <strong>{Math.round(extraction.result.activity.caloriesBurned)} kcal</strong>
            </div>
          )}

          {extraction.status === 'pending_review' && (
            <div className="actions" style={{ marginTop: '1rem' }}>
              <button className="btn primary" type="button" disabled={busy} onClick={() => void confirm()}>
                Confirm & save
              </button>
            </div>
          )}

          {confirmedDate && (
            <p style={{ color: 'var(--good)', marginTop: '1rem' }}>
              Saved to <Link to={`/day/${confirmedDate}`}>{confirmedDate}</Link>.
            </p>
          )}
        </section>
      )}
    </>
  );
}
