import { defaultGoals, defaultProfile, DEFAULT_SUBJECT_ID } from '@nutrition/shared';
import type { NutritionStore } from './store.js';

/** Ensure a subject has baseline profile + goals (idempotent). */
export async function ensureSeeded(
  store: NutritionStore,
  subjectId = DEFAULT_SUBJECT_ID,
): Promise<void> {
  const profile = await store.getProfile(subjectId);
  if (!profile.updatedAt) {
    await store.putProfile(subjectId, defaultProfile(subjectId));
  }
  const goals = await store.getGoals(subjectId);
  if (!goals.updatedAt) {
    await store.putGoals(subjectId, defaultGoals());
  }
}
