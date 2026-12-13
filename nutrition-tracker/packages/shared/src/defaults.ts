import type { Goals, Profile } from './schemas.js';

export const DEFAULT_SUBJECT_ID = 'local-user';

export function defaultProfile(subjectId = DEFAULT_SUBJECT_ID): Profile {
  return {
    subjectId,
    displayName: 'Me',
    timezone: 'Europe/Madrid',
    units: 'metric',
  };
}

export function defaultGoals(effectiveFrom?: string): Goals {
  const today = effectiveFrom ?? new Date().toISOString().slice(0, 10);
  return {
    effectiveFrom: today,
    calorieTarget: 2000,
    calorieTolerancePct: 10,
    proteinG: 120,
    carbsG: 220,
    fatG: 65,
    fiberG: 25,
    activityCaloriesTarget: 300,
    activityTolerancePct: 20,
    hydrationMl: 2500,
  };
}
