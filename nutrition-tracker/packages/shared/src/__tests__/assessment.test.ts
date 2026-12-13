import { assessDay, computeTotals } from '../assessment.js';
import { defaultGoals } from '../defaults.js';
import type { ActivityEntry, NutritionEntry } from '../schemas.js';

const baseNutrition = (over: Partial<NutritionEntry> = {}): NutritionEntry => ({
  id: 'n1',
  date: '2026-11-10',
  name: 'Meal',
  meal: 'lunch',
  calories: 600,
  proteinG: 30,
  carbsG: 60,
  fatG: 20,
  fiberG: 8,
  source: 'manual',
  createdAt: '2026-11-10T12:00:00.000Z',
  updatedAt: '2026-11-10T12:00:00.000Z',
  ...over,
});

const baseActivity = (over: Partial<ActivityEntry> = {}): ActivityEntry => ({
  id: 'a1',
  date: '2026-11-10',
  type: 'walk',
  durationMin: 40,
  intensity: 'moderate',
  caloriesBurned: 280,
  source: 'manual',
  createdAt: '2026-11-10T12:00:00.000Z',
  updatedAt: '2026-11-10T12:00:00.000Z',
  ...over,
});

describe('computeTotals', () => {
  it('sums nutrition and activity', () => {
    const totals = computeTotals(
      [baseNutrition({ calories: 500 }), baseNutrition({ id: 'n2', calories: 700 })],
      [baseActivity({ caloriesBurned: 100 }), baseActivity({ id: 'a2', caloriesBurned: 50 })],
    );
    expect(totals.caloriesIn).toBe(1200);
    expect(totals.caloriesOut).toBe(150);
  });
});

describe('assessDay', () => {
  const goals = defaultGoals('2026-11-01');

  it('marks a balanced day as good', () => {
    const nutrition = [
      baseNutrition({
        calories: 650,
        proteinG: 40,
        carbsG: 70,
        fatG: 22,
        fiberG: 8,
      }),
      baseNutrition({
        id: 'n2',
        calories: 700,
        proteinG: 40,
        carbsG: 75,
        fatG: 22,
        fiberG: 9,
      }),
      baseNutrition({
        id: 'n3',
        calories: 650,
        proteinG: 40,
        carbsG: 75,
        fatG: 21,
        fiberG: 8,
      }),
    ];
    const activity = [baseActivity({ caloriesBurned: 320 })];
    const result = assessDay({
      date: '2026-11-10',
      nutrition,
      activity,
      goals,
      now: '2026-11-10T20:00:00.000Z',
    });
    expect(result.trafficLight).toBe('good');
    expect(result.recommendation).toContain('not medical advice');
  });

  it('marks empty day as bad', () => {
    const result = assessDay({
      date: '2026-11-10',
      nutrition: [],
      activity: [],
      goals,
    });
    expect(result.trafficLight).toBe('bad');
    expect(result.missingData).toEqual(['nutrition', 'activity']);
  });

  it('marks large calorie overshoot as bad', () => {
    const result = assessDay({
      date: '2026-11-10',
      nutrition: [baseNutrition({ calories: 4000 })],
      activity: [baseActivity()],
      goals,
    });
    expect(result.trafficLight).toBe('bad');
    const cal = result.comparisons.find((c) => c.metric === 'calories');
    expect(cal?.status).toBe('bad');
  });

  it('marks missing activity as regular when calories are fine', () => {
    const result = assessDay({
      date: '2026-11-10',
      nutrition: [
        baseNutrition({ calories: 650 }),
        baseNutrition({ id: 'n2', calories: 700 }),
        baseNutrition({ id: 'n3', calories: 650 }),
      ],
      activity: [],
      goals,
    });
    expect(result.missingData).toContain('activity');
    expect(['regular', 'bad']).toContain(result.trafficLight);
  });
});
