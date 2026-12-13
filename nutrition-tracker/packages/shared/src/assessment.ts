import type {
  ActivityEntry,
  DailyAssessment,
  Goals,
  MetricComparison,
  NutritionEntry,
  TrafficLight,
} from './schemas.js';

export interface DayTotals {
  caloriesIn: number;
  caloriesOut: number;
  proteinG: number;
  carbsG: number;
  fatG: number;
  fiberG: number;
}

export function sumNutrition(entries: NutritionEntry[]): Omit<DayTotals, 'caloriesOut'> {
  return entries.reduce(
    (acc, e) => ({
      caloriesIn: acc.caloriesIn + e.calories,
      proteinG: acc.proteinG + e.proteinG,
      carbsG: acc.carbsG + e.carbsG,
      fatG: acc.fatG + e.fatG,
      fiberG: acc.fiberG + e.fiberG,
    }),
    { caloriesIn: 0, proteinG: 0, carbsG: 0, fatG: 0, fiberG: 0 },
  );
}

export function sumActivity(entries: ActivityEntry[]): number {
  return entries.reduce((sum, e) => sum + e.caloriesBurned, 0);
}

export function computeTotals(
  nutrition: NutritionEntry[],
  activity: ActivityEntry[],
): DayTotals {
  const n = sumNutrition(nutrition);
  return { ...n, caloriesOut: sumActivity(activity) };
}

function pctDeviation(actual: number, target: number): number {
  if (target === 0) return actual === 0 ? 0 : 100;
  return (Math.abs(actual - target) / target) * 100;
}

function calorieStatus(
  actual: number,
  target: number,
  tolerancePct: number,
): { status: TrafficLight; reason: string } {
  const dev = pctDeviation(actual, target);
  if (dev <= tolerancePct) {
    return {
      status: 'good',
      reason: `Calories ${Math.round(actual)} within ${tolerancePct}% of target ${target}.`,
    };
  }
  if (dev <= tolerancePct * 2) {
    return {
      status: 'regular',
      reason: `Calories ${Math.round(actual)} are ${dev.toFixed(0)}% off target ${target}.`,
    };
  }
  return {
    status: 'bad',
    reason: `Calories ${Math.round(actual)} are ${dev.toFixed(0)}% off target ${target}.`,
  };
}

function activityStatus(
  actual: number,
  target: number,
  tolerancePct: number,
): { status: TrafficLight; reason: string } {
  if (target === 0) {
    return { status: 'good', reason: 'No activity calorie target set.' };
  }
  const ratio = actual / target;
  if (ratio >= 1 - tolerancePct / 100) {
    return {
      status: 'good',
      reason: `Activity burn ${Math.round(actual)} meets target ${target}.`,
    };
  }
  if (ratio >= 0.5) {
    return {
      status: 'regular',
      reason: `Activity burn ${Math.round(actual)} is below target ${target}.`,
    };
  }
  return {
    status: 'bad',
    reason: `Activity burn ${Math.round(actual)} is far below target ${target}.`,
  };
}

function macroStatus(
  name: string,
  actual: number,
  target: number | undefined,
): MetricComparison | null {
  if (target === undefined) return null;
  const dev = pctDeviation(actual, target);
  let status: TrafficLight;
  if (dev <= 15) status = 'good';
  else if (dev <= 30) status = 'regular';
  else status = 'bad';
  return {
    metric: name,
    actual,
    target,
    tolerancePct: 15,
    status,
    reason: `${name} ${Math.round(actual)}g vs target ${target}g (${dev.toFixed(0)}% off).`,
  };
}

function worstLight(statuses: TrafficLight[]): TrafficLight {
  if (statuses.includes('bad')) return 'bad';
  if (statuses.includes('regular')) return 'regular';
  return 'good';
}

export function buildRecommendation(
  light: TrafficLight,
  comparisons: MetricComparison[],
  missingData: string[],
): string {
  const disclaimer =
    'Educational wellness tip only — not medical advice.';
  if (missingData.length > 0) {
    return `Log ${missingData.join(' and ')} so the day can be assessed fully. ${disclaimer}`;
  }
  const weak = comparisons.filter((c) => c.status !== 'good');
  if (light === 'good') {
    return `Solid day — keep the same meal rhythm and activity pattern tomorrow. ${disclaimer}`;
  }
  if (weak.length === 0) {
    return `Aim to stay closer to your calorie and activity targets tomorrow. ${disclaimer}`;
  }
  const tips = weak.slice(0, 2).map((c) => {
    if (c.metric === 'calories' && c.actual !== null && c.target !== null) {
      return c.actual > c.target
        ? 'trim a snack or portion size'
        : 'add a balanced meal if underfueled';
    }
    if (c.metric === 'activity') {
      return 'add a short walk or light movement session';
    }
    if (c.metric === 'protein') {
      return 'include a protein-rich food at your next meal';
    }
    return `adjust ${c.metric}`;
  });
  return `Focus next on: ${tips.join('; ')}. ${disclaimer}`;
}

export function assessDay(params: {
  date: string;
  nutrition: NutritionEntry[];
  activity: ActivityEntry[];
  goals: Goals;
  now?: string;
}): DailyAssessment {
  const { date, nutrition, activity, goals } = params;
  const now = params.now ?? new Date().toISOString();
  const totals = computeTotals(nutrition, activity);
  const missingData: string[] = [];
  if (nutrition.length === 0) missingData.push('nutrition');
  if (activity.length === 0) missingData.push('activity');

  const comparisons: MetricComparison[] = [];

  if (nutrition.length === 0) {
    comparisons.push({
      metric: 'calories',
      actual: null,
      target: goals.calorieTarget,
      tolerancePct: goals.calorieTolerancePct,
      status: 'regular',
      reason: 'No nutrition entries logged yet.',
    });
  } else {
    const cal = calorieStatus(
      totals.caloriesIn,
      goals.calorieTarget,
      goals.calorieTolerancePct,
    );
    comparisons.push({
      metric: 'calories',
      actual: totals.caloriesIn,
      target: goals.calorieTarget,
      tolerancePct: goals.calorieTolerancePct,
      status: cal.status,
      reason: cal.reason,
    });
  }

  if (activity.length === 0) {
    comparisons.push({
      metric: 'activity',
      actual: null,
      target: goals.activityCaloriesTarget,
      tolerancePct: goals.activityTolerancePct,
      status: 'regular',
      reason: 'No activity entries logged yet.',
    });
  } else {
    const act = activityStatus(
      totals.caloriesOut,
      goals.activityCaloriesTarget,
      goals.activityTolerancePct,
    );
    comparisons.push({
      metric: 'activity',
      actual: totals.caloriesOut,
      target: goals.activityCaloriesTarget,
      tolerancePct: goals.activityTolerancePct,
      status: act.status,
      reason: act.reason,
    });
  }

  for (const [name, actual, target] of [
    ['protein', totals.proteinG, goals.proteinG],
    ['carbs', totals.carbsG, goals.carbsG],
    ['fat', totals.fatG, goals.fatG],
    ['fiber', totals.fiberG, goals.fiberG],
  ] as const) {
    const cmp = macroStatus(name, actual, target);
    if (cmp) comparisons.push(cmp);
  }

  // Missing both nutrition and activity → cannot be "good"
  let trafficLight = worstLight(comparisons.map((c) => c.status));
  if (missingData.length === 2) trafficLight = 'bad';
  else if (missingData.length === 1 && trafficLight === 'good') {
    trafficLight = 'regular';
  }

  return {
    date,
    trafficLight,
    comparisons,
    missingData,
    recommendation: buildRecommendation(trafficLight, comparisons, missingData),
    computedAt: now,
  };
}
