/** DynamoDB single-table key helpers */

export function userPk(subjectId: string): string {
  return `USER#${subjectId}`;
}

export function profileSk(): string {
  return 'PROFILE';
}

export function goalsSk(): string {
  return 'GOALS';
}

export function daySk(date: string): string {
  return `DAY#${date}`;
}

export function nutritionSk(date: string, entryId: string): string {
  return `DAY#${date}#NUTRITION#${entryId}`;
}

export function activitySk(date: string, entryId: string): string {
  return `DAY#${date}#ACTIVITY#${entryId}`;
}

export function assessmentSk(date: string): string {
  return `DAY#${date}#ASSESSMENT`;
}

export function uploadSk(uploadId: string): string {
  return `UPLOAD#${uploadId}`;
}

export function extractionSk(extractionId: string): string {
  return `EXTRACTION#${extractionId}`;
}

export function dayPrefix(date: string): string {
  return `DAY#${date}`;
}

export function dayRangeSk(from: string, to: string): { from: string; to: string } {
  return { from: `DAY#${from}`, to: `DAY#${to}\uffff` };
}
