import {
  BedrockRuntimeClient,
  ConverseCommand,
} from '@aws-sdk/client-bedrock-runtime';
import { AiExtractionResultSchema, type AiExtractionResult } from '@nutrition/shared';

export interface ExtractInput {
  kind: 'food' | 'nutrition_report' | 'activity';
  imageBytes: Buffer;
  contentType: string;
}

function mockExtraction(kind: ExtractInput['kind']): AiExtractionResult {
  if (kind === 'activity') {
    return {
      items: [],
      activity: {
        type: 'run',
        durationMin: 32,
        intensity: 'moderate',
        caloriesBurned: 310,
        steps: 4200,
        distanceKm: 5.1,
      },
      confidence: 0.72,
      assumptions: [
        'Estimated from a typical GPS activity screenshot.',
        'Intensity inferred from pace.',
      ],
      summary: 'Detected a ~32 min run burning about 310 kcal.',
    };
  }

  return {
    items: [
      {
        name: 'Grilled chicken salad',
        meal: 'lunch',
        calories: 420,
        proteinG: 38,
        carbsG: 18,
        fatG: 22,
        fiberG: 6,
        servingNote: 'Estimated one bowl',
      },
      {
        name: 'Olive oil dressing',
        meal: 'lunch',
        calories: 90,
        proteinG: 0,
        carbsG: 1,
        fatG: 10,
        fiberG: 0,
      },
    ],
    confidence: 0.68,
    assumptions: [
      'Portion sizes estimated from the photo.',
      'Dressing calories approximated.',
    ],
    summary: 'Detected a chicken salad lunch (~510 kcal total).',
  };
}

async function bedrockExtract(input: ExtractInput): Promise<AiExtractionResult> {
  const modelId = process.env.BEDROCK_MODEL_ID;
  if (!modelId) {
    throw new Error('BEDROCK_MODEL_ID is not configured');
  }

  const client = new BedrockRuntimeClient({});
  const mediaType =
    input.contentType === 'image/png'
      ? 'image/png'
      : input.contentType === 'image/webp'
        ? 'image/webp'
        : 'image/jpeg';

  const prompt = `You are a nutrition extraction assistant for a personal wellness app.
Analyze the screenshot and return ONLY valid JSON matching this schema:
{
  "items": [{"name": string, "meal": "breakfast"|"lunch"|"dinner"|"snack"|"other", "calories": number, "proteinG": number, "carbsG": number, "fatG": number, "fiberG": number, "servingNote"?: string}],
  "activity"?: {"type": string, "durationMin": number, "intensity": "low"|"moderate"|"high", "caloriesBurned": number, "steps"?: number, "distanceKm"?: number},
  "confidence": number between 0 and 1,
  "assumptions": string[],
  "summary"?: string
}
Kind hint: ${input.kind}.
If food/nutrition: fill items. If activity: fill activity. Be conservative with confidence.
Do not give medical advice.`;

  const command = new ConverseCommand({
    modelId,
    messages: [
      {
        role: 'user',
        content: [
          { text: prompt },
          {
            image: {
              format: mediaType === 'image/png' ? 'png' : mediaType === 'image/webp' ? 'webp' : 'jpeg',
              source: { bytes: input.imageBytes },
            },
          },
        ],
      },
    ],
    inferenceConfig: { maxTokens: 1200, temperature: 0.1 },
  });

  const response = await client.send(command);
  const text = response.output?.message?.content
    ?.map((c) => ('text' in c ? c.text : ''))
    .join('\n')
    .trim();

  if (!text) throw new Error('Empty Bedrock response');

  const jsonMatch = text.match(/\{[\s\S]*\}/);
  if (!jsonMatch) throw new Error('No JSON object in model response');
  const parsed = JSON.parse(jsonMatch[0]);
  return AiExtractionResultSchema.parse(parsed);
}

export async function extractFromImage(input: ExtractInput): Promise<AiExtractionResult> {
  const provider = process.env.AI_PROVIDER ?? 'mock';
  if (provider === 'bedrock' && input.imageBytes.length > 0) {
    return bedrockExtract(input);
  }
  return mockExtraction(input.kind);
}
